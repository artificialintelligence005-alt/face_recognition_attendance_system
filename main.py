"""
main.py  –  Real-time face-recognition attendance with liveness detection.

Usage
-----
    python main.py [--camera INDEX]

Environment variables (via .env)
---------------------------------
    CAMERA_INDEX   Integer index of the webcam to use (default: 0)

Prerequisites
-------------
    1. pip install -r requirements.txt
    2. Download the dlib shape predictor model and place it next to this file:
       https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2
    3. Copy .env.example to .env and edit the values.
    4. Add face images to the ImageAttendance/ folder (one image per person,
       filename = person's name, e.g. "John_Doe.jpg").
"""

import argparse
import os
import sys
import queue
import cv2
import numpy as np
import face_recognition
from datetime import datetime
import dlib
import threading
import time
import random
from scipy.spatial import distance as dist
from dotenv import load_dotenv
import pyttsx3

from db_utils import get_db_connection, init_db

# ── Load environment ────────────────────────────────────────────────────────
load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── CLI arguments ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Face-recognition attendance system")
parser.add_argument(
    "--camera",
    type=int,
    default=int(os.getenv("CAMERA_INDEX", "0")),
    help="Webcam index (default: value of CAMERA_INDEX env var, or 0)",
)
args = parser.parse_args()
CAMERA_INDEX = args.camera

# ── Validate dlib model ─────────────────────────────────────────────────────
PREDICTOR_PATH = os.path.join(SCRIPT_DIR, "shape_predictor_68_face_landmarks.dat")
if not os.path.isfile(PREDICTOR_PATH):
    sys.exit(
        "\n[ERROR] Dlib shape predictor model not found.\n"
        "Download it from:\n"
        "  https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2\n"
        "Extract the .dat file and place it in the same folder as main.py.\n"
    )

# ── Liveness / detection thresholds ────────────────────────────────────────
EAR_THRESHOLD = 0.22          # Eye Aspect Ratio – closed eye
MAR_THRESHOLD = 0.55          # Mouth Aspect Ratio – open mouth
CONSECUTIVE_FRAMES = 2        # Blink must last this many frames
MIN_TEXTURE_VAR = 30.0        # Laplacian variance floor (too low → screen)
MAX_TEXTURE_VAR = 800.0       # Laplacian variance ceiling (too high → glare)
TEXTURE_DEBOUNCE_FRAMES = 5   # Consecutive bad frames needed to flag spoof

CHALLENGES = ["BLINK", "TURN_LEFT", "TURN_RIGHT", "OPEN_MOUTH"]

# ── Face tracker state ──────────────────────────────────────────────────────
tracked_faces: list[dict] = []
next_face_id = 0
MATCH_DIST_THRESHOLD = 75
MAX_FRAMES_UNSEEN = 15

last_unrecognized_log: float = 0.0


# ────────────────────────────────────────────────────────────────────────────
# Voice Feedback (TTS) — runs on a dedicated daemon thread so it never
# blocks the camera loop. Each face gets an independent cooldown so the
# same prompt is not repeated every single frame.
# ────────────────────────────────────────────────────────────────────────────

_tts_queue: queue.Queue = queue.Queue(maxsize=3)
_tts_face_last: dict[int, tuple[str, float]] = {}   # face_id → (text, timestamp)
TTS_COOLDOWN = 5.0   # seconds before repeating the same phrase for the same face


def _tts_worker():
    """Owns the pyttsx3 engine on its own thread — required on Windows."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 155)   # words per minute
        engine.setProperty('volume', 0.95)
        while True:
            text = _tts_queue.get()
            if text is None:              # sentinel — shut down
                break
            engine.say(text)
            engine.runAndWait()
    except Exception as exc:
        print(f"[TTS ERROR] {exc}")


_tts_thread = threading.Thread(target=_tts_worker, daemon=True)
_tts_thread.start()


def speak(text: str, face_id: int | None = None):
    """Queue a TTS message. When face_id is supplied, applies a per-face
    cooldown so the same prompt is not spoken more than once every
    TTS_COOLDOWN seconds.
    """
    now = time.time()
    if face_id is not None:
        last_text, last_time = _tts_face_last.get(face_id, ("", 0.0))
        if last_text == text and (now - last_time) < TTS_COOLDOWN:
            return
        _tts_face_last[face_id] = (text, now)
    try:
        _tts_queue.put_nowait(text)
    except queue.Full:
        pass   # drop the message rather than block the camera loop


# ────────────────────────────────────────────────────────────────────────────
# Biometric helper functions
# ────────────────────────────────────────────────────────────────────────────

def calculate_EAR(eye: np.ndarray) -> float:
    """Eye Aspect Ratio — lower values indicate a closed eye."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def calculate_MAR(lip_shape: np.ndarray) -> float:
    """Mouth Aspect Ratio using outer lip landmarks (indices 48-59).
    Closed mouth ≈ 0.15-0.30 | Open mouth > 0.55
    """
    A = dist.euclidean(lip_shape[3], lip_shape[11])  # 51 → 59
    B = dist.euclidean(lip_shape[5], lip_shape[9])   # 53 → 57
    C = dist.euclidean(lip_shape[0], lip_shape[6])   # 48 → 54  (corners)
    return (A + B) / (2.0 * C) if C != 0 else 0.0


def calculate_head_pose_ratio(shape: np.ndarray) -> float:
    """Horizontal yaw estimation from landmark distances.
    ratio < 0.65  → turning right
    ratio > 1.50  → turning left
    """
    nose_tip   = shape[30]
    left_jaw   = shape[2]
    right_jaw  = shape[14]
    dist_left  = dist.euclidean(nose_tip, left_jaw)
    dist_right = dist.euclidean(nose_tip, right_jaw)
    return dist_left / dist_right if dist_right != 0 else 1.0


def check_screen_texture(face_roi: np.ndarray) -> float:
    """Laplacian variance of the lower face — flags screen glare / pixel grids."""
    if face_roi.size == 0:
        return 0.0
    h, w = face_roi.shape[:2]
    lower = face_roi[int(h * 0.45):h, 0:w]
    gray  = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# ────────────────────────────────────────────────────────────────────────────
# Threaded camera reader
# ────────────────────────────────────────────────────────────────────────────

class ThreadedCamera:
    """Continuously reads frames in a background thread so the main loop
    always has the freshest frame available without blocking on cap.read()."""

    def __init__(self, index: int, backend=cv2.CAP_DSHOW):
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera at index {index}.\n"
                "Try a different index with --camera <N>."
            )
        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True

        success, frame = self.cap.read()
        if success:
            self.latest_frame = frame

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            success, frame = self.cap.read()
            if success:
                with self.lock:
                    self.latest_frame = frame
            else:
                time.sleep(0.01)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self.lock:
            if self.latest_frame is None:
                return False, None
            return True, self.latest_frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# ────────────────────────────────────────────────────────────────────────────
# Face tracker helpers
# ────────────────────────────────────────────────────────────────────────────

def find_matching_face(cx: int, cy: int) -> dict | None:
    """Return the tracked face closest to (cx, cy), or None if none is near."""
    best_match, best_dist_val = None, MATCH_DIST_THRESHOLD
    for face in tracked_faces:
        d = ((face['cx'] - cx) ** 2 + (face['cy'] - cy) ** 2) ** 0.5
        if d < best_dist_val:
            best_dist_val = d
            best_match = face
    return best_match


# ────────────────────────────────────────────────────────────────────────────
# Database operations
# ────────────────────────────────────────────────────────────────────────────

def mark_attendance(name: str):
    """Insert a check-in or update an existing record with check-out + duration."""
    now        = datetime.now()
    date_str   = now.strftime('%Y-%m-%d')
    time_str   = now.strftime('%H:%M:%S')

    conn   = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT check_in_time, check_out_time FROM attendance WHERE name=? AND date=?",
            (name, date_str),
        )
        record = cursor.fetchone()

        if record is None:
            cursor.execute(
                "INSERT INTO attendance (name, date, check_in_time) VALUES (?, ?, ?)",
                (name, date_str, time_str),
            )
            print(f"[CHECK-IN]  {name} at {time_str}")

        else:
            check_in_str, check_out_str = record
            if check_out_str is None:
                fmt      = '%H:%M:%S'
                t_in     = datetime.strptime(check_in_str, fmt)
                t_now    = datetime.strptime(time_str, fmt)
                diff_sec = (t_now - t_in).total_seconds()

                if diff_sec > 60:
                    duration_str = str(t_now - t_in).split('.')[0]
                    cursor.execute(
                        "UPDATE attendance SET check_out_time=?, duration=? "
                        "WHERE name=? AND date=?",
                        (time_str, duration_str, name, date_str),
                    )
                    print(f"[CHECK-OUT] {name}. Duration: {duration_str}")

        conn.commit()
    except Exception as exc:
        print(f"[DB ERROR] {exc}")
    finally:
        conn.close()


def log_unrecognized(match_name: str, distance: float):
    """Rate-limited (5 s cooldown) logging of low-confidence or unknown faces."""
    global last_unrecognized_log
    now = datetime.now()
    if (now.timestamp() - last_unrecognized_log) < 5:
        return
    last_unrecognized_log = now.timestamp()

    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO unrecognized (date, time, best_match, distance) VALUES (?, ?, ?, ?)",
            (now.strftime('%Y-%m-%d'), now.strftime('%H:%M:%S'), match_name, round(distance, 2)),
        )
        conn.commit()
    except Exception as exc:
        print(f"[DB ERROR] {exc}")
    finally:
        conn.close()


# ────────────────────────────────────────────────────────────────────────────
# Load known face encodings
# ────────────────────────────────────────────────────────────────────────────

IMAGE_DIR = os.path.join(SCRIPT_DIR, 'ImageAttendance')

if not os.path.isdir(IMAGE_DIR):
    print(f"[WARNING] '{IMAGE_DIR}' folder not found — no known faces loaded.")
    known_encodings: list = []
    known_names:     list = []
else:
    raw_images:  list = []
    known_names: list = []

    for filename in os.listdir(IMAGE_DIR):
        img = cv2.imread(os.path.join(IMAGE_DIR, filename))
        if img is not None:
            raw_images.append(img)
            known_names.append(os.path.splitext(filename)[0])

    known_encodings: list = []
    for img in raw_images:
        rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encs   = face_recognition.face_encodings(rgb)
        if encs:
            known_encodings.append(encs[0])
        else:
            print(f"[WARNING] No face detected in one of the training images.")

    print(f"[INFO] Loaded {len(known_encodings)} face encoding(s) from '{IMAGE_DIR}'.")

# ── Dlib setup ──────────────────────────────────────────────────────────────
detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

# ── DB initialisation ───────────────────────────────────────────────────────
init_db()
print("[INFO] Database ready.")

# ── Camera ──────────────────────────────────────────────────────────────────
cap = ThreadedCamera(CAMERA_INDEX, cv2.CAP_DSHOW)
print(f"[INFO] Camera opened at index {CAMERA_INDEX}. Press 'q' to quit.")

# ────────────────────────────────────────────────────────────────────────────
# Main loop
# ────────────────────────────────────────────────────────────────────────────

def process_dlib_faces(img: np.ndarray, gray: np.ndarray):
    """Run dlib landmark detection and update liveness state for each face."""
    global next_face_id
    rects = detector(gray, 0)
    seen_this_frame: set[int] = set()

    for rect in rects:
        shape    = predictor(gray, rect)
        shape_np = np.array([[p.x, p.y] for p in shape.parts()])

        # ── Biometric signals ──────────────────────────────────────────────
        left_ear  = calculate_EAR(shape_np[36:42])
        right_ear = calculate_EAR(shape_np[42:48])
        ear       = (left_ear + right_ear) / 2.0
        mar       = calculate_MAR(shape_np[48:60])
        pose      = calculate_head_pose_ratio(shape_np)

        top    = max(0, rect.top())
        bottom = min(img.shape[0], rect.bottom())
        left   = max(0, rect.left())
        right  = min(img.shape[1], rect.right())
        texture_var = check_screen_texture(img[top:bottom, left:right])

        cx = (rect.left() + rect.right()) // 2
        cy = (rect.top()  + rect.bottom()) // 2

        # ── Face tracker ───────────────────────────────────────────────────
        face = find_matching_face(cx, cy)
        if face is None:
            next_face_id += 1
            face = {
                'id':                next_face_id,
                'cx': cx,            'cy': cy,
                'blink_counter':     0,
                'challenge':         random.choice(CHALLENGES),
                'challenge_passed':  False,
                'liveness_passed':   False,
                'frames_unseen':     0,
                'texture_fail_streak': 0,
                'texture_pass_streak': 0,
            }
            tracked_faces.append(face)

        face['cx'], face['cy'] = cx, cy
        face['frames_unseen'] = 0
        seen_this_frame.add(face['id'])

        # ── Texture debounce ───────────────────────────────────────────────
        if MIN_TEXTURE_VAR < texture_var < MAX_TEXTURE_VAR:
            face['texture_pass_streak'] += 1
            face['texture_fail_streak']  = 0
        else:
            face['texture_fail_streak'] += 1
            face['texture_pass_streak']  = 0
        is_natural = face['texture_fail_streak'] < TEXTURE_DEBOUNCE_FRAMES

        # ── Challenge evaluation ───────────────────────────────────────────
        if not face['challenge_passed']:
            ch = face['challenge']
            if ch == "BLINK":
                if ear < EAR_THRESHOLD:
                    face['blink_counter'] += 1
                else:
                    if face['blink_counter'] >= CONSECUTIVE_FRAMES:
                        face['challenge_passed'] = True
                    face['blink_counter'] = 0

            elif ch == "TURN_LEFT"  and pose > 1.50:
                face['challenge_passed'] = True

            elif ch == "TURN_RIGHT" and pose < 0.65:
                face['challenge_passed'] = True

            elif ch == "OPEN_MOUTH" and mar > MAR_THRESHOLD:
                face['challenge_passed'] = True

        if face['challenge_passed'] and is_natural:
            face['liveness_passed'] = True

        # ── Overlay ────────────────────────────────────────────────────────
        label_y = max(rect.top() - 10, 20)

        if face['liveness_passed']:
            status_text  = "Verified Live Person"
            status_color = (0, 255, 0)
            speak("Identity verified.", face['id'])
        elif not is_natural:
            status_text  = "Spoof Detected (Screen/Glare)"
            status_color = (0, 0, 255)
            speak("Spoof detected. Please use your real face.", face['id'])
        else:
            voice_map = {
                "BLINK":      "Please blink your eyes.",
                "TURN_LEFT":  "Please turn your head to the left.",
                "TURN_RIGHT": "Please turn your head to the right.",
                "OPEN_MOUTH": "Please open your mouth.",
            }
            prompt_map = {
                "BLINK":      "Action: Please Blink",
                "TURN_LEFT":  "Action: Look Left",
                "TURN_RIGHT": "Action: Look Right",
                "OPEN_MOUTH": "Action: Open Mouth",
            }
            status_text  = prompt_map[face['challenge']]
            status_color = (0, 165, 255)
            speak(voice_map[face['challenge']], face['id'])

        cv2.putText(img, status_text,
                    (rect.left(), label_y - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
        cv2.putText(img, f"EAR:{ear:.2f} MAR:{mar:.2f} TEX:{texture_var:.0f}",
                    (rect.left(), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.rectangle(img, (rect.left(), rect.top()), (rect.right(), rect.bottom()),
                      status_color, 2)

    # ── Age out unseen faces ───────────────────────────────────────────────
    for face in tracked_faces:
        if face['id'] not in seen_this_frame:
            face['frames_unseen'] += 1
    tracked_faces[:] = [f for f in tracked_faces if f['frames_unseen'] <= MAX_FRAMES_UNSEEN]


def process_recognition(img: np.ndarray):
    """Run face_recognition on a downscaled copy and mark attendance."""
    small  = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    small  = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    locs   = face_recognition.face_locations(small)
    encs   = face_recognition.face_encodings(small, locs)

    for enc, loc in zip(encs, locs):
        y1, x2, y2, x1 = [v * 4 for v in loc]
        fx, fy = (x1 + x2) // 2, (y1 + y2) // 2

        tracked = find_matching_face(fx, fy)
        if tracked is None or not tracked['liveness_passed']:
            continue

        if not known_encodings:
            continue

        distances      = face_recognition.face_distance(known_encodings, enc)
        best_idx       = int(np.argmin(distances))
        best_dist      = float(distances[best_idx])
        best_name      = known_names[best_idx].upper()

        if best_dist <= 0.50:
            color, text = (0, 255, 0), f"{best_name} ({best_dist:.2f})"
            mark_attendance(best_name)
            speak(f"Access granted. Welcome, {best_name.title()}.")

        elif best_dist <= 0.60:
            color, text = (0, 255, 255), f"? {best_name} ({best_dist:.2f})"
            log_unrecognized(best_name, best_dist)
            speak("Identity unclear. Please stand closer to the camera.")

        else:
            color, text = (0, 0, 255), f"UNKNOWN ({best_dist:.2f})"
            log_unrecognized("UNKNOWN", best_dist)
            speak("Unknown person detected. Access denied.")

        # Reset so the same person needs to re-verify after each scan
        tracked['liveness_passed'] = False

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(img, (x1, y2 - 35), (x2, y2), color, cv2.FILLED)
        text_color = (0, 0, 0) if color == (0, 255, 255) else (255, 255, 255)
        cv2.putText(img, text, (x1 + 6, y2 - 6),
                    cv2.FONT_HERSHEY_COMPLEX, 0.7, text_color, 2)


# ── Run ─────────────────────────────────────────────────────────────────────
try:
    while True:
        success, img = cap.read()
        if not success:
            print("[ERROR] Frame read failed — exiting.")
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        process_dlib_faces(img, gray)
        process_recognition(img)

        cv2.imshow('Attendance System  [press Q to quit]', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    _tts_queue.put(None)   # gracefully shut down TTS thread
    _tts_thread.join(timeout=2.0)
    print("[INFO] Camera released. Bye!")
