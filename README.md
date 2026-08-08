# Face Recognition Attendance System

A real-time, anti-spoofing attendance system using a webcam. It detects faces, verifies they belong to a live person via randomised liveness challenges, and automatically logs check-in / check-out times to a local SQLite database. A Streamlit dashboard provides live monitoring and manual overrides.

---

## Features

- **Liveness detection** — randomly assigns one of four challenges per face: *blink*, *turn left*, *turn right*, or *open mouth*
- **Anti-spoofing** — Laplacian texture analysis flags screens and photos
- **Face recognition** — powered by [face_recognition](https://github.com/ageitgey/face_recognition) (dlib under the hood)
- **Threaded camera capture** — non-blocking frame reads for smooth performance
- **SQLite attendance log** — check-in / check-out with duration
- **Review queue** — borderline matches are flagged for manual review
- **Streamlit dashboard** — metrics, logs, manual override, and new-person registration

---

## Screenshots

> *(Add your own screenshots here once you run the system)*

---

## Project Structure

```
face-attendance/
├── main.py              # Camera + liveness + recognition loop
├── dashboard.py         # Streamlit admin panel
├── db_utils.py          # Shared SQLite helpers
├── requirements.txt
├── .env.example         # Template – copy to .env and fill in values
├── .gitignore
└── ImageAttendance/     # One image per person (gitignored)
    └── .gitkeep
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/face-attendance.git
cd face-attendance
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

> **Windows users:** Installing `dlib` from pip requires CMake and a C++ compiler.  
> The easiest route is to install a pre-built wheel:  
> <https://github.com/z-mahmud22/Dlib_Windows_Python3.x>

> **Note:** `face_recognition_models` must be installed from GitHub (it's included in `requirements.txt` automatically).  
> This requires **Git** to be installed on your system: <https://git-scm.com/downloads>

```bash
pip install -r requirements.txt
```

### 4. Download the dlib shape predictor model

Download **shape_predictor_68_face_landmarks.dat.bz2** from the link below, extract the `.dat` file, and place it in the project root next to `main.py`.

👉 <https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2>

### 5. Configure environment variables

```bash
cp .env.example .env   # macOS/Linux
copy .env.example .env  # Windows
```

Edit `.env`:

```env
ADMIN_USER=admin
ADMIN_PW=your_strong_password_here
CAMERA_INDEX=0          # Change to match your webcam index
```

### 6. Add known faces

Place one clear, front-facing photo per person in the `ImageAttendance/` folder.  
The filename (without extension) becomes the person's name in the database.

```
ImageAttendance/
├── John_Doe.jpg
├── Jane_Smith.jpg
└── ...
```

---

## Running

### Camera + recognition script

```bash
python main.py                  # Uses CAMERA_INDEX from .env
python main.py --camera 1       # Override camera index via CLI
```

Press **Q** to quit.

### Admin dashboard (separate terminal)

```bash
streamlit run dashboard.py
```

Open <http://localhost:8501> in your browser.

---

## How Liveness Detection Works

Each new face detected is assigned a random challenge:

| Challenge    | Trigger condition        |
|--------------|--------------------------|
| Blink        | EAR < 0.22 for ≥2 frames |
| Turn Left    | Head pose ratio > 1.50   |
| Turn Right   | Head pose ratio < 0.65   |
| Open Mouth   | MAR > 0.55               |

In addition, the Laplacian variance of the lower face region is checked every frame. Sustained low or extreme variance (typical of a screen or printed photo) triggers a **Spoof Detected** label.

Only after a challenge is passed *and* the texture is natural does the face get recognised and attendance marked.

---

## Database Schema

```sql
-- Attendance log
CREATE TABLE attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT    NOT NULL,
    date           TEXT    NOT NULL,
    check_in_time  TEXT    NOT NULL,
    check_out_time TEXT,
    duration       TEXT,
    UNIQUE(name, date)
);

-- Low-confidence / unknown scan log
CREATE TABLE unrecognized (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    date       TEXT NOT NULL,
    time       TEXT NOT NULL,
    best_match TEXT,
    distance   REAL
);
```

---

## Configuration Reference

| Variable       | Default | Description                              |
|----------------|---------|------------------------------------------|
| `ADMIN_USER`   | `admin` | Dashboard login username                 |
| `ADMIN_PW`     | —       | Dashboard login password (**required**)  |
| `CAMERA_INDEX` | `0`     | OpenCV camera index                      |

---

## Privacy & Security

- Face images are **gitignored** — never committed to the repository
- The SQLite database is **gitignored** — contains personal attendance data
- Admin credentials are loaded from `.env`, never hardcoded
- `.env` is **gitignored** — use `.env.example` as a template

---

## License

MIT
