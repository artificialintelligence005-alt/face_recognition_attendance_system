"""
dashboard.py  –  Streamlit admin panel for the attendance system.

Run with:
    streamlit run dashboard.py

Environment variables (via .env)
---------------------------------
    ADMIN_USER    Dashboard login username  (default: admin)
    ADMIN_PW      Dashboard login password  (no default — must be set)
"""

import os
import sqlite3
from datetime import datetime, date

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from db_utils import get_db_connection, init_db

# ── Load environment ────────────────────────────────────────────────────────
load_dotenv()

ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PW   = os.getenv("ADMIN_PW", "")

if not ADMIN_PW:
    st.error(
        "⚠️ ADMIN_PW is not set. "
        "Copy .env.example to .env and set a strong password before running."
    )
    st.stop()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR    = os.path.join(SCRIPT_DIR, 'ImageAttendance')

# ────────────────────────────────────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Attendance Dashboard",
    page_icon="🏢",
    layout="wide",
)


# ────────────────────────────────────────────────────────────────────────────
# Authentication
# ────────────────────────────────────────────────────────────────────────────

def require_auth():
    if st.session_state.get("auth_ok"):
        return

    st.title("🔐 Admin Login")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Login", use_container_width=True):
                if username == ADMIN_USER and password == ADMIN_PW:
                    st.session_state.auth_ok = True
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
    st.stop()


require_auth()

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Admin Tools")
    if st.button("Logout", use_container_width=True):
        st.session_state.auth_ok = False
        st.rerun()


# ────────────────────────────────────────────────────────────────────────────
# Data helpers
# ────────────────────────────────────────────────────────────────────────────

def get_attendance(filter_date: str | None = None) -> pd.DataFrame:
    conn = get_db_connection()
    if filter_date:
        df = pd.read_sql_query(
            "SELECT * FROM attendance WHERE date = ? ORDER BY check_in_time",
            conn, params=(filter_date,),
        )
    else:
        df = pd.read_sql_query(
            "SELECT * FROM attendance ORDER BY date DESC, check_in_time DESC",
            conn,
        )
    conn.close()
    return df


def get_unrecognized(filter_date: str) -> pd.DataFrame:
    conn = get_db_connection()
    df   = pd.read_sql_query(
        "SELECT time, best_match, distance FROM unrecognized "
        "WHERE date = ? ORDER BY time DESC",
        conn, params=(filter_date,),
    )
    conn.close()
    return df


def get_registered_faces() -> list[str]:
    if not os.path.isdir(IMG_DIR):
        return []
    return sorted([
        os.path.splitext(f)[0]
        for f in os.listdir(IMG_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])


def force_checkin(name: str) -> tuple[bool, str]:
    conn = get_db_connection()
    try:
        now = datetime.now()
        conn.execute(
            "INSERT INTO attendance (name, date, check_in_time) VALUES (?, ?, ?)",
            (name.upper(), now.strftime('%Y-%m-%d'), now.strftime('%H:%M:%S')),
        )
        conn.commit()
        return True, "Checked in."
    except sqlite3.IntegrityError:
        return False, "Already checked in today."
    except Exception as exc:
        return False, f"Error: {exc}"
    finally:
        conn.close()


def force_checkout(name: str) -> tuple[bool, str]:
    conn = get_db_connection()
    try:
        now     = datetime.now()
        today   = now.strftime('%Y-%m-%d')
        time_str = now.strftime('%H:%M:%S')
        row = conn.execute(
            "SELECT check_in_time FROM attendance "
            "WHERE name=? AND date=? AND check_out_time IS NULL",
            (name.upper(), today),
        ).fetchone()

        if not row:
            return False, "No active check-in found."

        dur = str(
            datetime.strptime(time_str, '%H:%M:%S') -
            datetime.strptime(row[0],   '%H:%M:%S')
        ).split('.')[0]
        conn.execute(
            "UPDATE attendance SET check_out_time=?, duration=? "
            "WHERE name=? AND date=? AND check_out_time IS NULL",
            (time_str, dur, name.upper(), today),
        )
        conn.commit()
        return True, f"Checked out. Duration: {dur}"
    except Exception as exc:
        return False, f"Error: {exc}"
    finally:
        conn.close()


# ────────────────────────────────────────────────────────────────────────────
# Initialise DB and render dashboard
# ────────────────────────────────────────────────────────────────────────────

init_db()

st.title("🏢 Live Gate Dashboard")

# ── Controls row ─────────────────────────────────────────────────────────────
ctrl_left, ctrl_right = st.columns([1, 3])
if ctrl_left.button("🔄 Refresh"):
    st.rerun()
sel_date = ctrl_right.date_input("Date filter", value=date.today()).strftime('%Y-%m-%d')

# ── Metrics ──────────────────────────────────────────────────────────────────
df     = get_attendance(sel_date)
active = 0 if df.empty else int(df['check_out_time'].isna().sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Check-ins",    len(df))
m2.metric("Currently Inside",   active)
m3.metric("Registered Faces",   len(get_registered_faces()))
m4.metric("First Entry",        df['check_in_time'].min() if not df.empty else "N/A")

st.divider()

# ── Main columns ─────────────────────────────────────────────────────────────
col_data, col_tools = st.columns([2, 1])

with col_data:
    st.subheader(f"📋 Logs — {sel_date}")
    if df.empty:
        st.info("No activity recorded for this date.")
    else:
        st.dataframe(
            df[['name', 'check_in_time', 'check_out_time', 'duration']],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("⚠️ Review Queue — Borderline / Unknown Scans")
    unrec_df = get_unrecognized(sel_date)
    if unrec_df.empty:
        st.success("No low-confidence scans today.")
    else:
        st.dataframe(unrec_df, use_container_width=True, hide_index=True)

with col_tools:
    st.subheader("🛠️ Manual Override")
    faces = get_registered_faces()
    if faces:
        target = st.selectbox("Select person", faces)
        btn_in, btn_out = st.columns(2)
        if btn_in.button("Check In", use_container_width=True):
            ok, msg = force_checkin(target)
            (st.success if ok else st.warning)(msg)
        if btn_out.button("Check Out", use_container_width=True):
            ok, msg = force_checkout(target)
            (st.success if ok else st.warning)(msg)
    else:
        st.warning("No registered faces found.")

    st.divider()
    st.subheader("➕ Register New Person")
    new_name  = st.text_input("Full name")
    new_photo = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
    if st.button("Save Registration", use_container_width=True):
        if new_name and new_photo:
            os.makedirs(IMG_DIR, exist_ok=True)
            safe_name = new_name.strip().replace(' ', '_')
            save_path = os.path.join(IMG_DIR, f"{safe_name}.jpg")
            with open(save_path, 'wb') as fh:
                fh.write(new_photo.getbuffer())
            st.success(f"Saved! Restart main.py to include {new_name}.")
        else:
            st.error("Both a name and a photo are required.")

st.divider()
with st.expander("📁 Full Attendance History"):
    st.dataframe(get_attendance(), use_container_width=True, hide_index=True)
