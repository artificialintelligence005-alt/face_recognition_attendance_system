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
import io
import sqlite3
from datetime import datetime, date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from db_utils import get_db_connection, init_db

# ── Load environment ────────────────────────────────────────────────────────
load_dotenv(override=True)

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

# Inject minimal custom CSS for a slightly polished look
st.markdown("""
<style>
    .metric-label  { font-size: 0.85rem !important; }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 0.5rem 1.2rem; }
</style>
""", unsafe_allow_html=True)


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
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()
    if st.button("Logout", use_container_width=True):
        st.session_state.auth_ok = False
        st.rerun()
    st.divider()
    sel_date = st.date_input("📅 Date filter", value=date.today())
    sel_date_str = sel_date.strftime('%Y-%m-%d')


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


def get_weekly_data() -> pd.DataFrame:
    """Returns check-in counts for the last 7 days."""
    conn  = get_db_connection()
    start = (date.today() - timedelta(days=6)).strftime('%Y-%m-%d')
    df    = pd.read_sql_query(
        "SELECT date, COUNT(*) as check_ins FROM attendance "
        "WHERE date >= ? GROUP BY date ORDER BY date",
        conn, params=(start,),
    )
    conn.close()
    # Fill in missing days with 0 so the chart has no gaps
    all_days = pd.DataFrame({
        'date': [(date.today() - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(6, -1, -1)]
    })
    return all_days.merge(df, on='date', how='left').fillna(0)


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
        now      = datetime.now()
        today    = now.strftime('%Y-%m-%d')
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


def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to an in-memory Excel file and return raw bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Attendance')
    return buffer.getvalue()


# ────────────────────────────────────────────────────────────────────────────
# Init DB and load today's data
# ────────────────────────────────────────────────────────────────────────────

init_db()

df     = get_attendance(sel_date_str)
active = 0 if df.empty else int(df['check_out_time'].isna().sum())

# ────────────────────────────────────────────────────────────────────────────
# Header + Top Metrics
# ────────────────────────────────────────────────────────────────────────────

st.title("🏢 Live Gate Dashboard")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Check-ins",    len(df))
m2.metric("Currently Inside",   active)
m3.metric("Checked Out",        len(df) - active)
m4.metric("Registered Faces",   len(get_registered_faces()))

st.divider()

# ────────────────────────────────────────────────────────────────────────────
# Tabs
# ────────────────────────────────────────────────────────────────────────────

tab_logs, tab_analytics, tab_export, tab_register = st.tabs([
    "📋 Logs & Override",
    "📊 Analytics",
    "📥 Export",
    "➕ Register Person",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Logs & Override
# ══════════════════════════════════════════════════════════════════════════════

with tab_logs:
    col_data, col_tools = st.columns([2, 1])

    with col_data:
        st.subheader(f"Attendance Logs — {sel_date_str}")
        if df.empty:
            st.info("No activity recorded for this date.")
        else:
            st.dataframe(
                df[['name', 'check_in_time', 'check_out_time', 'duration']],
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("⚠️ Review Queue — Borderline / Unknown Scans")
        unrec_df = get_unrecognized(sel_date_str)
        if unrec_df.empty:
            st.success("No low-confidence scans today.")
        else:
            st.dataframe(unrec_df, use_container_width=True, hide_index=True)

    with col_tools:
        st.subheader("🛠️ Manual Override")
        faces = get_registered_faces()
        if faces:
            target = st.selectbox("Select person", faces, key="override_target")
            btn_in, btn_out = st.columns(2)
            if btn_in.button("Check In", use_container_width=True, key="btn_in"):
                ok, msg = force_checkin(target)
                (st.success if ok else st.warning)(msg)
            if btn_out.button("Check Out", use_container_width=True, key="btn_out"):
                ok, msg = force_checkout(target)
                (st.success if ok else st.warning)(msg)
        else:
            st.warning("No registered faces found.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Analytics
# ══════════════════════════════════════════════════════════════════════════════

with tab_analytics:
    st.subheader("📈 Weekly Check-ins (Last 7 Days)")
    weekly = get_weekly_data()

    bar_fig = px.bar(
        weekly,
        x='date', y='check_ins',
        labels={'date': 'Date', 'check_ins': 'Check-ins'},
        color='check_ins',
        color_continuous_scale='Blues',
        text='check_ins',
    )
    bar_fig.update_traces(textposition='outside')
    bar_fig.update_layout(
        coloraxis_showscale=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(200,200,200,0.3)'),
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(bar_fig, use_container_width=True)

    st.divider()

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader(f"🟢 Status Today — {sel_date_str}")
        inside   = active
        out      = len(df) - active
        if len(df) == 0:
            st.info("No data for today yet.")
        else:
            pie_fig = go.Figure(data=[go.Pie(
                labels=['Currently Inside', 'Checked Out'],
                values=[inside, out],
                hole=0.5,
                marker_colors=['#2ECC71', '#3498DB'],
            )])
            pie_fig.update_layout(
                showlegend=True,
                margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(pie_fig, use_container_width=True)

    with right_col:
        st.subheader("⏱️ Average Duration Today")
        if df.empty or df['duration'].dropna().empty:
            st.info("No completed sessions today yet.")
        else:
            # Convert duration strings (HH:MM:SS) to total seconds for averaging
            def duration_to_seconds(d):
                try:
                    parts = list(map(int, str(d).split(':')))
                    return parts[0] * 3600 + parts[1] * 60 + parts[2]
                except Exception:
                    return None

            durations = df['duration'].dropna().apply(duration_to_seconds).dropna()
            if durations.empty:
                st.info("No completed sessions today yet.")
            else:
                avg_sec = int(durations.mean())
                max_sec = int(durations.max())
                min_sec = int(durations.min())

                def fmt(s):
                    return f"{s // 3600:02d}h {(s % 3600) // 60:02d}m {s % 60:02d}s"

                st.metric("Average Time Inside", fmt(avg_sec))
                st.metric("Longest Session",     fmt(max_sec))
                st.metric("Shortest Session",    fmt(min_sec))

    st.divider()
    st.subheader("📋 Full History")
    full_df = get_attendance()
    if full_df.empty:
        st.info("No records yet.")
    else:
        st.dataframe(full_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Export
# ══════════════════════════════════════════════════════════════════════════════

with tab_export:
    st.subheader("📥 Export Attendance Records")

    export_mode = st.radio(
        "Select records to export",
        ["Today only", "Specific date", "All records"],
        horizontal=True,
    )

    if export_mode == "Today only":
        export_df = get_attendance(date.today().strftime('%Y-%m-%d'))
        filename_base = f"attendance_{date.today().strftime('%Y-%m-%d')}"
    elif export_mode == "Specific date":
        picked = st.date_input("Pick a date", value=sel_date, key="export_date")
        export_df = get_attendance(picked.strftime('%Y-%m-%d'))
        filename_base = f"attendance_{picked.strftime('%Y-%m-%d')}"
    else:
        export_df = get_attendance()
        filename_base = "attendance_all"

    if export_df.empty:
        st.warning("No records found for the selected period.")
    else:
        st.write(f"**{len(export_df)} record(s) ready to export.**")
        st.dataframe(export_df, use_container_width=True, hide_index=True)

        col_csv, col_excel = st.columns(2)

        with col_csv:
            st.download_button(
                label="⬇️ Download CSV",
                data=export_df.to_csv(index=False).encode('utf-8'),
                file_name=f"{filename_base}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with col_excel:
            st.download_button(
                label="⬇️ Download Excel",
                data=df_to_excel_bytes(export_df),
                file_name=f"{filename_base}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Register Person
# ══════════════════════════════════════════════════════════════════════════════

with tab_register:
    st.subheader("➕ Register a New Person")
    st.info(
        "After saving, **restart main.py** so it reloads face encodings "
        "and recognises the new person."
    )

    new_name = st.text_input("Full name (e.g. John Doe)")

    reg_method = st.radio(
        "Photo source",
        ["📷 Use Webcam", "📁 Upload File"],
        horizontal=True,
    )

    photo_bytes = None

    if reg_method == "📷 Use Webcam":
        webcam_img = st.camera_input("Take a photo")
        if webcam_img:
            photo_bytes = webcam_img.getvalue()
            st.success("Photo captured! Click Save below.")

    else:
        uploaded = st.file_uploader("Upload photo", type=["jpg", "jpeg", "png"])
        if uploaded:
            photo_bytes = uploaded.getvalue()

    if st.button("💾 Save Registration", use_container_width=True):
        if not new_name.strip():
            st.error("Please enter a name.")
        elif not photo_bytes:
            st.error("Please provide a photo (webcam or upload).")
        else:
            os.makedirs(IMG_DIR, exist_ok=True)
            safe_name = new_name.strip().replace(' ', '_')
            save_path = os.path.join(IMG_DIR, f"{safe_name}.jpg")
            with open(save_path, 'wb') as fh:
                fh.write(photo_bytes)
            st.success(f"✅ Saved **{new_name}**! Please restart main.py.")
            st.balloons()

    st.divider()
    st.subheader("👥 Currently Registered Faces")
    faces = get_registered_faces()
    if faces:
        cols = st.columns(4)
        for i, name in enumerate(faces):
            cols[i % 4].markdown(f"✅ `{name}`")
    else:
        st.warning("No faces registered yet.")
