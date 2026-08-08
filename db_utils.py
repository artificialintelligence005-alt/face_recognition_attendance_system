"""
db_utils.py
-----------
Shared SQLite helpers used by both main.py and dashboard.py.
"""

import os
import sqlite3

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, 'attendance.db')


def get_db_connection():
    """Return a WAL-mode SQLite connection with a generous busy timeout."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA busy_timeout=5000;')
    return conn


def init_db():
    """Create tables if they do not already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT    NOT NULL,
            date            TEXT    NOT NULL,
            check_in_time   TEXT    NOT NULL,
            check_out_time  TEXT,
            duration        TEXT,
            UNIQUE(name, date)
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS unrecognized (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date        TEXT    NOT NULL,
            time        TEXT    NOT NULL,
            best_match  TEXT,
            distance    REAL
        )
    ''')
    conn.commit()
    conn.close()
