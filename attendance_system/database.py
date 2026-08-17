import csv
import sqlite3
from datetime import date, datetime

from .config import ATTENDANCE_DIR, DB_PATH


def _connect():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = _connect()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id   TEXT PRIMARY KEY,
                name         TEXT NOT NULL,
                created_at   TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attendance (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                name       TEXT NOT NULL,
                date       TEXT NOT NULL,
                time       TEXT NOT NULL,
                status     TEXT NOT NULL DEFAULT 'Present'
            );
            CREATE INDEX IF NOT EXISTS idx_att_date ON attendance(date);
            """
        )
        conn.commit()
    finally:
        conn.close()


def add_student(student_id, name):
    conn = _connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO students (student_id, name, created_at) "
            "VALUES (?, ?, ?)",
            (student_id, name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
    finally:
        conn.close()


def student_exists(student_id):
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT 1 FROM students WHERE student_id = ?", (student_id,)
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def get_student(student_id):
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM students WHERE student_id = ?", (student_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_students():
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM students ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def mark_attendance(student_id, name):
    """Record attendance for today. Returns True if newly marked."""
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT 1 FROM attendance WHERE student_id = ? AND date = ?",
            (student_id, today),
        ).fetchone()
        if row:
            return False
        conn.execute(
            "INSERT INTO attendance (student_id, name, date, time, status) "
            "VALUES (?, ?, ?, ?, 'Present')",
            (student_id, name, today, now),
        )
        conn.commit()
        _append_csv(today, student_id, name, now)
        return True
    finally:
        conn.close()


def _append_csv(date_str, student_id, name, time_str):
    path = ATTENDANCE_DIR / f"attendance_{date_str}.csv"
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["Date", "Student ID", "Name", "Time", "Status"])
        writer.writerow([date_str, student_id, name, time_str, "Present"])


def list_attendance(date_str):
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM attendance WHERE date = ? ORDER BY time",
            (date_str,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def export_csv(date_str):
    """Write the attendance for a date to CSV and return the path."""
    path = ATTENDANCE_DIR / f"attendance_{date_str}.csv"
    rows = list_attendance(date_str)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Student ID", "Name", "Time", "Status"])
        for r in rows:
            writer.writerow([r["date"], r["student_id"], r["name"], r["time"], r["status"]])
    return path
