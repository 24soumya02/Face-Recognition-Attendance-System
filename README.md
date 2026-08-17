# Face Recognition Attendance System

A desktop attendance system that recognizes students via webcam using deep-learning face embeddings
(InsightFace / ArcFace) and automatically records their attendance.

## Features

- **Register Student** – capture face samples from the webcam for each student
- **Train Model** – build a face embedding (512-d vector) per student from captured photos
- **Take Attendance** – live webcam recognition marks each student **Present once per day**
- **View Attendance** – browse records by date and export to CSV
- Storage in SQLite (`data/attendance.db`) with per-day CSV files in `data/attendance/`

## Requirements

- Python 3.10+ (tested on 3.14 / Windows)
- A webcam
- Internet connection on first run (to auto-download the InsightFace `buffalo_l` models, ~300 MB)

## Setup

```bash
# from the project folder
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Usage Workflow

1. **Register Student** (tab)
   - Enter a Student ID (e.g. `CS101`) and full Name
   - Click **Capture Samples** and keep your face visible for a few seconds
     (~20 photos are saved automatically to `data/images/<id>/`)

2. **Train Model** (tab)
   - Confirm each student has photos in the list
   - Click **Train Encodings** to compute embeddings (saved to `data/encodings.json`)
   - Retrain whenever a new student is added

3. **Take Attendance** (tab)
   - Click **Start Attendance**
   - Students look at the camera one at a time
   - On a match, they are logged as **Present** with the current time
   - Attendance is stored in SQLite and appended to `data/attendance/attendance_<date>.csv`

4. **View Attendance** (tab)
   - Enter a date (`YYYY-MM-DD`), click **Refresh** to view, **Export CSV** to save the report

## Project Layout

```
attendance system/
├── main.py                     # entry point (launches the GUI)
├── requirements.txt
├── attendance_system/
│   ├── config.py               # paths + tuning constants
│   ├── camera.py               # threaded webcam reader
│   ├── database.py             # SQLite + CSV storage
│   ├── recognizer.py           # InsightFace detection / embeddings / matching
│   └── gui.py                  # Tkinter UI + detection worker
├── data/                       # created at runtime (DB, images, CSV, encodings)
└── models/                     # InsightFace models (auto-downloaded)
```

## Tuning

Adjust these in `attendance_system/config.py`:

- `MATCH_THRESHOLD = 0.40` – lower = stricter matching, higher = more lenient
- `SAMPLES_PER_STUDENT = 20` – photos collected per student
- `CAPTURE_WINDOW = 6.0` – max seconds to collect samples
- `MARK_COOLDOWN = 3.0` – seconds between repeated marks of the same person
