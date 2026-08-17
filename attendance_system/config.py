from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
ATTENDANCE_DIR = DATA_DIR / "attendance"
DB_PATH = DATA_DIR / "attendance.db"
ENCODINGS_FILE = DATA_DIR / "encodings.json"

DET_SIZE = (640, 640)
MATCH_THRESHOLD = 0.40
SAMPLES_PER_STUDENT = 20
CAPTURE_WINDOW = 6.0
MARK_COOLDOWN = 3.0
