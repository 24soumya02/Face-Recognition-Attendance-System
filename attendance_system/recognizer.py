import json
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import (
    DET_SIZE,
    ENCODINGS_FILE,
    IMAGES_DIR,
    MATCH_THRESHOLD,
    MODELS_DIR,
)

_lock = threading.Lock()
_model = None


def _load_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def get_model():
    global _model
    with _lock:
        if _model is None:
            from insightface.app import FaceAnalysis

            _model = FaceAnalysis(name="buffalo_l", root=str(MODELS_DIR))
            _model.prepare(ctx_id=-1, det_size=DET_SIZE)
        return _model


def detect_faces(image):
    return get_model().get(image)


def embedding_of(image_path):
    """Extract a 512-d embedding from a single image file, or None."""
    img = _load_image(image_path)
    if img is None:
        return None
    faces = get_model().get(img)
    if not faces:
        return None
    return faces[0].embedding.astype(np.float32)


def cosine_distance(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


def train_encodings():
    """Build averaged embeddings for every student image folder."""
    encodings = {}
    if not IMAGES_DIR.exists():
        return encodings
    for folder in sorted(IMAGES_DIR.iterdir()):
        if not folder.is_dir():
            continue
        embeddings = []
        for img_path in sorted(folder.glob("*.jpg")):
            emb = embedding_of(img_path)
            if emb is not None:
                embeddings.append(emb)
        if embeddings:
            avg = np.mean(embeddings, axis=0).astype(np.float32)
            norm = np.linalg.norm(avg)
            if norm > 0:
                avg = avg / norm
            encodings[folder.name] = avg
    ENCODINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ENCODINGS_FILE, "w", encoding="utf-8") as f:
        json.dump({sid: emb.tolist() for sid, emb in encodings.items()}, f, indent=2)
    return encodings


def load_encodings():
    if not ENCODINGS_FILE.exists():
        return {}
    with open(ENCODINGS_FILE, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {sid: np.asarray(emb, dtype=np.float32) for sid, emb in raw.items()}


def match_face(embedding, encodings, threshold=MATCH_THRESHOLD):
    """Return (student_id, distance) of the closest known face, or (None, dist)."""
    best_id = None
    best_dist = threshold
    for sid, ref in encodings.items():
        d = cosine_distance(embedding, ref)
        if d < best_dist:
            best_dist = d
            best_id = sid
    return best_id, best_dist


def count_student_images():
    counts = {}
    if IMAGES_DIR.exists():
        for folder in IMAGES_DIR.iterdir():
            if folder.is_dir():
                counts[folder.name] = len(list(folder.glob("*.jpg")))
    return counts
