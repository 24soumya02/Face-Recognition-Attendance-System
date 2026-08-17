import threading
import time

import cv2


class Camera:
    """Threaded webcam wrapper. Reads frames continuously into a buffer."""

    def __init__(self, source=0):
        self.source = source
        self.cap = None
        self._frame = None
        self._lock = threading.Lock()
        self.running = False
        self._thread = None

    def start(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.stop()
            raise RuntimeError("Could not open webcam")
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = cv2.flip(frame, 1)
            else:
                time.sleep(0.02)

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        self._frame = None
