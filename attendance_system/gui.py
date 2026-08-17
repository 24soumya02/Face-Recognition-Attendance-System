import queue
import threading
import time
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from . import database as db
from . import recognizer as rec
from .camera import Camera
from .config import CAPTURE_WINDOW, IMAGES_DIR, MARK_COOLDOWN, SAMPLES_PER_STUDENT


class DetectionWorker(threading.Thread):
    """Background loop: reads frames, detects/matches faces, marks attendance."""

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.model = None

    def run(self):
        try:
            self.model = rec.get_model()
        except Exception as exc:
            self.app.msg_queue.put(("error", f"Failed to load model: {exc}"))
            self.model = None

        encodings = {}
        name_map = {}
        while self.app.worker_running:
            frame = self.app.camera.read()
            if frame is None:
                time.sleep(0.05)
                continue

            faces = []
            if self.model is not None:
                try:
                    faces = self.model.get(frame)
                except Exception:
                    faces = []

            annotated = frame.copy()

            if self.app.attendance_active:
                if not encodings:
                    encodings = rec.load_encodings()
                    name_map = {sid: self.app.student_name(sid) for sid in encodings}
                    self.app.msg_queue.put(
                        ("log", f"Attendance started ({len(encodings)} known faces)")
                    )
                now = time.time()
                for face in faces:
                    bbox = [int(v) for v in face.bbox]
                    cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                    sid, dist = rec.match_face(face.embedding, encodings) if hasattr(face, "embedding") else (None, 0)
                    label = f"Unknown ({dist:.2f})" if sid is None else None
                    if sid is not None:
                        name = name_map.get(sid, sid)
                        last = self.app.last_marked.get(sid, 0.0)
                        if now - last > MARK_COOLDOWN and db.mark_attendance(sid, name):
                            self.app.last_marked[sid] = now
                            self.app.msg_queue.put(("attendance", f"{name} ({sid}) marked Present"))
                        label = f"{name} ({sid}) {dist:.2f}"
                    cv2.putText(annotated, label, (bbox[0], bbox[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            elif self.app.capture_requested:
                self._handle_capture(annotated, faces, frame)
            else:
                for face in faces:
                    bbox = [int(v) for v in face.bbox]
                    cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 200, 255), 2)

            self.app.latest_frame = annotated
            self.app.frame_seq += 1
            time.sleep(0.05)

    def _handle_capture(self, annotated, faces, raw):
        for face in faces:
            bbox = [int(v) for v in face.bbox]
            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        if faces and len(self.app.samples) < SAMPLES_PER_STUDENT:
            self.app.samples.append(raw.copy())
            self.app.msg_queue.put(("progress", len(self.app.samples)))
        if len(self.app.samples) >= SAMPLES_PER_STUDENT or \
                time.time() - self.app.capture_started > CAPTURE_WINDOW:
            self._finalize_capture()

    def _finalize_capture(self):
        self.app.capture_requested = False
        count = len(self.app.samples)
        if count > 0:
            folder = IMAGES_DIR / self.app.capture_id
            folder.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self.app.samples):
                path = folder / f"img_{i:03d}.jpg"
                ok, buf = cv2.imencode(".jpg", frame)
                if ok:
                    buf.tofile(str(path))
            db.add_student(self.app.capture_id, self.app.capture_name)
            self.app.msg_queue.put(("registered", self.app.capture_id))
        self.app.msg_queue.put(("capture_done", count))


class AttendanceApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition Attendance System")
        self.geometry("1080x680")
        self.minsize(960, 600)

        self.msg_queue = queue.Queue()
        self.latest_frame = None
        self.frame_seq = 0
        self.last_shown_seq = -1
        self.last_marked = {}
        self.attendance_active = False
        self.capture_requested = False
        self.capture_id = None
        self.capture_name = None
        self.capture_started = 0.0
        self.samples = []
        self.worker_running = True

        self.camera = Camera()
        self.camera_ok = True
        try:
            self.camera.start()
        except RuntimeError:
            self.camera_ok = False

        self._build_ui()

        self.worker = DetectionWorker(self)
        self.worker.start()

        self.after(15, self._tick)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI ----------

    def _build_ui(self):
        main = ttk.Frame(self)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        right = ttk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self._build_register_tab()
        self._build_train_tab()
        self._build_attendance_tab()
        self._build_history_tab()

        # Preview
        self.preview_label = ttk.Label(
            right, text="Starting webcam..." if self.camera_ok else "Webcam unavailable",
            anchor=tk.CENTER, relief=tk.SUNKEN,
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)
        self.preview_img = None

        self.log_list = tk.Listbox(right, height=8)
        self.log_list.pack(fill=tk.X, pady=(8, 0))

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(main, textvariable=self.status_var, anchor=tk.W, relief=tk.SUNKEN).pack(
            side=tk.BOTTOM, fill=tk.X, padx=8, pady=(8, 0)
        )

    def _build_register_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Register Student")

        ttk.Label(tab, text="Student ID").grid(row=0, column=0, sticky=tk.W)
        self.id_var = tk.StringVar()
        ttk.Entry(tab, textvariable=self.id_var, width=24).grid(row=0, column=1, pady=4)

        ttk.Label(tab, text="Name").grid(row=1, column=0, sticky=tk.W)
        self.name_var = tk.StringVar()
        ttk.Entry(tab, textvariable=self.name_var, width=24).grid(row=1, column=1, pady=4)

        self.capture_btn = ttk.Button(tab, text="Capture Samples", command=self._start_capture)
        self.capture_btn.grid(row=2, column=0, columnspan=2, pady=(12, 4), sticky=tk.EW)

        self.progress_var = tk.StringVar(value="Not capturing")
        ttk.Label(tab, textvariable=self.progress_var).grid(row=3, column=0, columnspan=2, pady=4)

        ttk.Label(tab, wraplength=360, justify=tk.LEFT,
                  text="Keep your face in view of the camera. The app will "
                       f"automatically collect {SAMPLES_PER_STUDENT} photos.").grid(
            row=4, column=0, columnspan=2, pady=(12, 0))

    def _build_train_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Train Model")

        ttk.Label(tab, text="Registered students & captured photos:").pack(anchor=tk.W)
        self.train_tree = ttk.Treeview(tab, columns=("id", "name", "images"), show="headings", height=8)
        self.train_tree.heading("id", text="Student ID")
        self.train_tree.heading("name", text="Name")
        self.train_tree.heading("images", text="Images")
        self.train_tree.column("id", width=120)
        self.train_tree.column("name", width=160)
        self.train_tree.column("images", width=70, anchor=tk.CENTER)
        self.train_tree.pack(fill=tk.X, pady=8)

        ttk.Button(tab, text="Train Encodings", command=self._train).pack(anchor=tk.W)
        self.train_status = tk.StringVar(value="Not trained")
        ttk.Label(tab, textvariable=self.train_status).pack(anchor=tk.W, pady=4)

    def _build_attendance_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Take Attendance")

        self.att_btn = ttk.Button(tab, text="Start Attendance", command=self._toggle_attendance)
        self.att_btn.pack(anchor=tk.W, pady=4)
        ttk.Label(tab, wraplength=360, justify=tk.LEFT,
                  text="Start attendance, then have students look at the camera. "
                       "Each student is marked Present once per day automatically.").pack(
            anchor=tk.W, pady=4)
        self.att_status = tk.StringVar(value="Stopped")
        ttk.Label(tab, textvariable=self.att_status).pack(anchor=tk.W, pady=4)

    def _build_history_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="View Attendance")

        row = ttk.Frame(tab)
        row.pack(fill=tk.X, pady=4)
        ttk.Label(row, text="Date (YYYY-MM-DD)").pack(side=tk.LEFT)
        self.date_var = tk.StringVar(value=date.today().isoformat())
        ttk.Entry(row, textvariable=self.date_var, width=14).pack(side=tk.LEFT, padx=6)
        ttk.Button(row, text="Refresh", command=self._refresh_history).pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="Export CSV", command=self._export_csv).pack(side=tk.LEFT, padx=4)

        cols = ("date", "time", "id", "name", "status")
        self.hist_tree = ttk.Treeview(tab, columns=cols, show="headings", height=10)
        for c, t in (("date", "Date"), ("time", "Time"), ("id", "ID"), ("name", "Name"), ("status", "Status")):
            self.hist_tree.heading(c, text=t)
            self.hist_tree.column(c, width=90)
        self.hist_tree.column("id", width=90)
        self.hist_tree.column("name", width=140)
        self.hist_tree.pack(fill=tk.BOTH, expand=True)
        self.hist_status = tk.StringVar()
        ttk.Label(tab, textvariable=self.hist_status).pack(anchor=tk.W, pady=4)

    # ---------- Logic ----------

    def student_name(self, sid):
        st = db.get_student(sid)
        return st["name"] if st else sid

    def _start_capture(self):
        if not self.camera_ok:
            messagebox.showerror("Error", "Webcam unavailable")
            return
        sid = self.id_var.get().strip()
        name = self.name_var.get().strip()
        if not sid or not name:
            messagebox.showwarning("Missing info", "Enter both Student ID and Name")
            return
        if db.student_exists(sid):
            if not messagebox.askyesno("Duplicate", f"{sid} already registered. Overwrite photos?"):
                return
        self.capture_id = sid
        self.capture_name = name
        self.samples = []
        self.capture_started = time.time()
        self.capture_requested = True
        self.capture_btn.config(state=tk.DISABLED)
        self.progress_var.set(f"Capturing 0/{SAMPLES_PER_STUDENT} ... keep face visible")
        self._log(f"Capturing samples for {name} ({sid})")

    def _toggle_attendance(self):
        if not self.camera_ok:
            messagebox.showerror("Error", "Webcam unavailable")
            return
        self.attendance_active = not self.attendance_active
        if self.attendance_active:
            self.att_btn.config(text="Stop Attendance")
            self.att_status.set("Running - students should face the camera")
        else:
            self.att_btn.config(text="Start Attendance")
            self.att_status.set("Stopped")

    def _train(self):
        def run():
            try:
                encodings = rec.train_encodings()
                self.msg_queue.put(("train_done", len(encodings)))
            except Exception as exc:
                self.msg_queue.put(("error", f"Training failed: {exc}"))
        self.train_status.set("Training...")
        threading.Thread(target=run, daemon=True).start()

    def _refresh_history(self):
        for item in self.hist_tree.get_children():
            self.hist_tree.delete(item)
        d = self.date_var.get().strip()
        rows = db.list_attendance(d)
        for r in rows:
            self.hist_tree.insert("", tk.END, values=(r["date"], r["time"], r["student_id"], r["name"], r["status"]))
        self.hist_status.set(f"{len(rows)} record(s) for {d}")

    def _export_csv(self):
        d = self.date_var.get().strip()
        path = db.export_csv(d)
        self._log(f"Exported attendance for {d} -> {path}")

    def _refresh_train_tree(self):
        for item in self.train_tree.get_children():
            self.train_tree.delete(item)
        counts = rec.count_student_images()
        for st in db.list_students():
            self.train_tree.insert("", tk.END, values=(st["student_id"], st["name"], counts.get(st["student_id"], 0)))

    # ---------- Loop ----------

    def _tick(self):
        if self.frame_seq != self.last_shown_seq:
            self.last_shown_seq = self.frame_seq
            frame = self.latest_frame
            if frame is not None and self.preview_label.winfo_exists():
                h, w = frame.shape[:2]
                target_w, target_h = 620, 480
                scale = min(target_w / w, target_h / h)
                disp = cv2.resize(frame, (int(w * scale), int(h * scale)))
                rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                self.preview_img = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.preview_label.configure(image=self.preview_img, text="")
        self._drain_messages()
        self.after(15, self._tick)

    def _drain_messages(self):
        while True:
            try:
                kind, payload = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status_var.set(payload)
            elif kind == "log":
                self._log(payload)
            elif kind == "progress":
                self.progress_var.set(f"Capturing {payload}/{SAMPLES_PER_STUDENT} ... keep face visible")
            elif kind == "capture_done":
                self.capture_btn.config(state=tk.NORMAL)
                self.progress_var.set("Done" if payload else "No face detected - try again")
            elif kind == "registered":
                self._refresh_train_tree()
                self._log(f"Registered {self.capture_name} ({self.capture_id}) - retrain to use in attendance")
            elif kind == "attendance":
                self.status_var.set(payload)
                self._log(payload)
                self._refresh_history()
            elif kind == "train_done":
                self.train_status.set(f"Trained - {payload} student(s) encoded")
                self._log(f"Encodings built for {payload} student(s)")
            elif kind == "error":
                self.train_status.set(payload)
                messagebox.showerror("Error", payload)

    def _log(self, text):
        self.log_list.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {text}")
        self.log_list.see(tk.END)
        while self.log_list.size() > 200:
            self.log_list.delete(0)

    def _on_close(self):
        self.worker_running = False
        self.camera.stop()
        self.destroy()


def main():
    db.init_db()
    app = AttendanceApp()
    app._refresh_history()
    app._refresh_train_tree()
    app.mainloop()
