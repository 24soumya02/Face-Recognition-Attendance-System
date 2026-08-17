const MODEL_URI = "lib/models";
const STUDENTS_KEY = "fras_students";
const ATTENDANCE_KEY = "fras_attendance";
const SAMPLES = 8;
const THRESHOLD = 0.6; // Euclidean distance; lower = stricter
const DET_OPTIONS = new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.4 });

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
let modelReady = false, stream = null;
let students = loadJSON(STUDENTS_KEY, {});
let attendance = loadJSON(ATTENDANCE_KEY, []);

const todayStr = () => new Date().toISOString().slice(0, 10);
const nowTime = () => new Date().toTimeString().slice(0, 8);

function loadJSON(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) || fallback; }
  catch { return fallback; }
}
function saveJSON(key, val) { localStorage.setItem(key, JSON.stringify(val)); }
function log(msg, cls = "") {
  const el = document.createElement("div");
  if (cls) el.className = cls;
  el.textContent = `[${nowTime()}] ${msg}`;
  $("log").prepend(el);
  while ($("log").children.length > 50) $("log").lastChild.remove();
}
function setStatus(id, text, cls) {
  const el = $(id);
  el.textContent = text;
  el.className = "statusBox" + (cls ? " " + cls : "");
}
function distance(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}
function nameFor(id) { return students[id] ? students[id].name : id; }
function alreadyMarkedToday(id) {
  const t = todayStr();
  return attendance.some((r) => r.id === id && r.date === t);
}

// ---------- Models ----------
async function loadModels() {
  const pill = $("modelStatus");
  try {
    await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URI);
    await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URI);
    await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URI);
    modelReady = true;
    pill.textContent = "Models ready";
    pill.className = "pill ready";
    $("captureBtn").disabled = false;
    $("attBtn").disabled = false;
    log(`Backend: ${faceapi.tf.getBackend()}`);
  } catch (e) {
    pill.textContent = "Model load failed";
    pill.className = "pill error";
    log("Model load failed: " + e.message, "warn");
  }
}

// ---------- Camera ----------
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" } });
    video.srcObject = stream;
    await new Promise((resolve) => {
      if (video.videoWidth) return resolve();
      video.onloadedmetadata = resolve;
    });
    await video.play();
    $("camHint").style.display = "none";
    log(`Camera ready ${video.videoWidth}x${video.videoHeight}`);
  } catch (e) {
    $("camHint").textContent = "Camera unavailable: " + e.message;
    log("Camera unavailable: " + e.message, "warn");
  }
}

// ---------- Live detection preview ----------
async function liveScan() {
  if (video.videoWidth && !capturing) {
    try {
      const faces = await faceapi.detectAllFaces(video, DET_OPTIONS);
      $("faceCounter").textContent = faces.length
        ? `Live detection: ${faces.length} face(s) in view`
        : "Live detection: no face in view — check camera, light, position";
    } catch (err) {
      $("faceCounter").textContent = "Live detection error";
      log("Detection error: " + err.message, "warn");
    }
  }
  setTimeout(liveScan, 500);
}

// ---------- Registration ----------
let capturing = false;
$("captureBtn").addEventListener("click", async () => {
  if (!modelReady || capturing) return;
  const id = $("regId").value.trim();
  const name = $("regName").value.trim();
  if (!id || !name) { setStatus("regStatus", "Enter both Student ID and Name.", "err"); return; }
  if (students[id] && !confirm(`${id} already registered. Overwrite photos?`)) return;

  capturing = true;
  $("captureBtn").disabled = true;
  setStatus("regStatus", "Keep your face in view…");
  $("regProgress").textContent = "";
  if (!video.videoWidth) {
    setStatus("regStatus", "Camera not ready. Reload the page and allow camera access.", "err");
    capturing = false;
    $("captureBtn").disabled = false;
    return;
  }

  const descs = [];
  for (let i = 0; i < SAMPLES; i++) {
    try {
      const dets = await faceapi.detectAllFaces(video, DET_OPTIONS).withFaceLandmarks().withFaceDescriptors();
      if (dets.length) {
        let best = dets[0];
        for (const d of dets) if (d.detection.score > best.detection.score) best = d;
        descs.push(Array.from(best.descriptor));
        $("faceCounter").textContent = `Captured ${descs.length} sample(s)`;
      } else {
        $("faceCounter").textContent = "No face in view — move closer / improve lighting";
      }
    } catch (err) {
      log("Detection error: " + err.message, "warn");
    }
    $("regProgress").textContent = `Capturing ${i + 1}/${SAMPLES} · ${descs.length} samples so far`;
    await new Promise((r) => setTimeout(r, 300));
  }

  capturing = false;
  if (descs.length < 3) {
    $("captureBtn").disabled = false;
    setStatus("regStatus", `Only ${descs.length} usable sample(s). Face not detected clearly — try again.`, "err");
    return;
  }
  const avg = new Array(128).fill(0);
  for (const d of descs) for (let i = 0; i < 128; i++) avg[i] += d[i] / descs.length;

  students[id] = { name, descriptor: avg };
  saveJSON(STUDENTS_KEY, students);
  renderStudents();
  $("captureBtn").disabled = false;
  $("regProgress").textContent = "";
  setStatus("regStatus", `Registered ${name} (${id}) with ${descs.length} samples.`, "ok");
  log(`Registered ${name} (${id})`);
  $("regId").value = ""; $("regName").value = "";
});

function renderStudents() {
  const ul = $("studentList");
  ul.innerHTML = "";
  const ids = Object.keys(students);
  if (!ids.length) { ul.innerHTML = "<li class='muted'>No students yet</li>"; return; }
  ids.forEach((id) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="sid">${id}</span><span>${students[id].name}</span>`;
    ul.appendChild(li);
  });
}

// ---------- Attendance ----------
let attRunning = false, attTimer = null, lastMarked = {};

$("attBtn").addEventListener("click", () => {
  if (!modelReady) return;
  attRunning = !attRunning;
  $("attBtn").textContent = attRunning ? "Stop Attendance" : "Start Attendance";
  if (attRunning) {
    if (!Object.keys(students).length) {
      attRunning = false;
      $("attBtn").textContent = "Start Attendance";
      setStatus("attStatus", "No registered students. Register a student first.", "err");
      return;
    }
    setStatus("attStatus", "Running — students should look at the camera.");
    attLoop();
  } else {
    clearTimeout(attTimer);
    setStatus("attStatus", "Stopped.");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }
});

async function attLoop() {
  if (!attRunning) return;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  try {
    const dets = await faceapi.detectAllFaces(video, DET_OPTIONS).withFaceLandmarks().withFaceDescriptors();
    const dims = { width: video.videoWidth, height: video.videoHeight };
    if (dims.width && dims.height) {
      faceapi.matchDimensions(overlay, dims);
      const resized = faceapi.resizeResults(dets, dims);
      faceapi.draw.drawDetections(overlay, resized);
      faceapi.draw.drawFaceLandmarks(overlay, resized);
      ctx.font = "15px Segoe UI, sans-serif";
      ctx.lineWidth = 3;
      for (const d of resized) {
        const box = d.detection.box;
        let bestId = null, bestDist = THRESHOLD;
        for (const sid in students) {
          const dist = distance(d.descriptor, students[sid].descriptor);
          if (dist < bestDist) { bestDist = dist; bestId = sid; }
        }
        let label = `Unknown ${bestDist.toFixed(2)}`;
        let color = "#f87171";
        if (bestId) {
          const name = students[bestId].name;
          label = `${name} ${bestDist.toFixed(2)}`;
          color = "#34d399";
          const now = Date.now();
          if (now - (lastMarked[bestId] || 0) > 3000 && !alreadyMarkedToday(bestId)) {
            lastMarked[bestId] = now;
            attendance.push({ id: bestId, name, date: todayStr(), time: nowTime() });
            saveJSON(ATTENDANCE_KEY, attendance);
            renderToday();
            log(`${name} (${bestId}) marked Present`, "ok");
          }
        }
        const x = box.x, y = box.y > 18 ? box.y - 10 : box.y + box.height + 22;
        ctx.font = "bold 15px Segoe UI, sans-serif";
        ctx.strokeStyle = "#06222b"; ctx.lineWidth = 4;
        ctx.strokeText(label, x, y);
        ctx.fillStyle = color;
        ctx.fillText(label, x, y);
      }
    }
  } catch { /* skip frame */ }
  attTimer = setTimeout(attLoop, 400);
}

function renderToday() {
  const ul = $("todayList");
  const t = todayStr();
  const today = attendance.filter((r) => r.date === t);
  ul.innerHTML = "";
  if (!today.length) { ul.innerHTML = "<li class='muted'>No one marked yet</li>"; return; }
  today.forEach((r) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="sid">${r.id}</span><span>${r.name} · ${r.time}</span>`;
    ul.appendChild(li);
  });
  setStatus("attStatus", `${today.length} student(s) marked Present today.`, "ok");
}

// ---------- Report ----------
function renderReport() {
  const date = $("reportDate").value;
  const rows = attendance.filter((r) => r.date === date);
  const tbody = $("reportTable").querySelector("tbody");
  tbody.innerHTML = "";
  rows.forEach((r, i) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${i + 1}</td><td>${r.id}</td><td>${r.name}</td><td>${r.time}</td>`;
    tbody.appendChild(tr);
  });
  const total = Object.keys(students).length;
  $("reportSummary").textContent = `${rows.length} of ${total} students present on ${date}.`;
}

$("refreshBtn").addEventListener("click", renderReport);
$("exportBtn").addEventListener("click", () => {
  const date = $("reportDate").value;
  const rows = attendance.filter((r) => r.date === date);
  const csv = ["Date,Student ID,Name,Time", ...rows.map((r) => `${r.date},${r.id},"${r.name}",${r.time}`)].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `attendance_${date}.csv`;
  a.click();
  log(`Exported attendance_${date}.csv`, "ok");
});

$("resetBtn").addEventListener("click", () => {
  if (!confirm("Delete all students and attendance records?")) return;
  localStorage.removeItem(STUDENTS_KEY);
  localStorage.removeItem(ATTENDANCE_KEY);
  students = {}; attendance = [];
  renderStudents(); renderToday(); renderReport();
  log("All data cleared", "warn");
});

// ---------- Tabs ----------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-body").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// ---------- Init ----------
(async () => {
  $("reportDate").value = todayStr();
  renderStudents(); renderToday(); renderReport();
  window.addEventListener("error", (e) => log("Error: " + e.message, "warn"));
  await loadModels();
  await startCamera();
  liveScan();
})();
window.addEventListener("beforeunload", () => stream && stream.getTracks().forEach((t) => t.stop()));