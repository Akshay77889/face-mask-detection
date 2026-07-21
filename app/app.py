# Part 1 - Imports
import threading
import time
import subprocess
import os
import csv
import datetime
import numpy as np
import cv2
from flask import Flask, render_template, Response, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# Part 2 - Setup paths and load models
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_DETECTOR_PATH = os.path.join(BASE_DIR, "detector")
MODEL_PATH = os.path.join(BASE_DIR, "model", "mask_detector.h5")
LOG_PATH = os.path.join(BASE_DIR, "logs", "detection_log.csv")

print("[INFO] Loading models...")
faceNet = cv2.dnn.readNet(
    os.path.join(FACE_DETECTOR_PATH, "deploy.prototxt"),
    os.path.join(FACE_DETECTOR_PATH, "face_detector.caffemodel")
)
maskNet = load_model(MODEL_PATH)
print("[INFO] Models loaded!")

# ─── Buzzer ───────────────────────────────────────
last_buzz_time = [0]
BUZZ_COOLDOWN = 3

def sound_buzzer():
    # Uses PowerShell — works from any thread on Windows
    subprocess.Popen(
        ['powershell', '-c', '[console]::beep(2000,500)'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

def trigger_buzzer():
    now = time.time()
    if (now - last_buzz_time[0]) >= BUZZ_COOLDOWN:
        last_buzz_time[0] = now
        threading.Thread(target=sound_buzzer, daemon=True).start()
# ─────────────────────────────────────────────────

# ─── Person Tracker ───────────────────────────────
person_counter = [0]
active_person = {"id": None, "status": None, "last_seen": 0}
TIMEOUT = 3

def log_event(person_id, status):
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Person_ID", "Status"])
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            person_id,
            status
        ])
    print(f"[LOG] {person_id} → {status}")

def update_tracker(locs, preds):
    now = time.time()
    if len(locs) == 0:
        return
    (mask, withoutMask) = preds[0]
    status = "MASK" if mask > withoutMask else "NO MASK"
    if active_person["id"] is None or (now - active_person["last_seen"]) > TIMEOUT:
        person_counter[0] += 1
        person_id = f"Person{person_counter[0]}"
        active_person["id"] = person_id
        active_person["status"] = status
        active_person["last_seen"] = now
        log_event(person_id, status)
    else:
        active_person["last_seen"] = now
        if active_person["status"] != status:
            active_person["status"] = status
            log_event(active_person["id"], status)
# ─────────────────────────────────────────────────

# Global stats
stats = {
    "mask_count": 0,
    "no_mask_count": 0,
    "compliance": 0.0,
    "enhance": False
}
lock = threading.Lock()

# Part 3 - Helper functions
def enhance_frame(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

def detect_mask(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                  (104.0, 177.0, 123.0))
    faceNet.setInput(blob)
    detections = faceNet.forward()
    faces = []
    locs = []
    preds = []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
            faces.append(face)
            locs.append((startX, startY, endX, endY))
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)
    return (locs, preds)

# Part 4 - Camera stream
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        with lock:
            enhance = stats["enhance"]

        if enhance:
            frame = enhance_frame(frame)
            cv2.putText(frame, "ENHANCE: ON",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        (locs, preds) = detect_mask(frame, faceNet, maskNet)

        mask_count = 0
        no_mask_count = 0

        for (box, pred) in zip(locs, preds):
            (startX, startY, endX, endY) = box
            (mask, withoutMask) = pred
            if mask > withoutMask:
                label = f"Mask: {mask * 100:.1f}%"
                color = (0, 255, 0)
                mask_count += 1
            else:
                label = f"No Mask: {withoutMask * 100:.1f}%"
                color = (0, 0, 255)
                no_mask_count += 1
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
            cv2.putText(frame, label,
                        (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        counter_text = f"Mask: {mask_count}  |  No Mask: {no_mask_count}"
        cv2.putText(frame, counter_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if no_mask_count > 0:
            cv2.rectangle(frame, (0, 0),
                         (frame.shape[1], frame.shape[0]),
                         (0, 0, 255), 20)
            cv2.putText(frame, "!! ALERT: NO MASK DETECTED !!",
                        (50, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            trigger_buzzer()

        total = mask_count + no_mask_count
        compliance = round((mask_count / total) * 100, 1) if total > 0 else 0.0

        with lock:
            stats["mask_count"] = mask_count
            stats["no_mask_count"] = no_mask_count
            stats["compliance"] = compliance

        if len(locs) > 0:
            update_tracker(locs, preds)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes + b'\r\n')

    cap.release()

# Part 5 - Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/stats')
def get_stats():
    with lock:
        return jsonify(stats)

@app.route('/toggle_enhance')
def toggle_enhance():
    with lock:
        stats["enhance"] = not stats["enhance"]
        state = "ON" if stats["enhance"] else "OFF"
    return jsonify({"enhance": state})

@app.route('/logs')
def get_logs():
    rows = []
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)[-10:]
            rows.reverse()
    return jsonify(rows)

if __name__ == '__main__':
    print("[INFO] Starting Flask dashboard...")
    print("[INFO] Open your browser and go to: http://localhost:5000")
    app.run(debug=False, threaded=True)