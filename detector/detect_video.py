# Part 1 - Imports
import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
import datetime
import csv

# Part 2 - Load both models
print("[INFO] Loading face detector and mask detector...")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_DETECTOR_PATH = os.path.join(BASE_DIR, "detector")
MODEL_PATH = os.path.join(BASE_DIR, "model", "mask_detector.h5")
LOG_PATH = os.path.join(BASE_DIR, "logs", "detection_log.csv")

# Load face detector (the files you downloaded in Phase 1)
faceNet = cv2.dnn.readNet(
    os.path.join(FACE_DETECTOR_PATH, "deploy.prototxt"),
    os.path.join(FACE_DETECTOR_PATH, "face_detector.caffemodel")
)

# Load mask detector (the model you just trained)
maskNet = load_model(MODEL_PATH)

print("[INFO] Models loaded successfully!")



# Part 3a - CLAHE low light enhancement function
def enhance_frame(frame):
    # Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel (brightness)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    # Merge back and convert to BGR
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced

# Part 3 - Function that detects faces and checks for masks
def detect_mask(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]
    
    # Prepare frame for face detection
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                  (104.0, 177.0, 123.0))
    faceNet.setInput(blob)
    detections = faceNet.forward()
    
    # Lists to store results
    faces = []
    locs = []
    preds = []

    # Loop over all detections
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        # Only process faces detected with >50% confidence
        if confidence > 0.5:
            # Get face coordinates
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            # Make sure box is within frame boundaries
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
            
            # Extract face, prepare it for mask detection
            face = frame[startY:endY, startX:endX]
            
            if face.size == 0:
                continue
                
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
            
            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # If at least one face detected, run mask detection
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    return (locs, preds)

# Part 4 - Function to log detections to CSV
""""
def log_detection(mask_count, no_mask_count):
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        # Write header only if file is new
        if not file_exists:
            writer.writerow(["Timestamp", "Mask Count", "No Mask Count"])
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mask_count,
            no_mask_count
        ])
        """
def log_detection(mask_count, no_mask_count, enhanced):
    file_exists = os.path.exists(LOG_PATH)
    total = mask_count + no_mask_count
    
    # Calculate compliance percentage
    if total > 0:
        compliance = round((mask_count / total) * 100, 1)
    else:
        compliance = 0.0

    with open(LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        # Write header only if file is new
        if not file_exists:
            writer.writerow([
                "Timestamp",
                "Mask Count",
                "No Mask Count",
                "Total Faces",
                "Compliance %",
                "Enhancement"
            ])
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mask_count,
            no_mask_count,
            total,
            f"{compliance}%",
            "ON" if enhanced else "OFF"
        ])

        # Part 5 - Open webcam and start detecting
print("[INFO] Starting webcam...")
print("[INFO] Press 'Q' to quit")

cap = cv2.VideoCapture(0)  # 0 = your laptop's built-in camera

if not cap.isOpened():
    print("[ERROR] Cannot open webcam!")
    exit()

frame_count = 0  # counts frames
alert_frames = 0  # counts consecutive no-mask frames
enhance = False   # CLAHE toggle - press E to turn on/off

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("[ERROR] Cannot read from webcam!")
        break

    frame_count += 1
    
    # Apply CLAHE enhancement if turned on
    if enhance:
        frame = enhance_frame(frame)
        # Show indicator that enhancement is ON
        cv2.putText(frame, "ENHANCE: ON",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Run detection on every frame
    (locs, preds) = detect_mask(frame, faceNet, maskNet)

    mask_count = 0
    no_mask_count = 0

    # Draw results on frame for each face found
    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred

        # Decide label and color
        if mask > withoutMask:
            label = f"Mask: {mask * 100:.1f}%"
            color = (0, 255, 0)   # green
            mask_count += 1
        else:
            label = f"No Mask: {withoutMask * 100:.1f}%"
            color = (0, 0, 255)   # red
            no_mask_count += 1

        # Draw box and label on face
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
        cv2.putText(frame, label,
                    (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show face counter at top of screen
    counter_text = f"Mask: {mask_count}  |  No Mask: {no_mask_count}"
    cv2.putText(frame, counter_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # ALERT - if no mask detected for 60 frames (2 seconds)
    if no_mask_count > 0:
        alert_frames += 1
        if alert_frames >= 60:
            # Draw thick red border around entire frame
            cv2.rectangle(frame, (0, 0),
                         (frame.shape[1], frame.shape[0]),
                         (0, 0, 255), 20)
            cv2.putText(frame, "!! ALERT: NO MASK DETECTED !!",
                        (50, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    else:
        alert_frames = 0  # reset alert if masks are on

    # Log to CSV every 60 frames (every ~2 seconds)
    if frame_count % 60 == 0 and len(locs) > 0:
        log_detection(mask_count, no_mask_count, enhance)

    # Show the live frame
    cv2.imshow("Face Mask Detection - Press Q to quit", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    
    # Press Q to quit
    if key == ord('q'):
        break
    
    # Press E to toggle low light enhancement
    elif key == ord('e'):
        enhance = not enhance
        state = "ON" if enhance else "OFF"
        print(f"[INFO] Enhancement turned {state}")

# Clean up
cap.release()
cv2.destroyAllWindows()
print("[INFO] Detection stopped")