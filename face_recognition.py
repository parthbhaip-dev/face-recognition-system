import cv2
import os
import numpy as np
import onnxruntime as ort

# ================= CONFIG =================
KNOWN_FACES_DIR = "known_faces"
SIMILARITY_THRESHOLD = 0.45
DETECTION_CONFIDENCE = 0.6
# =========================================

# ---------- FACE DETECTOR (OpenCV) ----------
face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# ---------- ARCFACE (ONNX Runtime) ----------
session = ort.InferenceSession("faceNet.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


# ---------- UTILS ----------
def detect_faces(frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    boxes = []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > DETECTION_CONFIDENCE:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    return boxes


def get_embedding(face):
    if face is None or face.size == 0:
        return None

    # Resize to FaceNet input
    face = cv2.resize(face, (160, 160))

    # BGR → RGB
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    # Normalize to [0,1]
    face = face.astype("float32") / 255.0

    # NHWC → add batch dim
    face = np.expand_dims(face, axis=0)  # (1,160,160,3)

    emb = session.run(None, {input_name: face})[0].flatten()

    # Normalize embedding
    norm = np.linalg.norm(emb)
    if norm == 0:
        return None

    return emb / norm



def cosine_similarity(a, b):
    return np.dot(a, b)


# ---------- LOAD KNOWN FACES ----------
known_embeddings = []
known_names = []

print("[INFO] Loading known faces...")

for file in os.listdir(KNOWN_FACES_DIR):
    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    path = os.path.join(KNOWN_FACES_DIR, file)
    name = os.path.splitext(file)[0].split("_")[0]

    img = cv2.imread(path)
    if img is None:
        continue

    boxes = detect_faces(img)
    if not boxes:
        continue

    x1, y1, x2, y2 = boxes[0]
    face = img[y1:y2, x1:x2]

    emb = get_embedding(face)
    if emb is not None:
        known_embeddings.append(emb)
        known_names.append(name)
        print(f"[INFO] Loaded: {name}")

if not known_embeddings:
    raise RuntimeError("No valid faces found.")

print("[INFO] Training completed")

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)
print("[INFO] Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    boxes = detect_faces(frame)

    for (x1, y1, x2, y2) in boxes:
        face = frame[y1:y2, x1:x2]
        emb = get_embedding(face)

        name = "Unknown"
        best_score = -1

        if emb is not None:
            for k_emb, k_name in zip(known_embeddings, known_names):
                score = cosine_similarity(emb, k_emb)
                if score > best_score:
                    best_score = score
                    name = k_name

            if best_score < SIMILARITY_THRESHOLD:
                name = "Unknown"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("High Accuracy Face Recognition (ONNX Runtime)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
