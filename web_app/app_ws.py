from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import torch
from collections import deque
from ultralytics import YOLO
import mediapipe as mp
import base64
from pathlib import Path
import time
from collections import Counter

from web_app.model_def import SignLanguageModel
from sklearn.preprocessing import LabelEncoder

app = FastAPI()

app.mount("/static", StaticFiles(directory="web_app/static"), name="static")

# === Load YOLO ===
yolo_model = YOLO("models/yolo11n.pt")

# === Load SignLanguageModel ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
num_classes = 20
# Prefer the canonical model name, but support training output suffixes.
model_path = Path("models/best_web_model.pth")
model_available = False
if not model_path.exists():
    fallback_path = Path("models/best_web_model_2.pth")
    if fallback_path.exists():
        model_path = fallback_path
if model_path.exists():
    try:
        state_dict = torch.load(str(model_path), map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        cnn_out = state_dict["pose_branch.cnn.4.weight"].shape[0]
        lstm_hidden = state_dict["pose_branch.lstm.weight_hh_l0"].shape[1]
        num_classes = state_dict["classifier.3.weight"].shape[0]

        model = SignLanguageModel(
            cnn_out=cnn_out,
            lstm_hidden=lstm_hidden,
            num_classes=num_classes,
            bidirectional=True,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        model_available = True
    except Exception as e:
        print(f"[WARN] Failed to load model checkpoint: {e}")
else:
    print(
        "[WARN] No web model checkpoint found. Expected one of: "
        "models/best_web_model.pth or models/best_web_model_2.pth"
    )

# === Mediapipe ===
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Label encoder ===
encoder = LabelEncoder()
default_classes = np.array([
    'alright', 'bad', 'beautiful', 'blind', 'deaf', 'good',
    'good_afternoon', 'good_morning', 'happy', 'he', 'hello',
    'how_are_you', 'i', 'it', 'loud', 'no_sign', 'quiet',
    'sad', 'she', 'you'
])
encoder.classes_ = default_classes

labels_path = Path("datasets/landmarks_masked/y.npy")
if labels_path.exists():
    dataset_classes = np.unique(np.load(str(labels_path))).astype(str)
    if len(dataset_classes) == num_classes:
        encoder.classes_ = dataset_classes
        print(f"[INFO] Loaded {len(dataset_classes)} classes from {labels_path}")
    else:
        print(
            f"[WARN] Class count mismatch: checkpoint={num_classes}, "
            f"dataset_labels={len(dataset_classes)}. Using default labels."
        )
elif num_classes != len(default_classes):
    encoder.classes_ = np.array([f"class_{i}" for i in range(num_classes)])
    print(
        f"[WARN] No dataset labels found at {labels_path}. "
        "Using generic class names."
    )

SEQUENCE_LENGTH = 24
CONFIDENCE_THRESHOLD = 0.5
PREDICTION_STABILITY_WINDOW = 4
PREDICTION_COOLDOWN_SEC = 1.0

pose_seq = deque(maxlen=SEQUENCE_LENGTH)
face_seq = deque(maxlen=SEQUENCE_LENGTH)
lhand_seq = deque(maxlen=SEQUENCE_LENGTH)
rhand_seq = deque(maxlen=SEQUENCE_LENGTH)
pose_mask_seq = deque(maxlen=SEQUENCE_LENGTH)
face_mask_seq = deque(maxlen=SEQUENCE_LENGTH)
lhand_mask_seq = deque(maxlen=SEQUENCE_LENGTH)
rhand_mask_seq = deque(maxlen=SEQUENCE_LENGTH)

inference_enabled = False  # <-- FLAG

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("web_app/static/index.html") as f:
        return HTMLResponse(f.read())


@app.get("/ws")
async def ws_http_fallback():
    return JSONResponse(
        status_code=426,
        content={
            "detail": "This endpoint expects a WebSocket upgrade. Connect using ws://<host>/ws."
        },
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    inference_enabled = False

    await websocket.accept()
    last_final_word = "..."
    last_emitted_word = None
    last_emit_time = 0.0
    recent_predictions = deque(maxlen=PREDICTION_STABILITY_WINDOW)

    try:
        while True:
            data = await websocket.receive_text()

            if data in {"RESET", "START", "STOP"}:
                # Clear sequence buffers when requested.
                if data in {"RESET", "START"}:
                    pose_seq.clear()
                    face_seq.clear()
                    lhand_seq.clear()
                    rhand_seq.clear()
                    pose_mask_seq.clear()
                    face_mask_seq.clear()
                    lhand_mask_seq.clear()
                    rhand_mask_seq.clear()
                    last_final_word = "..."
                    last_emitted_word = None
                    last_emit_time = 0.0
                    recent_predictions.clear()

                if data == "START":
                    inference_enabled = True
                    print("[INFO] Inference started.")
                elif data == "STOP":
                    inference_enabled = False
                    print("[INFO] Inference stopped.")
                else:
                    print("[INFO] Buffer cleared manually.")

                continue

            # === Otherwise treat as frame ===
            img_data = base64.b64decode(data.split(",")[1])
            np_img = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            h, w, _ = frame.shape

            # === YOLO detects person ===
            # results_yolo = yolo_model.predict(
            #     source=frame,
            #     conf=0.3,
            #     classes=[0],
            #     verbose=False
            # )
            # detections = results_yolo[0].boxes.xyxy.cpu().numpy() if len(results_yolo) > 0 else []

            # if len(detections) > 0:
            #     x1, y1, x2, y2 = detections[0].astype(int)
            #     x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            #     cropped = frame[y1:y2, x1:x2]
            # else:
            #     cropped = frame

            cropped = cv2.resize(frame, (640, 480))
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            def get_data(landmarks, size, vis=False):
                if landmarks:
                    if vis:
                        return np.array([[l.x, l.y, l.z, l.visibility] for l in landmarks.landmark])
                    else:
                        return np.array([[l.x, l.y, l.z] for l in landmarks.landmark])
                else:
                    return np.zeros(size)

            pose = get_data(results.pose_landmarks, (33, 4), True)
            face = get_data(results.face_landmarks, (468, 3))
            lhand = get_data(results.left_hand_landmarks, (21, 3))
            rhand = get_data(results.right_hand_landmarks, (21, 3))

            pose_seq.append(pose)
            face_seq.append(face)
            lhand_seq.append(lhand)
            rhand_seq.append(rhand)
            pose_mask_seq.append(1.0 if np.any(pose) else 0.0)
            face_mask_seq.append(1.0 if np.any(face) else 0.0)
            lhand_mask_seq.append(1.0 if np.any(lhand) else 0.0)
            rhand_mask_seq.append(1.0 if np.any(rhand) else 0.0)

            if not model_available:
                await websocket.send_json({"word": "model_unavailable"})
                continue

            if inference_enabled and len(pose_seq) == SEQUENCE_LENGTH:
                pose_tensor = torch.tensor(np.stack(pose_seq), dtype=torch.float32).unsqueeze(0).to(device)
                face_tensor = torch.tensor(np.stack(face_seq), dtype=torch.float32).unsqueeze(0).to(device)
                lhand_tensor = torch.tensor(np.stack(lhand_seq), dtype=torch.float32).unsqueeze(0).to(device)
                rhand_tensor = torch.tensor(np.stack(rhand_seq), dtype=torch.float32).unsqueeze(0).to(device)
                pose_mask = torch.tensor(np.stack(pose_mask_seq), dtype=torch.float32).unsqueeze(0).to(device)
                face_mask = torch.tensor(np.stack(face_mask_seq), dtype=torch.float32).unsqueeze(0).to(device)
                lhand_mask = torch.tensor(np.stack(lhand_mask_seq), dtype=torch.float32).unsqueeze(0).to(device)
                rhand_mask = torch.tensor(np.stack(rhand_mask_seq), dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(
                        pose_tensor, face_tensor, lhand_tensor, rhand_tensor,
                        pose_mask, face_mask, lhand_mask, rhand_mask
                    )
                    probs = torch.softmax(logits, dim=1)
                    pred_idx = torch.argmax(probs, dim=1).item()
                    confidence = probs[0, pred_idx].item()

                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_word = encoder.inverse_transform([pred_idx])[0]
                    else:
                        predicted_word = "no_sign"

                recent_predictions.append(predicted_word)
                now = time.time()

                if len(recent_predictions) == PREDICTION_STABILITY_WINDOW:
                    most_common_word, count = Counter(recent_predictions).most_common(1)[0]
                    is_stable = count >= (PREDICTION_STABILITY_WINDOW - 1)

                    if (
                        is_stable
                        and most_common_word != "no_sign"
                        and most_common_word != last_emitted_word
                        and (now - last_emit_time) >= PREDICTION_COOLDOWN_SEC
                    ):
                        await websocket.send_json({"word": most_common_word})
                        print(f"[UI_TRANSLATION] {most_common_word}")
                        last_final_word = most_common_word
                        last_emitted_word = most_common_word
                        last_emit_time = now

    except WebSocketDisconnect:
        print("[INFO] WebSocket disconnected cleanly.")
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        if not websocket.client_state.name == "DISCONNECTED":
            await websocket.close()
