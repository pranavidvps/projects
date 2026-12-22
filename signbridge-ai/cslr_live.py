from collections import deque, Counter
import json
from pathlib import Path
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIG & PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "trained_models" / "signbridge_classifier.joblib"
SCHEMA_PATH = PROJECT_ROOT / "trained_models" / "feature_schema.json"
TASK_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

SMOOTHING_WINDOW = 10
MIN_CONFIDENCE = 0.45          # Reject low-confidence transition frames
DWELL_TIME_TO_COMMIT = 0.65    # Seconds a sign must be held steady to register
REPEAT_COOLDOWN = 1.40         # Seconds before the exact same letter can repeat
AUTO_SPACE_PAUSE = 1.80        # Seconds with no hands to auto-insert a space


# ============================================================
# 2. SELF-CONTAINED FEATURE EXTRACTION
# ============================================================

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    FEATURE_NAMES = json.load(f)["feature_names"]


def create_empty_features():
    features = {"uses_two_hands": 0.0}
    for hand_name in ["left_hand", "right_hand"]:
        for i in range(21):
            features[f"{hand_name}_x_{i}"] = -1.0
            features[f"{hand_name}_y_{i}"] = -1.0
            features[f"{hand_name}_z_{i}"] = -1.0
    return features


def insert_hand(features, landmarks, prefix):
    for i, landmark in enumerate(landmarks):
        features[f"{prefix}_x_{i}"] = float(landmark.x)
        features[f"{prefix}_y_{i}"] = float(landmark.y)
        features[f"{prefix}_z_{i}"] = float(landmark.z)


def create_candidate(left_landmarks=None, right_landmarks=None, uses_two_hands=False):
    features = create_empty_features()
    if uses_two_hands:
        features["uses_two_hands"] = 1.0
    if left_landmarks is not None:
        insert_hand(features, left_landmarks, "left_hand")
    if right_landmarks is not None:
        insert_hand(features, right_landmarks, "right_hand")

    ordered = [features[col] for col in FEATURE_NAMES]
    return pd.DataFrame([ordered], columns=FEATURE_NAMES)


def build_feature_candidates(hand_landmarks, handedness_labels):
    candidates = []
    detected_hands = []

    for landmarks, handedness in zip(hand_landmarks, handedness_labels):
        if not handedness:
            continue
        hand_label = handedness[0].category_name.lower()
        if hand_label in ["left", "right"]:
            detected_hands.append({"label": hand_label, "landmarks": landmarks})

    if len(detected_hands) == 0:
        return candidates

    if len(detected_hands) == 1:
        hand = detected_hands[0]
        landmarks = hand["landmarks"]
        if hand["label"] == "left":
            orig = create_candidate(left_landmarks=landmarks, uses_two_hands=False)
            swap = create_candidate(right_landmarks=landmarks, uses_two_hands=False)
        else:
            orig = create_candidate(right_landmarks=landmarks, uses_two_hands=False)
            swap = create_candidate(left_landmarks=landmarks, uses_two_hands=False)

        candidates.append({"name": "original", "features": orig})
        candidates.append({"name": "swapped", "features": swap})
    else:
        hand1, hand2 = detected_hands[0], detected_hands[1]
        if hand1["label"] != hand2["label"]:
            if hand1["label"] == "left":
                left_hand, right_hand = hand1["landmarks"], hand2["landmarks"]
            else:
                right_hand, left_hand = hand1["landmarks"], hand2["landmarks"]
        else:
            if hand1["landmarks"][0].x <= hand2["landmarks"][0].x:
                left_hand, right_hand = hand1["landmarks"], hand2["landmarks"]
            else:
                left_hand, right_hand = hand2["landmarks"], hand1["landmarks"]

        orig = create_candidate(left_landmarks=left_hand, right_landmarks=right_hand, uses_two_hands=True)
        swap = create_candidate(left_landmarks=right_hand, right_landmarks=left_hand, uses_two_hands=True)

        candidates.append({"name": "original", "features": orig})
        candidates.append({"name": "swapped", "features": swap})

    return candidates


def flip_x(X):
    X_new = X.copy()
    for col in X_new.columns:
        if "_x_" in col:
            vals = X_new[col].copy()
            mask = vals != -1
            X_new.loc[mask, col] = 1.0 - vals[mask]
    return X_new


# ============================================================
# 3. LOAD MODEL & MEDIAPIPE
# ============================================================

print("Loading SignBridge classifier for Continuous Recognition (CSLR)...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(TASK_MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4
)
landmarker = HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (17, 0)
]


def draw_hand_skeleton(frame, landmarks):
    h, w, _ = frame.shape
    for start, end in HAND_CONNECTIONS:
        p1, p2 = landmarks[start], landmarks[end]
        cv2.line(frame, (int(p1.x * w), int(p1.y * h)), (int(p2.x * w), int(p2.y * h)), (255, 255, 255), 2)
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 0, 255), -1)


# ============================================================
# 4. CSLR TEMPORAL STATE MACHINE & WEBCAM LOOP
# ============================================================

prediction_window = deque(maxlen=SMOOTHING_WINDOW)
decoded_transcript = ""

current_candidate_sign = None
candidate_start_time = 0.0
last_committed_sign = None
last_commit_time = 0.0
last_hand_seen_time = time.perf_counter()
space_inserted_for_pause = True

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1150)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 620)
cv2.namedWindow("SignBridge - Continuous SLR", cv2.WINDOW_NORMAL)
cv2.resizeWindow("SignBridge - Continuous SLR", 1150, 620)

start_time = time.perf_counter()
last_ts = -1

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    ts = int((time.perf_counter() - start_time) * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts

    result = landmarker.detect_for_video(mp_image, ts)
    now = time.perf_counter()

    smoothed_sign = None
    confidence = 0.0
    dwell_progress = 0.0

    if result.hand_landmarks:
        last_hand_seen_time = now
        space_inserted_for_pause = False

        for hand in result.hand_landmarks:
            draw_hand_skeleton(frame, hand)

        candidates = build_feature_candidates(result.hand_landmarks, result.handedness)
        probs = [model.predict_proba(flip_x(c["features"]))[0] for c in candidates]

        if probs:
            avg_probs = np.mean(probs, axis=0)
            best_idx = int(np.argmax(avg_probs))
            confidence = float(avg_probs[best_idx])
            pred_letter = chr(ord("A") + int(model.classes_[best_idx]))

            if confidence >= MIN_CONFIDENCE:
                prediction_window.append(pred_letter)
                most_common_sign, count = Counter(prediction_window).most_common(1)[0]

                if count >= (SMOOTHING_WINDOW // 2):
                    smoothed_sign = most_common_sign

                    if smoothed_sign != current_candidate_sign:
                        current_candidate_sign = smoothed_sign
                        candidate_start_time = now
                    else:
                        held_duration = now - candidate_start_time
                        dwell_progress = min(1.0, held_duration / DWELL_TIME_TO_COMMIT)

                        can_commit = (
                            smoothed_sign != last_committed_sign
                            or (now - last_commit_time) >= REPEAT_COOLDOWN
                        )

                        if held_duration >= DWELL_TIME_TO_COMMIT and can_commit:
                            decoded_transcript += smoothed_sign
                            last_committed_sign = smoothed_sign
                            last_commit_time = now
                            candidate_start_time = now
                            prediction_window.clear()
            else:
                current_candidate_sign = None
    else:
        prediction_window.clear()
        current_candidate_sign = None
        last_committed_sign = None

        if (
            not space_inserted_for_pause
            and decoded_transcript
            and not decoded_transcript.endswith(" ")
            and (now - last_hand_seen_time) >= AUTO_SPACE_PAUSE
        ):
            decoded_transcript += " "
            space_inserted_for_pause = True

    # UI Overlay
    h, w, _ = frame.shape
    status_label = (
        f"STREAM SIGN: {smoothed_sign} ({confidence*100:.0f}%)"
        if smoothed_sign
        else "STREAM SIGN: [Transition / Idle]"
    )
    cv2.putText(
        frame,
        status_label,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (80, 230, 100) if smoothed_sign else (180, 180, 180),
        2
    )

    # Dwell progress bar
    cv2.rectangle(frame, (30, 68), (330, 86), (80, 80, 80), 2)
    if dwell_progress > 0:
        cv2.rectangle(frame, (32, 70), (32 + int(296 * dwell_progress), 84), (0, 220, 120), -1)

    # Bottom Transcript Panel
    panel_h = 120
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

    cv2.putText(
        frame,
        "CONTINUOUS SLR TRANSCRIPT  |  [SPACE] Add Space  [BACKSPACE] Delete  [C] Clear  [Q] Quit",
        (35, h - panel_h + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 220, 255),
        1,
        cv2.LINE_AA
    )

    display_transcript = decoded_transcript[-45:] + "_"
    cv2.putText(
        frame,
        display_transcript,
        (35, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("SignBridge - Continuous SLR", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("c"):
        decoded_transcript = ""
        last_committed_sign = None
    elif key == ord(" "):
        if not decoded_transcript.endswith(" "):
            decoded_transcript += " "
    elif key == 8:
        decoded_transcript = decoded_transcript[:-1]

cap.release()
landmarker.close()
cv2.destroyAllWindows()