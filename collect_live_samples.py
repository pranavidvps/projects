import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import sys
import time
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

DATA_PATH = Path("data/isl_landmarks.csv")
SCHEMA_PATH = Path("trained_models/feature_schema.json")
MODEL_PATH = Path("models/hand_landmarker.task")

if len(sys.argv) < 2:
    print("Usage: python collect_live_samples.py <LETTER> [num_samples]")
    print("Example: python collect_live_samples.py C 150")
    sys.exit(1)

TARGET_LETTER = sys.argv[1].upper()
TARGET_COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 150

if len(TARGET_LETTER) != 1 or not ("A" <= TARGET_LETTER <= "Z"):
    print("Please enter a single letter from A to Z.")
    sys.exit(1)

TARGET_ID = ord(TARGET_LETTER) - ord("A")

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)
FEATURE_NAMES = schema["feature_names"]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
landmarker = HandLandmarker.create_from_options(options)


def extract_row(hand_landmarks, handedness_labels):
    row = {"uses_two_hands": 1.0 if len(hand_landmarks) >= 2 else 0.0}
    for slot in ["left_hand", "right_hand"]:
        for i in range(21):
            row[f"{slot}_x_{i}"] = -1.0
            row[f"{slot}_y_{i}"] = -1.0
            row[f"{slot}_z_{i}"] = -1.0

    for lms, h_label in zip(hand_landmarks, handedness_labels):
        if not h_label:
            continue
        name = h_label[0].category_name.lower()
        prefix = "left_hand" if name == "left" else "right_hand"
        for i, lm in enumerate(lms):
            row[f"{prefix}_x_{i}"] = float(lm.x)
            row[f"{prefix}_y_{i}"] = float(lm.y)
            row[f"{prefix}_z_{i}"] = float(lm.z)

    ordered = [row[col] for col in FEATURE_NAMES]
    ordered.append(TARGET_ID)
    return ordered


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1150)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 620)

collected = []
recording = False
start_time = time.perf_counter()
last_ts = -1
last_save = 0.0

print(f"Ready to collect {TARGET_COUNT} samples for letter '{TARGET_LETTER}'.")
print("Press [SPACE] to start/pause recording, [Q] to save & quit.")

try:
    while cap.isOpened() and len(collected) < TARGET_COUNT:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int((time.perf_counter() - start_time) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        res = landmarker.detect_for_video(mp_img, ts)
        now = time.perf_counter()

        if res.hand_landmarks and recording and (now - last_save) >= 0.04:
            collected.append(extract_row(res.hand_landmarks, res.handedness))
            last_save = now

        status_txt = "RECORDING (move hand slightly)" if recording else "PAUSED - Press [SPACE] to record"
        color = (0, 255, 0) if recording else (0, 200, 255)
        cv2.putText(frame, f"Collecting '{TARGET_LETTER}': {len(collected)}/{TARGET_COUNT}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, status_txt, (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.putText(frame, "[SPACE] Start/Pause | [Q] Save & Exit", (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        cv2.imshow("Collect SignBridge Samples", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            recording = not recording
finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

if collected:
    df_existing = pd.read_csv(DATA_PATH)
    cols = list(df_existing.columns)
    df_new = pd.DataFrame(collected, columns=cols)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    df_combined.to_csv(DATA_PATH, index=False)
    print(f"Appended {len(collected)} samples for '{TARGET_LETTER}' to {DATA_PATH}. Total rows: {len(df_combined)}")
else:
    print("No samples collected.")