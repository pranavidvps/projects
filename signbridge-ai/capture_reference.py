import cv2
import mediapipe as mp
import time
import json
import os

from core.hand_features import get_hand_features


SIGN_NAME = "A"   # Change this later


# -------------------------
# MEDIAPIPE SETUP
# -------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),

    running_mode=RunningMode.IMAGE,

    num_hands=2,

    min_hand_detection_confidence=0.35,

    min_hand_presence_confidence=0.35,

    min_tracking_confidence=0.35
)

landmarker = HandLandmarker.create_from_options(options)


# -------------------------
# CREATE SIGN FOLDER
# -------------------------

save_folder = os.path.join(
    "reference_signs",
    SIGN_NAME
)

os.makedirs(save_folder, exist_ok=True)


# -------------------------
# CAMERA
# -------------------------

cap = cv2.VideoCapture(0)

start_time = time.time()

print(f"Capturing reference for sign: {SIGN_NAME}")
print("Press SPACE to save the hand pose.")
print("Press Q to quit.")


while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(
        (time.time() - start_time) * 1000
    )

    result = landmarker.detect(mp_image)
    hand_count = len(result.hand_landmarks)

    current_features = None


    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]

        current_features = get_hand_features(
            hand_landmarks
        )

        cv2.putText(
            frame,
            "HAND DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "SHOW YOUR HAND",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.putText(
        frame,
        f"REFERENCE SIGN: {SIGN_NAME}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "SPACE = SAVE | Q = QUIT",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    cv2.imshow(
        "SignBridge - Capture Reference",
        frame
    )
    cv2.putText(

    frame,

    f"Hands: {hand_count}",

    (30, 140),

    cv2.FONT_HERSHEY_SIMPLEX,

    0.7,

    (255, 255, 0),

    2
)


    key = cv2.waitKey(1) & 0xFF


    # -------------------------
    # SAVE REFERENCE
    # -------------------------

    if key == ord(" ") and current_features:

        save_path = os.path.join(
            save_folder,
            "features.json"
        )

        with open(save_path, "w") as file:

            json.dump(
                current_features,
                file,
                indent=4
            )

        print(f"\nReference saved successfully!")
        print(f"Location: {save_path}")

        break


    elif key == ord("q"):

        break


cap.release()

landmarker.close()

cv2.destroyAllWindows()