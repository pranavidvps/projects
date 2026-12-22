# import cv2
# import time
# import joblib
# import mediapipe as mp
# import sys
# import numpy as np
# import threading
# import queue
# from collections import deque, Counter
# from core.live_features import build_live_feature_candidates
# from core.coach import generate_feedback
# from core.generative_coach import generate_ai_feedback
# from core.reference import load_reference_image
# # CONFIG
# MODEL_PATH = "trained_models/signbridge_classifier.joblib"
# PREDICTION_HISTORY = 12
# MIN_CONFIDENCE = 0.15
# DETECTION_HOLD_TIME = 1.5
# DEBUG_MODE = True
# # SELECTED SIGN
# if len(sys.argv) > 1:
#     SELECTED_SIGN = sys.argv[1].upper()
# else:
#     SELECTED_SIGN = "A"
# VALID_SIGNS = [chr(i) for i in range(ord("A"),ord("Z") + 1)]
# if SELECTED_SIGN not in VALID_SIGNS:
#     print(
#         "Invalid sign. "
#         "Please choose a letter from A to Z."
#     )
#     sys.exit()
# # LOAD MODEL
# print("Loading SignBridge classifier...")
# model = joblib.load(MODEL_PATH)
# print("Model loaded successfully.")
# # LOAD REFERENCE IMAGE
# reference_image = load_reference_image(SELECTED_SIGN,target_width=240,target_height=175)
# # MEDIAPIPE SETUP
# BaseOptions = mp.tasks.BaseOptions
# HandLandmarker = (mp.tasks.vision.HandLandmarker)
# HandLandmarkerOptions = (mp.tasks.vision.HandLandmarkerOptions)
# RunningMode = (mp.tasks.vision.RunningMode)
# options = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=("models/hand_landmarker.task")),
#     running_mode=RunningMode.VIDEO,
#     num_hands=2,
#     min_hand_detection_confidence=0.4,
#     min_hand_presence_confidence=0.4,
#     min_tracking_confidence=0.4
# )
# landmarker = (HandLandmarker.create_from_options(options))
# # HAND CONNECTIONS
# HAND_CONNECTIONS = [
#     (0, 1),
#     (1, 2),
#     (2, 3),
#     (3, 4),
#     (0, 5),
#     (5, 6),
#     (6, 7),
#     (7, 8),
#     (0, 9),
#     (9, 10),
#     (10, 11),
#     (11, 12),
#     (0, 13),
#     (13, 14),
#     (14, 15),
#     (15, 16),
#     (0, 17),
#     (17, 18),
#     (18, 19),
#     (19, 20),
#     (5, 9),
#     (9, 13),
#     (13, 17),
#     (17, 0)
# ]
# # DRAW HAND SKELETON
# def draw_hand_skeleton(frame,landmarks):
#     height, width, _ = frame.shape
#     # Draw connections
#     for start, end in HAND_CONNECTIONS:
#         start_point = landmarks[start]
#         end_point = landmarks[end]
#         x1 = int(start_point.x * width)
#         y1 = int(start_point.y * height)
#         x2 = int(end_point.x * width)
#         y2 = int(end_point.y * height)
#         cv2.line(frame,(x1, y1),(x2, y2),(255, 255, 255),2 )
#     # Draw landmarks
#     for landmark in landmarks:
#         x = int(landmark.x * width)
#         y = int(landmark.y * height)
#         cv2.circle(frame,(x, y),5,(0, 0, 255),-1)
# # FLIP X COORDINATES
# def flip_x(X):
#     X_new = X.copy()
#     for column in X_new.columns:
#         if "_x_" in column:
#             values = (X_new[column].copy())
#             valid_mask = (values != -1)
#             X_new.loc[valid_mask,column] = (1.0-values[valid_mask])
#     return X_new
# # PREDICTION SMOOTHING
# prediction_history = deque(maxlen=PREDICTION_HISTORY)
# def get_smoothed_prediction(prediction):
#     prediction_history.append(prediction)
#     counter = Counter(prediction_history)
#     return (counter.most_common(1)[0][0])
# # DRAW REFERENCE IMAGE
# def draw_reference_image(frame,image):
#     if image is None:
#         return frame
#     frame_height, frame_width, _ = (frame.shape)
#     image_height, image_width, _ = (image.shape)
#     margin_x = 30
#     margin_y = 30
#     x1 = (frame_width-image_width-margin_x)
#     y1 = margin_y
#     x2 = (x1+image_width)
#     y2 = (y1+image_height)
#     if (
#         x1 < 0
#         or y1 < 0
#         or x2 > frame_width
#         or y2 > frame_height):
#         return frame
#     frame[y1:y2,x1:x2] = image
#     cv2.rectangle(frame,(x1, y1),(x2, y2),(255, 255, 255),2)
#     cv2.putText(frame,f"REFERENCE: {SELECTED_SIGN}",(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255, 255, 255),2)
#     return frame
# # LAST STABLE DETECTION
# # Prevents DETECTED text from disappearing immediately when
# # MediaPipe temporarily loses the hand.
# last_detected_sign = None
# last_detection_confidence = 0.0
# last_detection_time = 0.0
# # GENERATIVE AI COACH STATE
# ai_coach_message = ("Press G to get personalized AI coaching.")
# ai_coach_requested = False
# ai_request_running = False
# # Stores Gemini responses until the main webcam loop reads them
# ai_result_queue = queue.Queue(maxsize=1)
# # BACKGROUND GEMINI WORKER
# def run_ai_coach_in_background(selected_sign,detected_sign,confidence,rule_based_feedback):
#     try:
#         response = generate_ai_feedback(selected_sign=selected_sign,detected_sign=detected_sign,confidence=confidence,rule_based_feedback=rule_based_feedback)
#         ai_result_queue.put(response)
#     except Exception as error:
#         print("Background AI Coach error:", error)
#         ai_result_queue.put(rule_based_feedback)
# # CAMERA SETUP
# cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH,1150)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT,620)
# cv2.namedWindow("SignBridge",cv2.WINDOW_NORMAL)
# cv2.resizeWindow("SignBridge",1150,620)
# start_time = (time.perf_counter())
# # MAIN LOOP
# while cap.isOpened():
#     success, frame = cap.read()
#     if not success:
#         break
#     # Mirror webcam
#     frame = cv2.flip(frame,1)
#     # Convert frame to RGB
#     rgb_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
#     mp_image = mp.Image(image_format=(mp.ImageFormat.SRGB),data=rgb_frame)
#     timestamp_ms = int((time.perf_counter()-start_time)*1000)
#     # MediaPipe detection
#     result = (landmarker.detect_for_video(mp_image,timestamp_ms))
#     # Current prediction
#     predicted_sign = None
#     confidence = 0.0
#     smoothed_sign = None
#     # HANDS DETECTED
#     if result.hand_landmarks:
#         # Draw skeleton
#         for hand in result.hand_landmarks:
#             draw_hand_skeleton(frame,hand)
#         # Build feature candidates
#         candidates = (build_live_feature_candidates(result.hand_landmarks,result.handedness))
#         # Collect probabilities from all candidates
#         all_probabilities = []
#         for candidate in candidates:
#             X_candidate = (candidate["features"])
#             # Match webcam orientation
#             # with the training representation.
#             X_candidate = (flip_x(X_candidate))
#             probabilities = (model.predict_proba(X_candidate)[0])
#             all_probabilities.append(probabilities)
#             # Optional debug output
#             if DEBUG_MODE:
#                 top_indices = (
#                     probabilities
#                     .argsort()[-5:]
#                     [::-1]
#             )
#                 top_predictions = []
#                 for idx in top_indices:
#                     letter = chr(ord("A")+int(model.classes_[idx]))
#                     score = (probabilities[idx])
#                     top_predictions.append(( letter,round( score, 4)))
#                 print(candidate["name"],top_predictions)
#         # ----------------------------------------------------
#         # Average candidate probabilities
#         #
#         # This is more stable than simply choosing whichever
#         # candidate produces the highest single probability.
#         # ----------------------------------------------------
#         if len(all_probabilities) > 0:
#             average_probabilities = (np.mean(all_probabilities,axis=0))
#             best_index = int(np.argmax(average_probabilities))
#             best_prediction = (model.classes_[best_index])
#             best_confidence = float(average_probabilities[best_index])
#             predicted_sign = chr(ord("A")+int(best_prediction))
#             confidence = (best_confidence)
#             # ------------------------------------------------
#             # Only add reasonably confident predictions
#             # to smoothing history.
#             # ------------------------------------------------
#             if confidence >= MIN_CONFIDENCE:
#                 smoothed_sign = (get_smoothed_prediction(predicted_sign))
#                 # Save stable detection
#                 last_detected_sign = (smoothed_sign)
#                 last_detection_confidence = (confidence)
#                 last_detection_time = (time.perf_counter())
#     # KEEP LAST DETECTION VISIBLE
#     current_time = (time.perf_counter())
#     if smoothed_sign is None:
#         if (last_detected_sign is not None and(current_time-last_detection_time)<= DETECTION_HOLD_TIME):
#             smoothed_sign = (last_detected_sign)
#             confidence = (last_detection_confidence)
#     # UI: LEARNING SIGN
#     cv2.putText(frame,f"LEARNING: {SELECTED_SIGN}",(30, 60),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 255, 255),2)
#     # UI: DETECTED SIGN
#     if smoothed_sign:
#         prediction_text = (f"DETECTED: {smoothed_sign}")
#         cv2.putText(frame,prediction_text,(30, 105),cv2.FONT_HERSHEY_SIMPLEX,0.9,(200, 200, 200),2)
#         confidence_text = (f"Confidence: " f"{confidence * 100:.1f}%")
#         cv2.putText(frame,confidence_text,(30, 140),cv2.FONT_HERSHEY_SIMPLEX,0.6,(180, 180, 180),2)
#     else:
#         cv2.putText(frame,"DETECTED: --",(30, 105),cv2.FONT_HERSHEY_SIMPLEX,0.9,(150, 150, 150),2)
#     # DRAW REFERENCE IMAGE

#     frame = draw_reference_image(frame,reference_image)
#     # GENERATE COACH FEEDBACK
#     message = generate_feedback(selected_sign=SELECTED_SIGN,detected_sign=smoothed_sign,hand_landmarks=(result.hand_landmarks))
#     # AI COACH PANEL
#     height, width, _ = (frame.shape)
#     panel_height = 85
#     overlay = frame.copy()
#     cv2.rectangle(overlay,(0,height - panel_height),(width,height),(0, 0, 0),-1)
#     frame = cv2.addWeighted(overlay,0.85,frame,0.15,0)
#     cv2.putText(frame,"AI COACH",(40,height - 50),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255, 255, 255),2)
#     cv2.putText(frame,ai_coach_message if ai_coach_requested else message,(40,height - 18),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255, 255, 255),2)
# # CHECK FOR BACKGROUND GEMINI RESPONSE
#     try:
#         ai_response = ai_result_queue.get_nowait()
#         ai_coach_message = ai_response
#         ai_coach_requested = True
#         ai_request_running = False
#         print("\nGemini AI Coach:")
#         print(ai_coach_message)
#     except queue.Empty:
#         pass
#     # SHOW WINDOW AND HANDLE KEYBOARD INPUT
#     cv2.imshow("SignBridge", frame)
#     key = cv2.waitKey(1) & 0xFF
#     if key != 255:
#         print("KEY PRESSED:", key)
#     # Quit application
#     if key == ord("q"):
#         break
#     # Request Gemini AI coaching in the background
#     if key == ord("g"):
#         if not ai_request_running:
#             print("DEBUG: Starting Gemini background thread...")
#             print("\nGenerating AI coaching feedback...")
#             ai_request_running = True
#             ai_coach_message = "Generating AI feedback..."
#             ai_coach_requested = True
#             ai_thread = threading.Thread(
#                 target=run_ai_coach_in_background,
#                 args=(
#                     SELECTED_SIGN,
#                     smoothed_sign,
#                     confidence,
#                     message
#                 ),
#                 daemon=True
#             )
#             ai_thread.start()
#             print("DEBUG: Gemini thread started!")
#         else:
#             print("AI Coach is already generating a response.")
# # CLEANUP
# cap.release()
# landmarker.close()
# cv2.destroyAllWindows()
import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
import sys
import time
import queue
import threading
import textwrap
from collections import deque
import cv2
import joblib
import numpy as np
import mediapipe as mp
from core.live_features import build_live_feature_candidates
from core.coach import generate_feedback
from core.generative_coach import generate_ai_feedback
from core.reference import load_reference_image
from core.isl_retriever import retrieve_sign_information

MODEL_PATH = "trained_models/signbridge_classifier.joblib"
PROB_HISTORY_LEN = 8
MIN_CONFIDENCE = 0.35
DETECTION_HOLD_TIME = 1.5
DEBUG_MODE = True  # Set to True if you want to see top-5 probabilities in terminal

if len(sys.argv) > 1:
    SELECTED_SIGN = sys.argv[1].upper()
else:
    SELECTED_SIGN = "A"

VALID_SIGNS = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
if SELECTED_SIGN not in VALID_SIGNS:
    print("Invalid sign. Please choose a letter from A to Z.")
    sys.exit()

print("Loading SignBridge classifier...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully.")


def get_or_build_reference_card(sign, target_width=240, target_height=175):
    """
    Loads references/<SIGN>.jpg if available; otherwise generates a clean
    visual anatomy reference card from knowledge_base/isl_alphabet.json
    so all 26 letters (A-Z) display a helpful card in the top-right corner.
    """
    img = load_reference_image(sign, target_width=target_width, target_height=target_height)
    if img is not None:
        return img

    card = np.full((target_height, target_width, 3), (35, 40, 48), dtype=np.uint8)
    info = retrieve_sign_information(sign)
    uses_two = info.get("uses_two_hands", True) if info else True
    hand_str = "2 Hands Required" if uses_two else "1 Hand Required"

    cv2.putText(
        card, f"SIGN: {sign}", (18, 42),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 220, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        card, hand_str, (18, 74),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1, cv2.LINE_AA
    )

    if info and "primary_hand" in info:
        fs = info["primary_hand"].get("finger_states", {})
        y_pos = 102
        for finger in ["thumb", "index", "middle", "ring", "pinky"]:
            state = fs.get(finger, "").split(" ")[0]
            cv2.putText(
                card, f"{finger.capitalize()}: {state}", (18, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA
            )
            y_pos += 15

    return card


reference_image = get_or_build_reference_card(SELECTED_SIGN)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.25,
    min_hand_presence_confidence=0.25,
    min_tracking_confidence=0.25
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

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_for_mediapipe(frame_bgr):
    """Brightens dark hands slightly and pads 16:9 frames to 1:1 square for accurate 3D geometry."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = CLAHE.apply(l)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    h, w, _ = enhanced_bgr.shape
    sq_size = max(h, w)
    pad_top = (sq_size - h) // 2
    pad_bottom = sq_size - h - pad_top
    pad_left = (sq_size - w) // 2
    pad_right = sq_size - w - pad_left

    square_bgr = cv2.copyMakeBorder(
        enhanced_bgr, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    square_rgb = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2RGB)
    return square_rgb, sq_size, pad_left, pad_top


def draw_hand_skeleton(frame, landmarks, sq_size, pad_left, pad_top):
    for start, end in HAND_CONNECTIONS:
        p1, p2 = landmarks[start], landmarks[end]
        x1 = int(p1.x * sq_size - pad_left)
        y1 = int(p1.y * sq_size - pad_top)
        x2 = int(p2.x * sq_size - pad_left)
        y2 = int(p2.y * sq_size - pad_top)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    for lm in landmarks:
        x = int(lm.x * sq_size - pad_left)
        y = int(lm.y * sq_size - pad_top)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


prob_history = deque(maxlen=PROB_HISTORY_LEN)


def draw_reference_image(frame, image):
    if image is None:
        return frame
    frame_height, frame_width, _ = frame.shape
    image_height, image_width, _ = image.shape
    margin_x = 30
    margin_y = 30
    x1 = frame_width - image_width - margin_x
    y1 = margin_y
    x2 = x1 + image_width
    y2 = y1 + image_height
    if x1 < 0 or y1 < 0 or x2 > frame_width or y2 > frame_height:
        return frame
    frame[y1:y2, x1:x2] = image
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(
        frame,
        f"REFERENCE: {SELECTED_SIGN}",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    return frame


def draw_wrapped_text(frame, text, x, y_start, max_width_px):
    if not text:
        return
    clean_text = " ".join(str(text).replace("\n", " ").split())
    (char_w, _), _ = cv2.getTextSize("a", cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    max_chars = max(35, int(max_width_px / max(char_w, 1)))
    lines = textwrap.wrap(clean_text, width=max_chars)[:3]

    for idx, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y_start + idx * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


last_detected_sign = None
last_detection_confidence = 0.0
last_detection_time = 0.0
ai_coach_message = "Press G to get personalized AI coaching."
ai_coach_requested = False
ai_request_running = False
ai_result_queue = queue.Queue()


def run_ai_coach_in_background(
    selected_sign,
    detected_sign,
    confidence,
    rule_based_feedback,
    hand_landmarks=None
):
    try:
        lm_snapshot = list(hand_landmarks) if hand_landmarks else None
        response = generate_ai_feedback(
            selected_sign=selected_sign,
            detected_sign=detected_sign,
            confidence=confidence,
            rule_based_feedback=rule_based_feedback,
            hand_landmarks=lm_snapshot
        )
        ai_result_queue.put(response)
    except Exception as error:
        print("Background AI Coach error:", error)
        ai_result_queue.put(rule_based_feedback)


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1150)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 620)
cv2.namedWindow("SignBridge", cv2.WINDOW_NORMAL)
cv2.resizeWindow("SignBridge", 1150, 620)

start_time = time.perf_counter()
last_timestamp_ms = -1

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame is None:
            break

        frame = cv2.flip(frame, 1)
        square_rgb, sq_size, pad_left, pad_top = preprocess_for_mediapipe(frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=square_rgb)

        timestamp_ms = int((time.perf_counter() - start_time) * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        predicted_sign = None
        confidence = 0.0
        smoothed_sign = None

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                draw_hand_skeleton(frame, hand, sq_size, pad_left, pad_top)

            candidates = build_live_feature_candidates(
                result.hand_landmarks,
                result.handedness
            )

            all_probabilities = []
            for candidate in candidates:
                probabilities = model.predict_proba(candidate["features"])[0]
                all_probabilities.append(probabilities)

                if DEBUG_MODE:
                    top_indices = probabilities.argsort()[-5:][::-1]
                    top_predictions = [
                        (chr(ord("A") + int(model.classes_[idx])), round(float(probabilities[idx]), 4))
                        for idx in top_indices
                    ]
                    print(candidate["name"], top_predictions)

            if len(all_probabilities) > 0:
                best_candidate_probs = max(all_probabilities, key=lambda p: float(np.max(p)))
                prob_history.append(best_candidate_probs)
                avg_probs = np.mean(prob_history, axis=0)

                best_index = int(np.argmax(avg_probs))
                best_prediction = model.classes_[best_index]
                best_confidence = float(avg_probs[best_index])
                predicted_sign = chr(ord("A") + int(best_prediction))
                confidence = best_confidence

                if confidence >= MIN_CONFIDENCE:
                    smoothed_sign = predicted_sign
                    last_detected_sign = smoothed_sign
                    last_detection_confidence = confidence
                    last_detection_time = time.perf_counter()
        else:
            prob_history.clear()

        current_time = time.perf_counter()
        if smoothed_sign is None:
            if (
                last_detected_sign is not None
                and (current_time - last_detection_time) <= DETECTION_HOLD_TIME
            ):
                smoothed_sign = last_detected_sign
                confidence = last_detection_confidence

        # UI: LEARNING SIGN & LETTER NAVIGATION HINT
        cv2.putText(
            frame,
            f"LEARNING: {SELECTED_SIGN}   ([P] Prev | [N] Next)",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        # UI: DETECTED SIGN
        if smoothed_sign:
            match_color = (80, 240, 100) if smoothed_sign == SELECTED_SIGN else (200, 200, 200)
            cv2.putText(
                frame,
                f"DETECTED: {smoothed_sign}",
                (30, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                match_color,
                2
            )
            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (30, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (180, 180, 180),
                2
            )
        else:
            cv2.putText(
                frame,
                "DETECTED: --",
                (30, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (150, 150, 150),
                2
            )

        # DRAW REFERENCE IMAGE / CARD
        frame = draw_reference_image(frame, reference_image)

        # GENERATE LIVE RULE-BASED COACH FEEDBACK
        message = generate_feedback(
            selected_sign=SELECTED_SIGN,
            detected_sign=smoothed_sign,
            hand_landmarks=result.hand_landmarks
        )

        # CHECK FOR BACKGROUND GEMINI RESPONSE
        try:
            while True:
                ai_response = ai_result_queue.get_nowait()
                ai_coach_message = ai_response
                ai_coach_requested = True
                ai_request_running = False
                print("\nGemini AI Coach:")
                print(ai_coach_message)
        except queue.Empty:
            pass

        # AI COACH PANEL
        height, width, _ = frame.shape
        panel_height = 125
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, height - panel_height),
            (width, height),
            (0, 0, 0),
            -1
        )
        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

        mode_badge = "GEMINI AI COACH" if ai_coach_requested else "LIVE BIOMECHANICAL COACH"
        cv2.putText(
            frame,
            f"{mode_badge}  ([G] Ask Gemini | [C] Live Coach | [P/N] Prev/Next Letter | [Q] Quit)",
            (40, height - panel_height + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 220, 255),
            2
        )

        active_message = ai_coach_message if ai_coach_requested else message
        draw_wrapped_text(
            frame,
            active_message,
            x=40,
            y_start=height - panel_height + 58,
            max_width_px=width - 80
        )

        cv2.imshow("SignBridge", frame)
        key = cv2.waitKey(1) & 0xFF

        # [Q] or [ESC] -> Quit application
        if key in (ord("q"), ord("Q"), 27):
            print("Quitting SignBridge...")
            break

        # [C] -> Switch back to real-time Live Coach
        elif key in (ord("c"), ord("C")):
            ai_coach_requested = False
            ai_request_running = False
            print("Switched to Live Coach mode.")

        # [N] or [']'] -> Next letter (A -> B -> C ...)
        elif key in (ord("n"), ord("N"), ord("]")):
            idx = VALID_SIGNS.index(SELECTED_SIGN)
            SELECTED_SIGN = VALID_SIGNS[(idx + 1) % len(VALID_SIGNS)]
            prob_history.clear()
            last_detected_sign = None
            ai_coach_requested = False
            reference_image = get_or_build_reference_card(SELECTED_SIGN)
            print(f"Switched target sign to: {SELECTED_SIGN}")

        # [P] or ['['] -> Previous letter (C -> B -> A ...)
        elif key in (ord("p"), ord("P"), ord("[")):
            idx = VALID_SIGNS.index(SELECTED_SIGN)
            SELECTED_SIGN = VALID_SIGNS[(idx - 1) % len(VALID_SIGNS)]
            prob_history.clear()
            last_detected_sign = None
            ai_coach_requested = False
            reference_image = get_or_build_reference_card(SELECTED_SIGN)
            print(f"Switched target sign to: {SELECTED_SIGN}")

        # [G] -> Request Gemini AI coaching in background thread
        elif key in (ord("g"), ord("G")):
            if not ai_request_running:
                print(f"\n[AI COACH] Requesting Gemini feedback for sign '{SELECTED_SIGN}'...")
                ai_request_running = True
                ai_coach_message = "Generating AI feedback..."
                ai_coach_requested = True
                ai_thread = threading.Thread(
                    target=run_ai_coach_in_background,
                    args=(
                        SELECTED_SIGN,
                        smoothed_sign,
                        confidence,
                        message,
                        result.hand_landmarks
                    ),
                    daemon=True
                )
                ai_thread.start()
            else:
                print("[AI COACH] Request already in progress...")

finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()