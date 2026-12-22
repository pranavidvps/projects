# # import json
# # import pandas as pd


# # # ============================================================
# # # CONFIG
# # # ============================================================

# # SCHEMA_PATH = "trained_models/feature_schema.json"


# # # ============================================================
# # # LOAD FEATURE SCHEMA
# # # ============================================================

# # def load_feature_names():

# #     with open(SCHEMA_PATH, "r") as file:

# #         schema = json.load(file)

# #     return schema["feature_names"]


# # FEATURE_NAMES = load_feature_names()


# # # ============================================================
# # # CREATE EMPTY DATASET-COMPATIBLE FEATURE DICTIONARY
# # # ============================================================

# # def create_empty_features():

# #     features = {
# #         "uses_two_hands": 0.0
# #     }

# #     # Missing hands in the training dataset are represented
# #     # using -1 for all 21 landmark coordinates.

# #     for hand_name in [
# #         "left_hand",
# #         "right_hand"
# #     ]:

# #         for i in range(21):

# #             features[
# #                 f"{hand_name}_x_{i}"
# #             ] = -1.0

# #             features[
# #                 f"{hand_name}_y_{i}"
# #             ] = -1.0

# #             features[
# #                 f"{hand_name}_z_{i}"
# #             ] = -1.0

# #     return features


# # # ============================================================
# # # INSERT A HAND INTO A SPECIFIC FEATURE SLOT
# # # ============================================================

# # def insert_hand(
# #     features,
# #     landmarks,
# #     prefix
# # ):

# #     for i, landmark in enumerate(landmarks):

# #         features[
# #             f"{prefix}_x_{i}"
# #         ] = float(landmark.x)

# #         features[
# #             f"{prefix}_y_{i}"
# #         ] = float(landmark.y)

# #         features[
# #             f"{prefix}_z_{i}"
# #         ] = float(landmark.z)


# # # ============================================================
# # # CONVERT FEATURE DICTIONARY → DATAFRAME
# # # ============================================================

# # def features_to_dataframe(features):

# #     ordered_features = [

# #         features[column]

# #         for column in FEATURE_NAMES
# #     ]

# #     return pd.DataFrame(
# #         [ordered_features],
# #         columns=FEATURE_NAMES
# #     )


# # # ============================================================
# # # ORIGINAL FEATURE BUILDER
# # #
# # # Preserved for compatibility.
# # # ============================================================

# # def build_live_features(
# #     hand_landmarks,
# #     handedness_labels
# # ):

# #     features = create_empty_features()


# #     # --------------------------------------------------------
# #     # Two-hand flag
# #     # --------------------------------------------------------

# #     if len(hand_landmarks) >= 2:

# #         features[
# #             "uses_two_hands"
# #         ] = 1.0


# #     # --------------------------------------------------------
# #     # Insert hands according to MediaPipe handedness
# #     # --------------------------------------------------------

# #     for landmarks, handedness in zip(
# #         hand_landmarks,
# #         handedness_labels
# #     ):

# #         hand_label = (
# #             handedness[0]
# #             .category_name
# #             .lower()
# #         )


# #         if hand_label == "left":

# #             prefix = "left_hand"


# #         elif hand_label == "right":

# #             prefix = "right_hand"


# #         else:

# #             continue


# #         insert_hand(
# #             features,
# #             landmarks,
# #             prefix
# #         )


# #     return features_to_dataframe(
# #         features
# #     )


# # # ============================================================
# # # HELPER:
# # # CREATE A CANDIDATE WITH EXPLICIT HAND SLOT ASSIGNMENTS
# # # ============================================================

# # def create_candidate(
# #     left_landmarks=None,
# #     right_landmarks=None,
# #     uses_two_hands=False
# # ):

# #     features = create_empty_features()


# #     if uses_two_hands:

# #         features[
# #             "uses_two_hands"
# #         ] = 1.0


# #     if left_landmarks is not None:

# #         insert_hand(
# #             features,
# #             left_landmarks,
# #             "left_hand"
# #         )


# #     if right_landmarks is not None:

# #         insert_hand(
# #             features,
# #             right_landmarks,
# #             "right_hand"
# #         )


# #     return features_to_dataframe(
# #         features
# #     )


# # # ============================================================
# # # BUILD MULTIPLE HAND-ASSIGNMENT CANDIDATES
# # # ============================================================

# # def build_live_feature_candidates(
# #     hand_landmarks,
# #     handedness_labels
# # ):

# #     candidates = []


# #     # --------------------------------------------------------
# #     # Collect valid detected hands
# #     # --------------------------------------------------------

# #     detected_hands = []


# #     for landmarks, handedness in zip(
# #         hand_landmarks,
# #         handedness_labels
# #     ):

# #         if not handedness:

# #             continue


# #         hand_label = (
# #             handedness[0]
# #             .category_name
# #             .lower()
# #         )


# #         if hand_label in [
# #             "left",
# #             "right"
# #         ]:

# #             detected_hands.append(
# #                 {
# #                     "label": hand_label,
# #                     "landmarks": landmarks
# #                 }
# #             )


# #     # ========================================================
# #     # NO HANDS
# #     # ========================================================

# #     if len(detected_hands) == 0:

# #         return candidates


# #     # ========================================================
# #     # ONE HAND
# #     # ========================================================

# #     if len(detected_hands) == 1:


# #         hand = detected_hands[0]

# #         hand_label = hand["label"]

# #         landmarks = hand["landmarks"]


# #         # ----------------------------------------------------
# #         # Candidate 1:
# #         # Original MediaPipe assignment
# #         # ----------------------------------------------------

# #         if hand_label == "left":

# #             original_features = create_candidate(
# #                 left_landmarks=landmarks,
# #                 right_landmarks=None,
# #                 uses_two_hands=False
# #             )

# #         else:

# #             original_features = create_candidate(
# #                 left_landmarks=None,
# #                 right_landmarks=landmarks,
# #                 uses_two_hands=False
# #             )


# #         candidates.append(
# #             {
# #                 "name": "original",
# #                 "features": original_features
# #             }
# #         )


# #         # ----------------------------------------------------
# #         # Candidate 2:
# #         # Opposite dataset hand slot
# #         # ----------------------------------------------------

# #         if hand_label == "left":

# #             swapped_features = create_candidate(
# #                 left_landmarks=None,
# #                 right_landmarks=landmarks,
# #                 uses_two_hands=False
# #             )

# #         else:

# #             swapped_features = create_candidate(
# #                 left_landmarks=landmarks,
# #                 right_landmarks=None,
# #                 uses_two_hands=False
# #             )


# #         candidates.append(
# #             {
# #                 "name": "swapped_hand_slot",
# #                 "features": swapped_features
# #             }
# #         )


# #     # ========================================================
# #     # TWO HANDS
# #     # ========================================================

# #     else:


# #         hand1 = detected_hands[0]

# #         hand2 = detected_hands[1]


# #         # ----------------------------------------------------
# #         # Candidate 1:
# #         # Original MediaPipe handedness assignment
# #         # ----------------------------------------------------

# #         left_hand = None
# #         right_hand = None


# #         if hand1["label"] == "left":

# #             left_hand = hand1["landmarks"]

# #         else:

# #             right_hand = hand1["landmarks"]


# #         if hand2["label"] == "left":

# #             left_hand = hand2["landmarks"]

# #         else:

# #             right_hand = hand2["landmarks"]


# #         original_features = create_candidate(
# #             left_landmarks=left_hand,
# #             right_landmarks=right_hand,
# #             uses_two_hands=True
# #         )


# #         candidates.append(
# #             {
# #                 "name": "original",
# #                 "features": original_features
# #             }
# #         )


# #         # ----------------------------------------------------
# #         # Candidate 2:
# #         # Swap the dataset slots
# #         # ----------------------------------------------------

# #         swapped_features = create_candidate(
# #             left_landmarks=right_hand,
# #             right_landmarks=left_hand,
# #             uses_two_hands=True
# #         )


# #         candidates.append(
# #             {
# #                 "name": "swapped_hand_slots",
# #                 "features": swapped_features
# #             }
# #         )


# #     return candidates

# import os
# import time
# from dotenv import load_dotenv
# from google import genai
# from core.isl_retriever import retrieve_sign_information

# load_dotenv()

# API_KEY = os.getenv("GEMINI_API_KEY")
# MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# # Initialize client once at module load
# _CLIENT = genai.Client(api_key=API_KEY) if API_KEY else None


# def _clean_for_opencv(text):
#     """Collapse newlines and extra spaces so OpenCV putText renders cleanly."""
#     return " ".join(text.replace("\n", " ").replace("\r", " ").split())


# def generate_ai_feedback(
#     selected_sign,
#     detected_sign,
#     confidence,
#     rule_based_feedback
# ):
#     if not _CLIENT:
#         return rule_based_feedback

#     if detected_sign is None:
#         detected_sign = "No stable sign detected"

#     # Retrieve relevant information about the target letter
#     retrieved_info = retrieve_sign_information(selected_sign)

#     if retrieved_info is None:
#         retrieved_context = (
#             "No information about this letter is available "
#             "in the knowledge base."
#         )
#     elif retrieved_info.get("status") != "verified":
#         retrieved_context = (
#             "Verified ISL guidance is not available for this letter. "
#             "Do not invent hand positions or signing instructions."
#         )
#     else:
#         retrieved_context = str(retrieved_info)

#     prompt = f"""
# You are the AI practice coach for SignBridge,
# an Indian Sign Language alphabet learning application.

# MODEL PREDICTION:
# Target letter: {selected_sign}
# Detected letter: {detected_sign}
# Confidence: {confidence:.2f}

# EXISTING COACH FEEDBACK:
# {rule_based_feedback}

# RETRIEVED KNOWLEDGE BASE INFORMATION:
# {retrieved_context}

# INSTRUCTIONS:
# 1. Explain the prediction in simple, encouraging language.
# 2. Give one practical suggestion.
# 3. Use retrieved information only when its status is verified.
# 4. Never invent official ISL hand-position rules.
# 5. If verified information is unavailable, tell the learner
#    to compare their hand position with the reference image.
# 6. Keep your answer within three concise sentences (under 240 characters total if possible).
# 7. Never claim the learner signed correctly unless the
#    detected letter matches the target letter.
# """

#     for attempt in range(3):
#         try:
#             response = _CLIENT.models.generate_content(
#                 model=MODEL_NAME,
#                 contents=prompt
#             )

#             if response.text:
#                 return _clean_for_opencv(response.text.strip())

#             return rule_based_feedback

#         except Exception as error:
#             error_message = str(error)
#             print(
#                 f"Gemini attempt {attempt + 1}/3 failed: "
#                 f"{error_message}"
#             )

#             if "503" in error_message or "429" in error_message:
#                 if attempt < 2:
#                     time.sleep(2 * (attempt + 1))
#                     continue

#             break

#     print("Gemini unavailable. Using rule-based feedback.")
#     return rule_based_feedback


# if __name__ == "__main__":
#     print("Testing SignBridge RAG + Gemini...\n")

#     feedback = generate_ai_feedback(
#         selected_sign="A",
#         detected_sign="B",
#         confidence=0.87,
#         rule_based_feedback=(
#             "You're currently closer to B. "
#             "Adjust your hand shape toward A."
#         )
#     )

#     print("\nAI Coach response:")
#     print(feedback)

# import json
# from pathlib import Path
# import pandas as pd

# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# SCHEMA_PATH = PROJECT_ROOT / "trained_models" / "feature_schema.json"

# def load_feature_names():
#     with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
#         schema = json.load(file)
#     return schema["feature_names"]

# FEATURE_NAMES = load_feature_names()

# def create_empty_features():
#     features = {
#         "uses_two_hands": 0.0
#     }
#     for hand_name in ["left_hand", "right_hand"]:
#         for i in range(21):
#             features[f"{hand_name}_x_{i}"] = -1.0
#             features[f"{hand_name}_y_{i}"] = -1.0
#             features[f"{hand_name}_z_{i}"] = -1.0

#     return features

# def insert_hand(features, landmarks, prefix):
#     for i, landmark in enumerate(landmarks):
#         features[f"{prefix}_x_{i}"] = float(landmark.x)
#         features[f"{prefix}_y_{i}"] = float(landmark.y)
#         features[f"{prefix}_z_{i}"] = float(landmark.z)

# def features_to_dataframe(features):
#     ordered_features = [features[column] for column in FEATURE_NAMES]
#     return pd.DataFrame([ordered_features], columns=FEATURE_NAMES)

# def create_candidate(
#     left_landmarks=None,
#     right_landmarks=None,
#     uses_two_hands=False
# ):
#     features = create_empty_features()

#     if uses_two_hands:
#         features["uses_two_hands"] = 1.0

#     if left_landmarks is not None:
#         insert_hand(features, left_landmarks, "left_hand")

#     if right_landmarks is not None:
#         insert_hand(features, right_landmarks, "right_hand")

#     return features_to_dataframe(features)

# def build_live_feature_candidates(hand_landmarks, handedness_labels):
#     candidates = []
#     detected_hands = []

#     for landmarks, handedness in zip(hand_landmarks, handedness_labels):
#         if not handedness:
#             continue

#         hand_label = handedness[0].category_name.lower()

#         if hand_label in ["left", "right"]:
#             detected_hands.append(
#                 {
#                     "label": hand_label,
#                     "landmarks": landmarks
#                 }
#             )

#     if len(detected_hands) == 0:
#         return candidates

#     if len(detected_hands) == 1:
#         hand = detected_hands[0]
#         hand_label = hand["label"]
#         landmarks = hand["landmarks"]

#         if hand_label == "left":
#             original_features = create_candidate(left_landmarks=landmarks, right_landmarks=None, uses_two_hands=False)
#             swapped_features = create_candidate(left_landmarks=None, right_landmarks=landmarks, uses_two_hands=False)
#         else:
#             original_features = create_candidate(
#                 left_landmarks=None,
#                 right_landmarks=landmarks,
#                 uses_two_hands=False
#             )
#             swapped_features = create_candidate(
#                 left_landmarks=landmarks,
#                 right_landmarks=None,
#                 uses_two_hands=False
#             )

#         candidates.append({"name": "original", "features": original_features})
#         candidates.append({"name": "swapped_hand_slot", "features": swapped_features})

#     else:
#         hand1 = detected_hands[0]
#         hand2 = detected_hands[1]

#         if hand1["label"] != hand2["label"]:
#             if hand1["label"] == "left":
#                 left_hand = hand1["landmarks"]
#                 right_hand = hand2["landmarks"]
#             else:
#                 right_hand = hand1["landmarks"]
#                 left_hand = hand2["landmarks"]
#         else:
#             if hand1["landmarks"][0].x <= hand2["landmarks"][0].x:
#                 left_hand = hand1["landmarks"]
#                 right_hand = hand2["landmarks"]
#             else:
#                 left_hand = hand2["landmarks"]
#                 right_hand = hand1["landmarks"]

#         original_features = create_candidate(
#             left_landmarks=left_hand,
#             right_landmarks=right_hand,
#             uses_two_hands=True
#         )
#         swapped_features = create_candidate(
#             left_landmarks=right_hand,
#             right_landmarks=left_hand,
#             uses_two_hands=True
#         )

#         candidates.append({"name": "original", "features": original_features})
#         candidates.append({"name": "swapped_hand_slots", "features": swapped_features})

#     return candidates
import numpy as np
from core.engineered_features import row_127_to_168


def _pack_127(left_landmarks=None, right_landmarks=None, uses_two_hands=False):
    row = np.full(127, -1.0, dtype=np.float32)
    row[0] = 1.0 if uses_two_hands else 0.0
    if left_landmarks is not None:
        for i, lm in enumerate(left_landmarks):
            row[1 + i * 3 : 1 + i * 3 + 3] = [lm.x, lm.y, lm.z]
    if right_landmarks is not None:
        for i, lm in enumerate(right_landmarks):
            row[64 + i * 3 : 64 + i * 3 + 3] = [lm.x, lm.y, lm.z]
    return row_127_to_168(row, mirror_x=False).reshape(1, -1)


def build_live_feature_candidates(hand_landmarks, handedness_labels):
    candidates = []
    if not hand_landmarks:
        return candidates

    if len(hand_landmarks) == 1:
        # Single-hand signs always occupy the left_hand slot (right_hand = -1)
        candidates.append({
            "name": "single_hand",
            "features": _pack_127(
                left_landmarks=hand_landmarks[0],
                right_landmarks=None,
                uses_two_hands=False,
            ),
        })
    else:
        # Always order two hands strictly left-to-right by wrist X (immune to flipped webcam labels)
        h1, h2 = hand_landmarks[0], hand_landmarks[1]
        if h1[0].x <= h2[0].x:
            left_h, right_h = h1, h2
        else:
            left_h, right_h = h2, h1

        candidates.append({
            "name": "two_hands_lr",
            "features": _pack_127(
                left_landmarks=left_h,
                right_landmarks=right_h,
                uses_two_hands=True,
            ),
        })

    return candidates