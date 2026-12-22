import os
import time
from dotenv import load_dotenv
from google import genai

from core.isl_retriever import retrieve_sign_information
from core.hand_features import get_hand_features

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_CLIENT = genai.Client(api_key=API_KEY) if API_KEY else None


def _clean_for_opencv(text):
    return " ".join(text.replace("\n", " ").replace("\r", " ").split())


def _describe_live_finger_state(mcp, pip):
    avg = (mcp + pip) / 2.0
    if avg >= 150.0:
        return "extended (straight)"
    elif avg >= 105.0:
        return "slightly curved / half-bent"
    return "curled (folded into palm)"


def build_biomechanical_comparison(hand_landmarks, retrieved_info):
    """
    Uses core/hand_features.py to compare the user's live joint angles
    against the target letter's verified biomechanical profile.
    """
    if not retrieved_info or retrieved_info.get("status") != "verified":
        return "No verified biomechanical profile available."

    if not hand_landmarks:
        return "User currently has NO hands visible in front of the camera."

    live_hand_count = len(hand_landmarks)
    expected_two_hands = retrieved_info.get("uses_two_hands", False)
    expected_count = 2 if expected_two_hands else 1

    mismatches = []
    if live_hand_count != expected_count:
        mismatches.append(
            f"HAND COUNT MISMATCH: Sign requires {expected_count} hand(s), "
            f"but user is showing {live_hand_count} hand(s)."
        )

    # Extract live angles & distances using core/hand_features.py
    live_primary = get_hand_features(hand_landmarks[0])
    live_angles = live_primary["angles"]
    live_dists = live_primary["distances"]

    live_states = {
        "thumb": "extended" if live_angles["thumb_ip"] >= 145.0 else "bent/tucked",
        "index": _describe_live_finger_state(live_angles["index_mcp"], live_angles["index_pip"]),
        "middle": _describe_live_finger_state(live_angles["middle_mcp"], live_angles["middle_pip"]),
        "ring": _describe_live_finger_state(live_angles["ring_mcp"], live_angles["ring_pip"]),
        "pinky": _describe_live_finger_state(live_angles["pinky_mcp"], live_angles["pinky_pip"]),
    }

    target_primary = retrieved_info.get("primary_hand", {})
    target_states = target_primary.get("finger_states", {})
    target_angles = target_primary.get("angles", {})

    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        t_state = target_states.get(finger)
        l_state = live_states.get(finger)
        if t_state and l_state != t_state:
            # Check if angle difference is significant (> 25 degrees)
            joint_key = "thumb_ip" if finger == "thumb" else f"{finger}_pip"
            angle_diff = abs(live_angles.get(joint_key, 0) - target_angles.get(joint_key, 0))
            if angle_diff > 25.0:
                mismatches.append(
                    f"{finger.upper()} FINGER: currently {l_state}, but should be {t_state}."
                )

    # Check thumb-to-index pinch distance
    target_ti_dist = target_primary.get("distances", {}).get("thumb_index", 0.15)
    live_ti_dist = live_dists.get("thumb_index", 0.15)
    if abs(live_ti_dist - target_ti_dist) > 0.07:
        if live_ti_dist > target_ti_dist:
            mismatches.append("THUMB-INDEX SPACING: Bring your thumb tip and index finger closer together.")
        else:
            mismatches.append("THUMB-INDEX SPACING: Separate your thumb and index finger slightly.")

    if not mismatches:
        return "User's finger extension states closely match the target profile; minor wrist/hand angle adjustment needed."

    return " | ".join(mismatches)


def generate_ai_feedback(
    selected_sign,
    detected_sign,
    confidence,
    rule_based_feedback,
    hand_landmarks=None
):
    if not _CLIENT:
        return rule_based_feedback

    if detected_sign is None:
        detected_sign = "No stable sign detected"

    retrieved_info = retrieve_sign_information(selected_sign)

    if retrieved_info is None or retrieved_info.get("status") != "verified":
        retrieved_context = "Verified ISL guidance is not available for this letter."
        biomechanical_diff = "Unavailable."
    else:
        retrieved_context = retrieved_info.get("description", "")
        biomechanical_diff = build_biomechanical_comparison(hand_landmarks, retrieved_info)

    prompt = f"""
You are the AI practice coach for SignBridge, an Indian Sign Language alphabet learning app.

TARGET LETTER: {selected_sign}
DETECTED LETTER: {detected_sign} (Confidence: {confidence:.2f})
LIVE COACH STATUS: {rule_based_feedback}
TARGET SIGN ANATOMY: {retrieved_context}
LIVE FINGER BIOMECHANICAL COMPARISON: {biomechanical_diff}

INSTRUCTIONS:
1. If DETECTED LETTER matches TARGET LETTER, congratulate the learner and give one tip to keep the pose steady.
2. Otherwise, translate the LIVE FINGER BIOMECHANICAL COMPARISON into 1 or 2 clear, plain-English physical instructions (tell them exactly which fingers to straighten, curl, or bring closer).
3. NEVER mention raw degree numbers, coordinates, or technical variable names.
4. Keep your entire response under 220 characters (maximum 2 short sentences) so it fits cleanly on the HUD.
"""

    for attempt in range(3):
        try:
            response = _CLIENT.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if response.text:
                return _clean_for_opencv(response.text.strip())

            return rule_based_feedback

        except Exception as error:
            error_message = str(error)
            print(f"Gemini attempt {attempt + 1}/3 failed: {error_message}")
            if "503" in error_message or "429" in error_message:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
            break

    return rule_based_feedback