# import math


# # ============================================================
# # LANDMARK UTILITIES
# # ============================================================

# def distance(point1, point2):

#     return math.sqrt(

#         (point1.x - point2.x) ** 2
#         +
#         (point1.y - point2.y) ** 2
#         +
#         (point1.z - point2.z) ** 2
#     )


# # ============================================================
# # SIGN A COACH
# # ============================================================

# def coach_A(
#     hand_landmarks,
#     detected_sign
# ):

#     hand_count = len(
#         hand_landmarks
#     )


#     # --------------------------------------------------------
#     # STEP 1
#     # No hands
#     # --------------------------------------------------------

#     if hand_count == 0:

#         return (
#             "Place both hands clearly in front of the camera."
#         )


#     # --------------------------------------------------------
#     # STEP 2
#     # Only one hand
#     # --------------------------------------------------------

#     if hand_count == 1:

#         return (
#             "For A, bring your second hand into view."
#         )


#     # --------------------------------------------------------
#     # STEP 3
#     # Two hands detected
#     # --------------------------------------------------------

#     if hand_count >= 2:

#         hand1 = hand_landmarks[0]

#         hand2 = hand_landmarks[1]


#         # Landmark 4 = thumb tip

#         thumb1 = hand1[4]

#         thumb2 = hand2[4]


#         thumb_distance = distance(
#             thumb1,
#             thumb2
#         )


#         # ----------------------------------------------------
#         # Thumbs are far apart
#         # ----------------------------------------------------

#         if thumb_distance > 0.18:

#             return (
#                 "Good. Both hands are visible. "
#                 "Now move your thumbs closer together."
#             )


#         # ----------------------------------------------------
#         # Thumbs are approaching
#         # ----------------------------------------------------

#         elif thumb_distance > 0.08:

#             return (
#                 "Almost there. Bring your thumbs a little closer."
#             )


#         # ----------------------------------------------------
#         # Thumbs are close
#         # ----------------------------------------------------

#         else:

#             if detected_sign == "A":

#                 return (
#                     "Excellent! Your hand position matches A."
#                 )

#             return (
#                 "Your thumbs are connected. "
#                 "Now adjust the rest of your fingers."
#             )


# # ============================================================
# # GENERAL AI COACH
# # ============================================================

# def generate_feedback(

#     selected_sign,

#     detected_sign,

#     hand_landmarks
# ):


#     # ========================================================
#     # SIGN-SPECIFIC COACHING
#     # ========================================================

#     if selected_sign == "A":

#         return coach_A(

#             hand_landmarks,

#             detected_sign
#         )


#     # ========================================================
#     # GENERAL FALLBACK
#     # ========================================================

#     if not hand_landmarks:

#         return (
#             f"Show your hands clearly to begin practicing {selected_sign}."
#         )


#     if detected_sign is None:

#         return (
#             f"Hold your hand position steady while practicing {selected_sign}."
#         )


#     if detected_sign == selected_sign:

#         return (
#             f"Correct! You are signing {selected_sign}."
#         )


#     return (
#         f"You're currently closer to {detected_sign}. "
#         f"Adjust your hand shape toward {selected_sign}."
#     )
import math
from core.isl_retriever import retrieve_sign_information
from core.hand_features import get_hand_features


def distance(point1, point2):
    return math.sqrt(
        (point1.x - point2.x) ** 2
        + (point1.y - point2.y) ** 2
        + (point1.z - point2.z) ** 2
    )


def _live_finger_state(mcp, pip):
    avg = (mcp + pip) / 2.0
    if avg >= 150.0:
        return "extended (straight)"
    elif avg >= 105.0:
        return "slightly curved / half-bent"
    return "curled (folded into palm)"


def coach_A(hand_landmarks, detected_sign):
    hand_count = len(hand_landmarks) if hand_landmarks else 0
    if hand_count == 0:
        return "Place both hands clearly in front of the camera."
    if hand_count == 1:
        return "For A, bring your second hand into view."

    thumb1 = hand_landmarks[0][4]
    thumb2 = hand_landmarks[1][4]
    thumb_distance = distance(thumb1, thumb2)

    if thumb_distance > 0.18:
        return "Good. Both hands are visible. Now move your thumbs closer together."
    elif thumb_distance > 0.08:
        return "Almost there. Bring your thumbs a little closer."
    else:
        if detected_sign == "A":
            return "Excellent! Your hand position matches A."
        return "Your thumbs are connected. Now fold your other fingers into your palms."


def generate_feedback(selected_sign, detected_sign, hand_landmarks):
    """
    Real-time 30 FPS Biomechanical & Rule-Based Coach for all 26 letters (A-Z).
    """
    selected_sign = selected_sign.upper()

    # Preserve dedicated coach_A logic
    if selected_sign == "A":
        return coach_A(hand_landmarks, detected_sign)

    hand_count = len(hand_landmarks) if hand_landmarks else 0
    info = retrieve_sign_information(selected_sign)

    # 1. No hands visible
    if hand_count == 0:
        if info and info.get("uses_two_hands"):
            return f"Place both hands clearly in front of the camera for {selected_sign}."
        return f"Place one hand clearly in front of the camera for {selected_sign}."

    # 2. Check 1-hand vs 2-hand requirement from isl_alphabet.json
    if info and info.get("status") == "verified":
        uses_two = info.get("uses_two_hands", True)
        if uses_two and hand_count == 1:
            return f"For {selected_sign}, bring your second hand into view."
        if not uses_two and hand_count >= 2:
            return f"For {selected_sign}, use only one hand (lower your second hand)."

        # 3. If already recognized as the target sign!
        if detected_sign == selected_sign:
            return f"Excellent! Your hand position matches {selected_sign}. Hold steady!"

        # 4. Check live finger states on the primary hand
        live_feats = get_hand_features(hand_landmarks[0])
        live_angles = live_feats["angles"]
        live_dists = live_feats["distances"]

        live_states = {
            "thumb": "extended" if live_angles["thumb_ip"] >= 145.0 else "bent/tucked",
            "index": _live_finger_state(live_angles["index_mcp"], live_angles["index_pip"]),
            "middle": _live_finger_state(live_angles["middle_mcp"], live_angles["middle_pip"]),
            "ring": _live_finger_state(live_angles["ring_mcp"], live_angles["ring_pip"]),
            "pinky": _live_finger_state(live_angles["pinky_mcp"], live_angles["pinky_pip"]),
        }

        target_primary = info.get("primary_hand", {})
        target_states = target_primary.get("finger_states", {})
        target_angles = target_primary.get("angles", {})

        for finger in ["index", "middle", "ring", "pinky", "thumb"]:
            t_state = target_states.get(finger)
            l_state = live_states.get(finger)
            if t_state and l_state != t_state:
                joint_key = "thumb_ip" if finger == "thumb" else f"{finger}_pip"
                if abs(live_angles.get(joint_key, 0) - target_angles.get(joint_key, 0)) > 28.0:
                    action = (
                        f"straighten your {finger} finger"
                        if "extended" in t_state
                        else f"curl your {finger} finger"
                        if "curled" in t_state
                        else f"slightly curve your {finger} finger"
                    )
                    return f"For {selected_sign}, {action}."

        # 5. Check thumb-index pinch for letters like B, O, S
        target_ti = target_primary.get("distances", {}).get("thumb_index", 0.15)
        if target_ti < 0.08 and live_dists.get("thumb_index", 0.15) > 0.12:
            return f"For {selected_sign}, pinch your thumb tip and index fingertip closer together."

        # 6. Check inter-hand distance for 2-handed signs (e.g., B, D, P, Q, T, X, Z)
        if uses_two and hand_count >= 2 and info.get("inter_hand"):
            inter = info["inter_hand"]
            live_idx_dist = distance(hand_landmarks[0][8], hand_landmarks[1][8])
            target_idx_dist = inter.get("index_to_index_dist", 0.2)
            if target_idx_dist < 0.10 and live_idx_dist > 0.18:
                return f"Almost there! Bring the index fingers of both hands closer together for {selected_sign}."

    # Fallback if fingers are close
    if detected_sign == selected_sign:
        return f"Correct! You are signing {selected_sign}."
    if detected_sign is None:
        return f"Hold your hand position steady while practicing {selected_sign}."

    return f"Currently closer to {detected_sign}. Adjust your hand angle slightly toward {selected_sign}."