import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "isl_landmarks.csv"
KB_PATH = PROJECT_ROOT / "knowledge_base" / "isl_alphabet.json"

KB_PATH.parent.mkdir(parents=True, exist_ok=True)


def calc_angle_vec(a, b, c):
    ba = a - b
    bc = c - b
    cos_a = np.sum(ba * bc, axis=1) / (
        np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-8
    )
    cos_a = np.clip(cos_a, -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


def classify_finger_state(mcp_deg, pip_deg):
    avg = (mcp_deg + pip_deg) / 2.0
    if avg >= 150.0:
        return "extended (straight)"
    elif avg >= 105.0:
        return "slightly curved / half-bent"
    return "curled (folded into palm)"


def analyze_hand_block(df_sub, prefix):
    pts = {}
    for i in range(21):
        pts[i] = df_sub[[f"{prefix}_x_{i}", f"{prefix}_y_{i}", f"{prefix}_z_{i}"]].to_numpy(dtype=np.float32)

    angles = {
        "thumb_mcp": float(np.median(calc_angle_vec(pts[1], pts[2], pts[3]))),
        "thumb_ip": float(np.median(calc_angle_vec(pts[2], pts[3], pts[4]))),
        "index_mcp": float(np.median(calc_angle_vec(pts[5], pts[6], pts[7]))),
        "index_pip": float(np.median(calc_angle_vec(pts[6], pts[7], pts[8]))),
        "middle_mcp": float(np.median(calc_angle_vec(pts[9], pts[10], pts[11]))),
        "middle_pip": float(np.median(calc_angle_vec(pts[10], pts[11], pts[12]))),
        "ring_mcp": float(np.median(calc_angle_vec(pts[13], pts[14], pts[15]))),
        "ring_pip": float(np.median(calc_angle_vec(pts[14], pts[15], pts[16]))),
        "pinky_mcp": float(np.median(calc_angle_vec(pts[17], pts[18], pts[19]))),
        "pinky_pip": float(np.median(calc_angle_vec(pts[18], pts[19], pts[20]))),
    }

    distances = {
        "thumb_index": float(np.median(np.linalg.norm(pts[4] - pts[8], axis=1))),
        "thumb_middle": float(np.median(np.linalg.norm(pts[4] - pts[12], axis=1))),
        "index_middle": float(np.median(np.linalg.norm(pts[8] - pts[12], axis=1))),
        "middle_ring": float(np.median(np.linalg.norm(pts[12] - pts[16], axis=1))),
        "ring_pinky": float(np.median(np.linalg.norm(pts[16] - pts[20], axis=1))),
    }

    finger_states = {
        "thumb": "extended" if angles["thumb_ip"] >= 145.0 else "bent/tucked",
        "index": classify_finger_state(angles["index_mcp"], angles["index_pip"]),
        "middle": classify_finger_state(angles["middle_mcp"], angles["middle_pip"]),
        "ring": classify_finger_state(angles["ring_mcp"], angles["ring_pip"]),
        "pinky": classify_finger_state(angles["pinky_mcp"], angles["pinky_pip"]),
    }

    return {
        "angles": {k: round(v, 1) for k, v in angles.items()},
        "distances": {k: round(v, 3) for k, v in distances.items()},
        "finger_states": finger_states,
    }


print("Loading dataset to compute verified A-Z biomechanical profiles...")
df = pd.read_csv(DATA_PATH)
kb = {}

for target_idx in range(26):
    letter = chr(ord("A") + target_idx)
    sub = df[df["target"] == target_idx]
    uses_two_hands = int(sub["uses_two_hands"].mode().iloc[0]) == 1

    left_profile = analyze_hand_block(sub, "left_hand")
    fs = left_profile["finger_states"]

    desc_parts = [
        f"Uses {'both hands' if uses_two_hands else 'one hand'}.",
        f"Primary hand fingers: thumb is {fs['thumb']}, index is {fs['index']}, "
        f"middle is {fs['middle']}, ring is {fs['ring']}, and pinky is {fs['pinky']}."
    ]

    if left_profile["distances"]["thumb_index"] < 0.08:
        desc_parts.append("Thumb tip and index fingertip are pinched/touching closely.")

    right_profile = None
    inter_hand = None

    if uses_two_hands:
        sub_two = sub[sub["uses_two_hands"] == 1]
        right_profile = analyze_hand_block(sub_two, "right_hand")
        rfs = right_profile["finger_states"]
        desc_parts.append(
            f"Second hand fingers: thumb is {rfs['thumb']}, index is {rfs['index']}, "
            f"middle is {rfs['middle']}, ring is {rfs['ring']}, and pinky is {rfs['pinky']}."
        )

        l_thumb = sub_two[["left_hand_x_4", "left_hand_y_4", "left_hand_z_4"]].to_numpy()
        r_thumb = sub_two[["right_hand_x_4", "right_hand_y_4", "right_hand_z_4"]].to_numpy()
        l_index = sub_two[["left_hand_x_8", "left_hand_y_8", "left_hand_z_8"]].to_numpy()
        r_index = sub_two[["right_hand_x_8", "right_hand_y_8", "right_hand_z_8"]].to_numpy()

        inter_hand = {
            "thumb_to_thumb_dist": round(float(np.median(np.linalg.norm(l_thumb - r_thumb, axis=1))), 3),
            "index_to_index_dist": round(float(np.median(np.linalg.norm(l_index - r_index, axis=1))), 3),
        }

    kb[letter] = {
        "letter": letter,
        "status": "verified",
        "uses_two_hands": uses_two_hands,
        "description": " ".join(desc_parts),
        "primary_hand": left_profile,
        "secondary_hand": right_profile,
        "inter_hand": inter_hand,
        "practice_tip": (
            f"Ensure {'both hands are' if uses_two_hands else 'only one hand is'} clearly visible "
            f"and match the finger extension states with the reference image."
        ),
        "source": "SignBridge Verified Dataset Biomechanical Archetype"
    }

with open(KB_PATH, "w", encoding="utf-8") as f:
    json.dump(kb, f, indent=4)

print(f"Successfully generated verified A-Z profiles in: {KB_PATH}")