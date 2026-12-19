import sys
import cv2
import numpy as np
import pandas as pd

CONNS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),(17,0)
]

df = pd.read_csv("data/isl_landmarks.csv")
df["target"] = df["target"].astype(int)

letter = sys.argv[1].upper() if len(sys.argv) > 1 else "F"
sample_idx = 0

def render_skeleton(target_letter, idx):
    tid = ord(target_letter) - ord("A")
    subset = df[df["target"] == tid]
    img = np.zeros((560, 560, 3), dtype=np.uint8)
    if subset.empty:
        cv2.putText(img, f"No rows for {target_letter}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return img

    row = subset.iloc[idx % len(subset)]
    for slot, color in [("left_hand", (255, 200, 0)), ("right_hand", (0, 220, 255))]:
        if row[f"{slot}_x_0"] == -1:
            continue
        pts = [(int(row[f"{slot}_x_{i}"] * 560), int(row[f"{slot}_y_{i}"] * 560)) for i in range(21)]
        for a, b in CONNS:
            cv2.line(img, pts[a], pts[b], color, 2)
        for i, p in enumerate(pts):
            if i == 4:
                cv2.circle(img, p, 6, (0, 0, 255), -1)      # Red = Thumb tip
            elif i == 8:
                cv2.circle(img, p, 6, (0, 255, 0), -1)      # Green = Index tip
            elif i == 12:
                cv2.circle(img, p, 6, (255, 0, 255), -1)    # Magenta = Middle tip
            else:
                cv2.circle(img, p, 3, color, -1)

    hands = "2 Hands" if row["uses_two_hands"] > 0.5 else "1 Hand"
    cv2.putText(img, f"CSV LETTER: {target_letter} ({hands}) | Sample {(idx % len(subset)) + 1}/{len(subset)}",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(img, "Tips: Red=Thumb  Green=Index  Magenta=Middle",
                (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
    cv2.putText(img, "Press [A-Z] Change Letter | [SPACE] Next Sample | [ESC] Quit",
                (12, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)
    return img

while True:
    cv2.imshow("SignBridge CSV Skeleton Viewer", render_skeleton(letter, sample_idx))
    key = cv2.waitKey(0) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord(" "):
        sample_idx += 1
    elif ord("a") <= key <= ord("z"):
        letter = chr(key).upper()
        sample_idx = 0
    elif ord("A") <= key <= ord("Z"):
        letter = chr(key)
        sample_idx = 0

cv2.destroyAllWindows()