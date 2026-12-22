import numpy as np

ANGLE_TRIPLETS = [
    (1, 2, 3), (2, 3, 4),       # Thumb
    (5, 6, 7), (6, 7, 8),       # Index
    (9, 10, 11), (10, 11, 12),  # Middle
    (13, 14, 15), (14, 15, 16), # Ring
    (17, 18, 19), (18, 19, 20), # Pinky
]

DISTANCE_PAIRS = [
    (4, 8),   # Thumb tip - Index tip (C vs O vs A)
    (4, 12),  # Thumb tip - Middle tip
    (4, 16),  # Thumb tip - Ring tip
    (4, 20),  # Thumb tip - Pinky tip
    (8, 12),  # Index tip - Middle tip (U vs V)
    (8, 5),   # Index tip - Index MCP
]

INTER_HAND_PAIRS = [
    (4, 4),   # Left thumb tip - Right thumb tip (A, B)
    (8, 8),   # Left index tip - Right index tip (D, P, Q, X, T)
    (8, 4),   # Left index tip - Right thumb tip
    (4, 8),   # Left thumb tip - Right index tip
    (8, 0),   # Left index tip - Right wrist
    (0, 8),   # Left wrist - Right index tip
]


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)) / np.pi)


def _single_hand_features(pts, present):
    if not present:
        return np.full(79, -1.0, dtype=np.float32), 0.0

    wrist = pts[0]
    scale = float(np.linalg.norm(pts[9] - wrist))
    if scale < 1e-6:
        scale = 1.0

    norm_pts = (pts - wrist) / scale
    angles = np.array([_angle(pts[a], pts[b], pts[c]) for a, b, c in ANGLE_TRIPLETS], dtype=np.float32)
    dists = np.array([float(np.linalg.norm(pts[i] - pts[j])) / scale for i, j in DISTANCE_PAIRS], dtype=np.float32)
    return np.concatenate([norm_pts.flatten(), angles, dists]).astype(np.float32), scale


def row_127_to_168(row_127, mirror_x=False):
    arr = np.asarray(row_127, dtype=np.float32)
    two_hands = 1.0 if arr[0] > 0.5 else 0.0
    left_pts = arr[1:64].reshape(21, 3).copy()
    right_pts = arr[64:127].reshape(21, 3).copy()

    left_present = not np.allclose(left_pts, -1.0)
    right_present = not np.allclose(right_pts, -1.0)

    if mirror_x:
        if left_present:
            left_pts[:, 0] = 1.0 - left_pts[:, 0]
        if right_present:
            right_pts[:, 0] = 1.0 - right_pts[:, 0]
        if left_present and right_present:
            left_pts, right_pts = right_pts, left_pts

    left_vec, l_scale = _single_hand_features(left_pts, left_present)
    right_vec, r_scale = _single_hand_features(right_pts, right_present)

    if left_present and right_present:
        avg_scale = max((l_scale + r_scale) * 0.5, 1e-6)
        wrist_rel = (right_pts[0] - left_pts[0]) / avg_scale
        inter_dists = np.array(
            [float(np.linalg.norm(left_pts[i] - right_pts[j])) / avg_scale for i, j in INTER_HAND_PAIRS],
            dtype=np.float32,
        )
        inter_vec = np.concatenate([wrist_rel, inter_dists]).astype(np.float32)
    else:
        inter_vec = np.full(9, -1.0, dtype=np.float32)

    return np.concatenate([[two_hands], left_vec, right_vec, inter_vec]).astype(np.float32)


def transform_matrix_127_to_168(X_127, mirror_x=False):
    arr = np.asarray(X_127, dtype=np.float32)
    return np.vstack([row_127_to_168(r, mirror_x=mirror_x) for r in arr])