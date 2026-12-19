import numpy as np


def calculate_angle(a, b, c):
    """
    Calculates the angle ABC in degrees.
    """

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    )

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))

    return round(float(angle), 2)


def landmark_to_point(landmark):
    return [landmark.x, landmark.y, landmark.z]


def extract_finger_angles(landmarks):

    lm = [landmark_to_point(point) for point in landmarks]

    angles = {}

    # Thumb
    angles["thumb_mcp"] = calculate_angle(lm[1], lm[2], lm[3])
    angles["thumb_ip"] = calculate_angle(lm[2], lm[3], lm[4])

    # Index finger
    angles["index_mcp"] = calculate_angle(lm[5], lm[6], lm[7])
    angles["index_pip"] = calculate_angle(lm[6], lm[7], lm[8])

    # Middle finger
    angles["middle_mcp"] = calculate_angle(lm[9], lm[10], lm[11])
    angles["middle_pip"] = calculate_angle(lm[10], lm[11], lm[12])

    # Ring finger
    angles["ring_mcp"] = calculate_angle(lm[13], lm[14], lm[15])
    angles["ring_pip"] = calculate_angle(lm[14], lm[15], lm[16])

    # Pinky
    angles["pinky_mcp"] = calculate_angle(lm[17], lm[18], lm[19])
    angles["pinky_pip"] = calculate_angle(lm[18], lm[19], lm[20])

    return angles


def distance_between_points(a, b):

    a = np.array(a)
    b = np.array(b)

    return float(np.linalg.norm(a - b))


def extract_finger_distances(landmarks):

    lm = [landmark_to_point(point) for point in landmarks]

    distances = {

        "thumb_index": distance_between_points(lm[4], lm[8]),

        "thumb_middle": distance_between_points(lm[4], lm[12]),

        "index_middle": distance_between_points(lm[8], lm[12]),

        "middle_ring": distance_between_points(lm[12], lm[16]),

        "ring_pinky": distance_between_points(lm[16], lm[20]),
    }

    return distances


def get_hand_features(landmarks):

    return {
        "angles": extract_finger_angles(landmarks),
        "distances": extract_finger_distances(landmarks)
    }