import numpy as np


def extract_features(hand_landmarks):

    points = np.array([
        [landmark.x, landmark.y, landmark.z]
        for landmark in hand_landmarks
    ], dtype=np.float32)

    # Position normalization
    wrist = points[0].copy()
    points = points - wrist

    # Scale normalization
    scale = np.max(np.abs(points))

    if scale > 0:
        points = points / scale

    # Convert into 63 features
    return points.flatten()