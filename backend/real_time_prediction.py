import cv2
import time
import joblib
import mediapipe as mp

from pathlib import Path
from feature_extraction import extract_features
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Project paths
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "asl_model.pkl"
HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"


# Load trained AI model
model = joblib.load(MODEL_PATH)

print("ASL recognition model loaded successfully!")


# Hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# Load MediaPipe
base_options = python.BaseOptions(
    model_asset_path=str(HAND_MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


# Open webcam
camera = cv2.VideoCapture(0)

start_time = time.monotonic()
last_timestamp = -1

CONFIDENCE_THRESHOLD = 0.70


try:

    while True:

        success, frame = camera.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = detector.detect_for_video(
            mp_image, timestamp
        )

        prediction = "No hand detected"
        confidence = 0.0

        if len(result.hand_landmarks) == 1:

            hand = result.hand_landmarks[0]

            # Extract 63 normalized features
            features = extract_features(hand)

            features = features.reshape(1, -1)

            # Predict probabilities
            probabilities = model.predict_proba(features)[0]

            best_index = probabilities.argmax()

            confidence = float(probabilities[best_index])

            if confidence >= CONFIDENCE_THRESHOLD:

                prediction = str(
                    model.classes_[best_index]
                )

            else:
                prediction = "Uncertain"

            # Draw hand skeleton
            height, width, _ = frame.shape

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            for start, end in HAND_CONNECTIONS:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

            for point in points:

                cv2.circle(
                    frame, point, 5,
                    (0, 255, 0), -1
                )

        elif len(result.hand_landmarks) > 1:

            prediction = "Show one hand only"

        # Display prediction panel
        cv2.rectangle(
            frame, (0, 0),
            (frame.shape[1], 115),
            (20, 20, 20), -1
        )

        cv2.putText(
            frame,
            "SignBridge AI 2.0",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"Prediction: {prediction}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        cv2.imshow(
            "SignBridge AI - Live Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()