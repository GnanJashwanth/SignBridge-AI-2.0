import cv2
import time
import csv
import mediapipe as mp

from pathlib import Path
from datetime import datetime
from feature_extraction import extract_features
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Dataset configuration
CLASSES = "ABCDEFGHIK"
SAMPLES_PER_SESSION = 100

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "asl_landmarks.csv"
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"

DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)


# Select the letter
label = input("Enter ASL letter (A-I or K): ").strip().upper()

if label not in list(CLASSES):
    print("Invalid letter!")
    raise SystemExit


# Create unique recording session
session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")


# Load MediaPipe model
base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


# Open webcam
camera = cv2.VideoCapture(0)

count = 0
recording = False

start_time = time.monotonic()
last_timestamp = -1
last_capture = 0


# Create CSV file
write_header = (
    not DATASET_PATH.exists()
    or DATASET_PATH.stat().st_size == 0
)

try:
    with open(DATASET_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if write_header:
            writer.writerow(
                ["label", "session_id"]
                + [f"feature_{i}" for i in range(63)]
            )

        while count < SAMPLES_PER_SESSION:

            success, frame = camera.read()

            if not success:
                print("Camera unavailable!")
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

            # Accept exactly one detected hand
            if len(result.hand_landmarks) == 1:

                hand = result.hand_landmarks[0]
                features = extract_features(hand)

                height, width, _ = frame.shape

                for landmark in hand:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame, (x, y), 5,
                        (0, 255, 0), -1
                    )

                # Save one sample every 0.2 seconds
                now = time.monotonic()

                if recording and now - last_capture >= 0.2:

                    writer.writerow(
                        [label, session_id] + features.tolist()
                    )

                    count += 1
                    last_capture = now

            # Display selected letter
            cv2.putText(
                frame, f"Letter: {label}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            # Display sample count
            cv2.putText(
                frame,
                f"Samples: {count}/{SAMPLES_PER_SESSION}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            status = "RECORDING" if recording else "PAUSED"

            cv2.putText(
                frame, status,
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            cv2.putText(
                frame, "S: Start/Pause | Q: Quit",
                (10, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.imshow("SignBridge Dataset Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                recording = not recording

            elif key == ord("q"):
                break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()


print(f"Collected {count} samples for letter {label}")
print(f"Dataset saved to: {DATASET_PATH}")