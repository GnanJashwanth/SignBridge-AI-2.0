import cv2
import time
import mediapipe as mp


from mediapipe.tasks import python
from mediapipe.tasks.python import vision
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]
model_path = "models/hand_landmarker.task"
base_options = python.BaseOptions(
    model_asset_path=model_path
)


options = vision.HandLandmarkerOptions(
    base_options = base_options,
    running_mode  = vision.RunningMode.VIDEO,
    num_hands = 2
    
)

detector = vision.HandLandmarker.create_from_options(options)
print("Hand detection model loaded successfully!")
# detector.close()
camera = cv2.VideoCapture(0)

start_time = time.monotonic()
last_timestamp = -1

while True:
    success, frame = camera.read()

    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp = int((time.monotonic() - start_time) * 1000)
    timestamp = max(timestamp, last_timestamp + 1)
    last_timestamp = timestamp

    result = detector.detect_for_video(mp_image, timestamp)

    for hand in result.hand_landmarks:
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
            cv2.circle(frame, point, 5, (0, 255, 0), -1)

    cv2.imshow("SignBridge Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()