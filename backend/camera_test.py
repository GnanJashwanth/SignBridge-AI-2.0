import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Unable to open Camera")
    exit()

while True:
    success, frame = camera.read()

    if not success:
        break
    cv2.imshow("SignBridge AI 2.0", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()