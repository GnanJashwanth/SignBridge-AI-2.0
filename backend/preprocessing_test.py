import cv2

camera = cv2.VideoCapture(0)

while True:
    success , frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (224, 224))

    cv2.imshow("ORiginal",frame)
    cv2.imshow("GrayScale",gray)
    cv2.imshow("Resized", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()


