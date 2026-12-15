import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print(" Webcam could not be opened")
    exit()

print(" Webcam opened successfully!")
print("Press Q to close the webcam.")

while True:
    success, frame = camera.read()

    if not success:
        print(" Could not read webcam frame")
        break

    cv2.imshow("Webcam Test", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()