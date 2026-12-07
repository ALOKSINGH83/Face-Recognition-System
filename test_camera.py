
import cv2

# Open the default laptop webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    print("Close other camera apps and check Windows camera permissions.")
    raise SystemExit(1)

print("Webcam connected!")
print("Press Q to close the camera window.")

while True:
    success, frame = camera.read()

    if not success:
        print("Error: Could not read a webcam frame.")
        break

    cv2.imshow("Webcam Test", frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

