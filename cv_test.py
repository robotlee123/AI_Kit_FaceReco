import cv2

# Open the default camera
cam = "/dev/media0"
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
while True:
    ret, frame = cap.read()
    # cv2.imshow('Camera', frame)
    if ret:
        cv2.imshow("Original_Video", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()