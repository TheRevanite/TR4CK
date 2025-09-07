from detector.yolo_detector import YOLODetector
from tracker.tracker import Tracker
from utils.drawing import draw_tracks
import cv2

frame_num = 0
video_path = 'assets/traffic.mp4'
cap = cv2.VideoCapture(video_path)

detector = YOLODetector()
tracker = Tracker()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    detections = detector.detect(frame)
    tracks = tracker.update(frame, detections, frame_num)
    frame_num += 1

    output_frame = draw_tracks(frame, tracks)
    cv2.imshow("TR4CK", output_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()