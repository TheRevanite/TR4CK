import cv2

def draw_tracks(frame, tracks):
    for track_id, bbox, conf, cls in tracks:
        x1, y1, x2, y2 = map(int, bbox)
        label = f"Object #{track_id}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    return frame
