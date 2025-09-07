import torch
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_name='yolov8n.pt'):
        self.model = YOLO(model_name)

    def detect(self, frame):
        results = self.model(frame)[0]  # Single image batch
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf.item()
            cls = int(box.cls.item())
            detections.append(((x1, y1, x2, y2), conf, cls))
        return detections
