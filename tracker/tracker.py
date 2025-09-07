import os
import json
from utils.helpers import iou

class Tracker:
    def __init__(self, memory_dir="memory"):
        self.memory_dir = memory_dir
        os.makedirs(self.memory_dir, exist_ok=True)
        self.next_id = self.get_next_available_id()

    def get_next_available_id(self):
        files = [f for f in os.listdir(self.memory_dir) if f.endswith(".json")]
        if not files:
            return 1
        return max([int(f.split('.')[0]) for f in files]) + 1

    def load_all_memory(self):
        memory = []
        for fname in os.listdir(self.memory_dir):
            if fname.endswith(".json"):
                with open(os.path.join(self.memory_dir, fname), 'r') as f:
                    memory.append(json.load(f))
        return memory

    def save_memory_object(self, obj_data):
        fname = os.path.join(self.memory_dir, f"{obj_data['id']}.json")
        with open(fname, 'w') as f:
            json.dump(obj_data, f, indent=2)

    def update(self, frame, detections, frame_num):
        memory = self.load_all_memory()
        results = []

        for bbox, conf, cls in detections:
            x1, y1, x2, y2 = map(int, bbox)
            matched_id = None
            best_iou = 0

            for obj in memory:
                if obj["cls"] != cls:
                    continue
                score = iou(obj["bbox"], (x1, y1, x2, y2))
                if score > 0.5 and score > best_iou:
                    matched_id = obj["id"]
                    best_iou = score

            if matched_id is not None:
                # Update existing object
                obj_path = os.path.join(self.memory_dir, f"{matched_id}.json")
                with open(obj_path, 'r') as f:
                    obj_data = json.load(f)
                obj_data["bbox"] = [x1, y1, x2, y2]
                obj_data["last_seen_frame"] = frame_num
                self.save_memory_object(obj_data)
            else:
                # New object, assign ID and create JSON
                matched_id = str(self.next_id)
                self.next_id += 1
                new_obj = {
                    "id": matched_id,
                    "cls": cls,
                    "bbox": [x1, y1, x2, y2],
                    "last_seen_frame": frame_num
                }
                self.save_memory_object(new_obj)

            results.append((matched_id, (x1, y1, x2, y2), conf, cls))

        # 🧹 DELETE OLD OBJECTS
        EXPIRY_FRAMES = 5  # frames of inactivity before deleting
        for fname in os.listdir(self.memory_dir):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(self.memory_dir, fname)
            with open(path, 'r') as f:
                obj = json.load(f)
            last_seen = obj.get("last_seen_frame", -1)
            if frame_num - last_seen > EXPIRY_FRAMES:
                os.remove(path)
                print(f"🗑️ Deleted object {obj['id']} (inactive for {frame_num - last_seen} frames)")

        return results


