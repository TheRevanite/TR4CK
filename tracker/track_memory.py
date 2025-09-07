import time
import torch

class TrackMemory:
    def __init__(self):
        self.memory = []  # List of dicts: {id, feat, last_bbox, last_seen}

    def add(self, track):
        self.memory.append(track)

    def match(self, embedding, threshold=0.25):
        for track in self.memory:
            similarity = torch.nn.functional.cosine_similarity(track['feat'], embedding, dim=0).item()
            if similarity > threshold:
                return track['id']
        return None