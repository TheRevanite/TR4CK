import torch
import torchvision.transforms as T
from torchvision.models import resnet50
import torch.nn.functional as F

class AppearanceModel:
    def __init__(self):
        self.model = resnet50(pretrained=True)
        self.model.fc = torch.nn.Identity()
        self.model.eval()

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((128, 64)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def extract(self, frame, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        cropped = frame[y1:y2, x1:x2]
        img = self.transform(cropped).unsqueeze(0)
        with torch.no_grad():
            features = self.model(img)
        return F.normalize(features, dim=1).squeeze(0)