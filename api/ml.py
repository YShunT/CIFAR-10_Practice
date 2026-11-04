import io
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CLASS_NAMES, ROOT  
from data import EVAL_TRANSFORM 
from models import Net  

MODEL_PATH = ROOT / "outputs" / "CNN_final" / "model.pt"
IMAGE_SIZE = 32


class CIFAR10Classifier:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.device = torch.device("cpu")
        self.model = None

    def load(self):
        self.model = Net()
        state_dict = torch.load(self.model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

    def preprocess(self, image):
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        return EVAL_TRANSFORM(image)

    @torch.no_grad()
    def predict(self, images):
        x = torch.stack([self.preprocess(image) for image in images]).to(self.device)
        prob = torch.softmax(self.model(x), dim=1)
        score, index = prob.max(dim=1)
        return [
            (CLASS_NAMES[i], round(s, 4))
            for i, s in zip(index.tolist(), score.tolist())
        ]


def open_image(content):
    image = Image.open(io.BytesIO(content))
    image.load()
    return image
