from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from ml.cnn_model import build_model

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "deepfake_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakePredictor:
    def __init__(self) -> None:
        self.model = build_model(arch="efficientnet_b0", num_classes=2, pretrained=False)
        self.model.to(DEVICE)
        self.model.eval()
        if MODEL_PATH.exists():
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
            self.model.load_state_dict(state_dict)
        self.softmax = nn.Softmax(dim=1)

    def predict_tensor(self, tensor: torch.Tensor) -> Tuple[str, float]:
        tensor = tensor.to(DEVICE)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = self.softmax(logits)
            confidence, pred_idx = torch.max(probs, dim=1)
        label = "DEEPFAKE" if pred_idx.item() == 1 else "REAL"
        return label, round(confidence.item() * 100, 2)


predictor = DeepfakePredictor()
