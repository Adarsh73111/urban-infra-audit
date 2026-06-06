import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from pathlib import Path
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DAMAGE_CLASSES = ["crack","exposed_rebar","no_damage","pothole","spalling","waterlogging"]
NUM_CLASSES = len(DAMAGE_CLASSES)
DEFAULT_MODEL_PATH = "/home/ssm-user/urban-infra-audit/models/checkpoints/best_model_v2.pth"

class DamageClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super(DamageClassifier, self).__init__()
        self.model = models.efficientnet_b4(
            weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        )
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

class DamageInference:
    def __init__(self, model_path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        model_path = model_path or DEFAULT_MODEL_PATH
        self.model = models.efficientnet_b4(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, NUM_CLASSES)
        )

        if model_path and Path(model_path).exists():
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=True)
            )
            logger.info(f"Loaded trained model from {model_path}")
        else:
            logger.warning(f"No model found at {model_path} — using random weights")

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict_single(self, image_path, confidence_threshold=0.5):
        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
        confidence = confidence.item()
        class_idx = predicted.item()
        class_name = DAMAGE_CLASSES[class_idx]
        all_probs = {
            DAMAGE_CLASSES[i]: round(probs[0][i].item(), 4)
            for i in range(NUM_CLASSES)
        }
        return {
            "class": class_name,
            "confidence": round(confidence, 4),
            "all_probabilities": all_probs,
            "above_threshold": confidence >= confidence_threshold
        }

    def predict_batch(self, image_paths, confidence_threshold=0.5):
        results = []
        for path in image_paths:
            try:
                result = self.predict_single(path, confidence_threshold)
                result["image_path"] = str(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to predict {path}: {e}")
        return results

if __name__ == "__main__":
    inferencer = DamageInference()
    test_images = list(Path("data/annotations/test/crack").glob("*.jpg"))[:3]
    if test_images:
        results = inferencer.predict_batch(test_images)
        for r in results:
            print(f"{Path(r['image_path']).name}: {r['class']} ({r['confidence']:.2%})")
    print("Classifier ready")
