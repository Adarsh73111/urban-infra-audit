import cv2
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SeverityScorer:
    """
    Scores damage severity 1-5 based on:
    - Affected area percentage
    - Edge density (crack length proxy)
    - Contrast (damage visibility)
    """
    SEVERITY_LABELS = {
        1: "Minor",
        2: "Moderate", 
        3: "Significant",
        4: "Severe",
        5: "Critical"
    }

    def __init__(self):
        self.weights = {
            "area": 0.4,
            "edge_density": 0.4,
            "contrast": 0.2
        }

    def compute_affected_area(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        affected_ratio = np.sum(binary > 0) / binary.size
        return min(affected_ratio * 5, 1.0)

    def compute_edge_density(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        return min(edge_density * 10, 1.0)

    def compute_contrast(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        contrast = gray.std() / 128.0
        return min(contrast, 1.0)

    def score(self, image_path, damage_class="crack"):
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")

        if damage_class == "no_damage":
            return {
                "severity_score": 1,
                "severity_label": "Minor",
                "affected_area_pct": 0.0,
                "edge_density": 0.0,
                "contrast_score": 0.0,
                "composite_score": 0.0
            }

        area_score = self.compute_affected_area(img)
        edge_score = self.compute_edge_density(img)
        contrast_score = self.compute_contrast(img)

        composite = (
            area_score * self.weights["area"] +
            edge_score * self.weights["edge_density"] +
            contrast_score * self.weights["contrast"]
        )

        severity = max(1, min(5, int(composite * 5) + 1))

        return {
            "severity_score": severity,
            "severity_label": self.SEVERITY_LABELS[severity],
            "affected_area_pct": round(area_score * 100, 2),
            "edge_density": round(edge_score, 4),
            "contrast_score": round(contrast_score, 4),
            "composite_score": round(composite, 4)
        }

    def score_batch(self, image_paths, damage_class="crack"):
        results = []
        for path in image_paths:
            try:
                result = self.score(path, damage_class)
                result["image_path"] = str(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to score {path}: {e}")
        return results

if __name__ == "__main__":
    scorer = SeverityScorer()
    test_images = list(Path("data/annotations/train/crack").glob("*.jpg"))[:5]
    if test_images:
        print("Testing severity scorer on crack images:")
        results = scorer.score_batch(test_images, damage_class="crack")
        for r in results:
            print(f"  {Path(r['image_path']).name}:")
            print(f"    Severity: {r['severity_score']}/5 ({r['severity_label']})")
            print(f"    Affected area: {r['affected_area_pct']}%")
            print(f"    Edge density: {r['edge_density']}")
            print(f"    Composite: {r['composite_score']}")
    print("\nSeverity scorer ready")
