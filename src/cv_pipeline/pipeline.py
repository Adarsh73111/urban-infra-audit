import json
import logging
from pathlib import Path
from datetime import datetime
from preprocessor import ImagePreprocessor
from classifier import DamageInference
from severity_scorer import SeverityScorer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class InfrastructureAuditPipeline:
    def __init__(self, model_path=None, confidence_threshold=0.5):
        logger.info("Initializing Urban Infrastructure Audit Pipeline...")
        self.preprocessor = ImagePreprocessor(target_size=(640, 640))
        self.classifier = DamageInference(model_path=model_path)
        self.scorer = SeverityScorer()
        self.confidence_threshold = confidence_threshold
        logger.info("Pipeline ready")

    def process_image(self, image_path, location=None):
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        logger.info(f"Processing: {image_path.name}")

        classification = self.classifier.predict_single(
            image_path,
            confidence_threshold=self.confidence_threshold
        )

        severity = self.scorer.score(
            image_path,
            damage_class=classification["class"]
        )

        result = {
            "image_name": image_path.name,
            "image_path": str(image_path),
            "timestamp": datetime.utcnow().isoformat(),
            "location": location or "Unknown",
            "classification": {
                "damage_class": classification["class"],
                "confidence": classification["confidence"],
                "above_threshold": classification["above_threshold"],
                "all_probabilities": classification["all_probabilities"]
            },
            "severity": {
                "score": severity["severity_score"],
                "label": severity["severity_label"],
                "affected_area_pct": severity["affected_area_pct"],
                "edge_density": severity["edge_density"],
                "composite_score": severity["composite_score"]
            },
            "action_required": severity["severity_score"] >= 3,
            "priority": "HIGH" if severity["severity_score"] >= 4
                       else "MEDIUM" if severity["severity_score"] == 3
                       else "LOW"
        }
        return result

    def process_batch(self, image_paths, location=None):
        results = []
        for path in image_paths:
            try:
                result = self.process_image(path, location)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {path}: {e}")
        summary = {
            "total_images": len(results),
            "action_required": sum(1 for r in results if r["action_required"]),
            "priority_breakdown": {
                "HIGH": sum(1 for r in results if r["priority"] == "HIGH"),
                "MEDIUM": sum(1 for r in results if r["priority"] == "MEDIUM"),
                "LOW": sum(1 for r in results if r["priority"] == "LOW")
            },
            "damage_classes": {}
        }
        for r in results:
            cls = r["classification"]["damage_class"]
            summary["damage_classes"][cls] = summary["damage_classes"].get(cls, 0) + 1
        return {"results": results, "summary": summary}

if __name__ == "__main__":
    pipeline = InfrastructureAuditPipeline(confidence_threshold=0.5)
    test_images = list(Path("../data/annotations/train/crack").glob("*.jpg"))[:5]
    if test_images:
        print(f"\nProcessing {len(test_images)} images...")
        output = pipeline.process_batch(test_images, location="Delhi, Ward 42")
        print("\n--- SUMMARY ---")
        print(json.dumps(output["summary"], indent=2))
        print("\n--- SAMPLE RESULT ---")
        print(json.dumps(output["results"][0], indent=2))
    print("\nPipeline test complete")
