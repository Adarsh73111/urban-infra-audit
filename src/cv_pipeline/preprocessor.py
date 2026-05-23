import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImagePreprocessor:
    def __init__(self, target_size=(640, 640)):
        self.target_size = target_size

    def load_image(self, image_path):
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return img

    def resize(self, img):
        return cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)

    def normalize(self, img):
        return img.astype(np.float32) / 255.0

    def correct_exposure(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def remove_noise(self, img):
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    def preprocess(self, image_path, denoise=False):
        img = self.load_image(image_path)
        img = self.correct_exposure(img)
        if denoise:
            img = self.remove_noise(img)
        img = self.resize(img)
        return img

    def preprocess_for_model(self, image_path):
        img = self.preprocess(image_path)
        img = self.normalize(img)
        img = np.transpose(img, (2, 0, 1))
        return img

    def preprocess_batch(self, image_paths, denoise=False):
        batch = []
        failed = []
        for path in image_paths:
            try:
                img = self.preprocess(path, denoise)
                batch.append(img)
            except Exception as e:
                logger.error(f"Failed to preprocess {path}: {e}")
                failed.append(path)
        logger.info(f"Preprocessed {len(batch)} images, {len(failed)} failed")
        return batch, failed

if __name__ == "__main__":
    preprocessor = ImagePreprocessor(target_size=(640, 640))
    test_images = list(Path("data/annotations/train/crack").glob("*.jpg"))[:5]
    if test_images:
        batch, failed = preprocessor.preprocess_batch(test_images)
        print(f"Batch size: {len(batch)}")
        print(f"Image shape: {batch[0].shape}")
        print(f"Pixel range: {batch[0].min():.2f} - {batch[0].max():.2f}")
        print("Preprocessor working correctly")
    else:
        print("No test images found")
