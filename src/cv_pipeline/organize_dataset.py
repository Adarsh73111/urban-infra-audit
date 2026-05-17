import os
import shutil
import random
from pathlib import Path

# Base paths
PROCESSED_DIR = Path("/home/ssm-user/urban-infra-audit/data/processed")
ANNOTATIONS_DIR = Path("/home/ssm-user/urban-infra-audit/data/annotations")

# Our 6 damage classes
DAMAGE_CLASSES = [
    "crack",
    "pothole", 
    "spalling",
    "waterlogging",
    "exposed_rebar",
    "no_damage"
]

def create_class_dirs():
    for split in ["train", "val", "test"]:
        for cls in DAMAGE_CLASSES:
            path = ANNOTATIONS_DIR / split / cls
            path.mkdir(parents=True, exist_ok=True)
    print("Class directories created")

def count_images(directory):
    total = 0
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"]:
        total += len(list(Path(directory).rglob(ext)))
    return total

def split_and_copy(source_dir, class_name, train=0.7, val=0.15, test=0.15):
    source = Path(source_dir)
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"]:
        images.extend(list(source.rglob(ext)))
    
    if not images:
        print(f"No images found in {source_dir}")
        return 0
    
    random.shuffle(images)
    n = len(images)
    train_end = int(n * train)
    val_end = int(n * (train + val))
    
    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }
    
    for split, imgs in splits.items():
        dest_dir = ANNOTATIONS_DIR / split / class_name
        for i, img in enumerate(imgs):
            dest = dest_dir / f"{class_name}_{split}_{i:05d}{img.suffix}"
            shutil.copy2(img, dest)
    
    print(f"{class_name}: {n} images → train:{train_end} val:{val_end-train_end} test:{n-val_end}")
    return n

if __name__ == "__main__":
    random.seed(42)
    create_class_dirs()
    
    total = 0
    total += split_and_copy(PROCESSED_DIR / "concrete_cracks/Negative", "no_damage")
    total += split_and_copy(PROCESSED_DIR / "concrete_cracks/Positive", "crack")
    total += split_and_copy(PROCESSED_DIR / "pavement_cracks/Positive", "crack")
    total += split_and_copy(PROCESSED_DIR / "potholes/potholes", "pothole")
    
    print(f"\nTotal images organised: {total}")
    print("Dataset organisation complete")
