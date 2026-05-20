import os
from typing import Any, Dict, Optional

from PIL import Image
import numpy as np

from logger import get_logger


logger = get_logger("dataset_analyzer")

def analyze_dataset(dataset_path):

    class_distribution = {}
    image_sizes = []
    total_images = 0

    for class_folder in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_folder)

        if os.path.isdir(class_path):
            count = 0

            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_path)
                    image_sizes.append(img.size)
                    count += 1
                    total_images += 1
                except Exception as e:
                    logger.warning(f"Skipping unreadable image {img_path}: {e}")
                    continue

            class_distribution[class_folder] = count

    if not image_sizes or not class_distribution:
        return {
            "num_classes": 0,
            "total_images": 0,
            "avg_image_size": None,
            "class_distribution": {},
            "imbalance_ratio": 0.0,
        }

    avg_width = int(np.mean([size[0] for size in image_sizes]))
    avg_height = int(np.mean([size[1] for size in image_sizes]))

    nonzero = [v for v in class_distribution.values() if v > 0]
    imbalance_ratio = (max(nonzero) / min(nonzero)) if nonzero else 0.0

    metadata = {
        "num_classes": len(class_distribution),
        "total_images": total_images,
        "avg_image_size": [avg_width, avg_height],
        "class_distribution": class_distribution,
        "imbalance_ratio": round(imbalance_ratio, 2)
    }

    return metadata
