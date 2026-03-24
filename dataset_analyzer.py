import os
from PIL import Image
import numpy as np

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
                except:
                    continue

            class_distribution[class_folder] = count

    avg_width = int(np.mean([size[0] for size in image_sizes]))
    avg_height = int(np.mean([size[1] for size in image_sizes]))

    imbalance_ratio = max(class_distribution.values()) / min(class_distribution.values())

    metadata = {
        "num_classes": len(class_distribution),
        "total_images": total_images,
        "avg_image_size": [avg_width, avg_height],
        "class_distribution": class_distribution,
        "imbalance_ratio": round(imbalance_ratio, 2)
    }

    return metadata
