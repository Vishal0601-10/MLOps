import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path


logger = logging.getLogger(__name__)


class DatasetUploader:
    """Handles dataset folder uploads and basic structure analysis."""

    def __init__(self, upload_dir: str = "uploaded_datasets"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(exist_ok=True)
        self.metadata_file = self.upload_dir / "datasets_manifest.json"
        self.datasets = self._load_manifest()
        self.max_size_gb = 10  # Support up to 10GB datasets

    def _load_manifest(self):
        if self.metadata_file.exists():
            with open(self.metadata_file) as f:
                return json.load(f)
        return {"datasets": {}}

    def _save_manifest(self):
        with open(self.metadata_file, "w") as f:
            json.dump(self.datasets, f, indent=2)

    def _get_folder_size_mb(self, path: str) -> float:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    total += os.path.getsize(filepath)
                except OSError:
                    # Skip files that cannot be accessed
                    continue
        return round(total / 1024 / 1024, 2)

    def _count_images(self, path: str) -> int:
        image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
        count = 0

        try:
            for root, _, files in os.walk(path):
                for file in files:
                    if Path(file).suffix.lower() in image_extensions:
                        count += 1
        except Exception as e:
            logger.error(f"Error counting images: {str(e)}")

        return count

    def _analyze_folder_structure(self, folder_path: str) -> dict:
        analysis = {
            "has_train": False,
            "has_test": False,
            "has_val": False,
            "has_class_folders": False,
            "train_path": None,
            "test_path": None,
            "val_path": None,
            "num_classes": 0,
            "num_images": 0,
            "split_info": {},
        }

        try:
            items = os.listdir(folder_path)

            # Check for train folder
            train_dir = None
            for item in items:
                if item.lower() in ["train", "training"]:
                    train_dir = os.path.join(folder_path, item)
                    analysis["has_train"] = True
                    analysis["train_path"] = train_dir
                    break

            # Check for test folder
            test_dir = None
            for item in items:
                if item.lower() in ["test", "testing"]:
                    test_dir = os.path.join(folder_path, item)
                    analysis["has_test"] = True
                    analysis["test_path"] = test_dir
                    break

            # Check for validation folder
            val_dir = None
            for item in items:
                if item.lower() in ["val", "validation"]:
                    val_dir = os.path.join(folder_path, item)
                    analysis["has_val"] = True
                    analysis["val_path"] = val_dir
                    break

            # Analyze structure and count images
            if train_dir and os.path.isdir(train_dir):
                class_dirs = [
                    d
                    for d in os.listdir(train_dir)
                    if os.path.isdir(os.path.join(train_dir, d))
                ]
                if class_dirs:
                    analysis["has_class_folders"] = True
                    analysis["num_classes"] = len(class_dirs)

                    # Count images in each split
                    for split_name, split_path in [
                        ("train", train_dir),
                        ("test", test_dir),
                        ("val", val_dir),
                    ]:
                        if split_path:
                            count = self._count_images(split_path)
                            analysis["split_info"][split_name] = {
                                "count": count,
                                "path": split_path,
                            }
                            if split_name == "train":
                                analysis["num_images"] = count
            else:
                # No train folder - count images in root if they exist
                analysis["num_images"] = self._count_images(folder_path)

        except Exception as e:
            logger.error(f"Error analyzing folder structure: {str(e)}")

        return analysis

    def _determine_task_type(self, analysis: dict) -> str:
        # Image classification with explicit train split and class folders
        if analysis.get("has_class_folders") and analysis.get("has_train"):
            return "image_classification_split"

        # Simple image classification (images in a folder)
        if analysis.get("num_images", 0) > 0:
            return "image_classification"

        # TODO: extend to tabular / text / detection detection
        return "unknown"

    def upload_dataset_folder(self, source_folder_path: str, dataset_name: str) -> dict:
        try:
            source_path = Path(source_folder_path)

            if not source_path.exists() or not source_path.is_dir():
                raise ValueError(f"Folder not found: {source_folder_path}")

            # Create dataset directory
            dataset_id = f"{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            dataset_path = self.upload_dir / dataset_id

            logger.info(f"Copying dataset from {source_path} to {dataset_path}")

            # Copy entire folder
            shutil.copytree(source_path, dataset_path, dirs_exist_ok=True)

            # Analyze structure
            analysis = self._analyze_folder_structure(str(dataset_path))

            # Calculate size
            total_size_mb = self._get_folder_size_mb(str(dataset_path))
            total_size_gb = round(total_size_mb / 1024, 2)

            if total_size_gb > self.max_size_gb:
                raise ValueError(
                    f"Dataset too large ({total_size_gb} GB). "
                    f"Maximum allowed is {self.max_size_gb} GB."
                )

            # Determine task type based on structure
            task_type = self._determine_task_type(analysis)

            # Store metadata
            dataset_info = {
                "id": dataset_id,
                "name": dataset_name,
                "path": str(dataset_path),
                "created_at": datetime.now().isoformat(),
                "total_size_mb": total_size_mb,
                "total_size_gb": total_size_gb,
                "folder_structure": analysis,
                "task_type": task_type,
                "status": "ready",
            }

            self.datasets["datasets"][dataset_id] = dataset_info
            self._save_manifest()

            logger.info(f"Dataset uploaded: {dataset_id}")
            logger.info(f"Size: {total_size_gb} GB")
            logger.info(f"Task Type: {task_type}")
            logger.info(
                f"Train/Test Split: {analysis.get('has_train')}/{analysis.get('has_test')}"
            )

            return dataset_info

        except Exception as e:
            logger.error(f"Error uploading dataset folder: {str(e)}")
            raise

    def get_dataset_info(self, dataset_id: str):
        return self.datasets.get("datasets", {}).get(dataset_id)

    def list_datasets(self) -> dict:
        return self.datasets.get("datasets", {})

    def delete_dataset(self, dataset_id: str) -> bool:
        try:
            dataset_info = self.datasets["datasets"].get(dataset_id)
            if dataset_info:
                shutil.rmtree(dataset_info["path"], ignore_errors=True)
                del self.datasets["datasets"][dataset_id]
                self._save_manifest()
                logger.info(f"Dataset deleted: {dataset_id}")
                return True
        except Exception as e:
            logger.error(f"Error deleting dataset: {str(e)}")
        return False

    def get_dataset_path(self, dataset_id: str):
        info = self.get_dataset_info(dataset_id)
        return Path(info["path"]) if info else None

    def get_train_test_paths(self, dataset_id: str):
        info = self.get_dataset_info(dataset_id)
        if not info:
            return None, None

        structure = info.get("folder_structure", {})
        train_path = structure.get("train_path")
        test_path = structure.get("test_path")

        return train_path, test_path


_uploader = None


def get_uploader() -> DatasetUploader:
    global _uploader
    if _uploader is None:
        _uploader = DatasetUploader()
    return _uploader

