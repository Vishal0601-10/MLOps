import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from logger import get_logger
from paths import REGISTRY_DIR, atomic_write_json, ensure_base_dirs, registry_manifest_path


class ModelRegistry:
    def __init__(self, base_path: str = None):
        ensure_base_dirs()
        self.base_path = str(REGISTRY_DIR if base_path is None else Path(base_path))
        self.logger = get_logger()
        self.metadata_file = str(registry_manifest_path())
        self.manifest = self._load_manifest()

    def _load_manifest(self):
        try:
            if os.path.exists(self.metadata_file):
                with open(self.metadata_file, "r") as f:
                    data = json.load(f)
                    if "models" not in data:
                        data["models"] = {}
                    return data
        except Exception as e:
            self.logger.warning(f"Could not load manifest: {e}")

        return {"models": {}}

    def _save_manifest(self):
        try:
            os.makedirs(self.base_path, exist_ok=True)
            atomic_write_json(Path(self.metadata_file), self.manifest)
            self.logger.debug("Manifest saved to registry")
        except Exception as e:
            self.logger.error(f"Failed to save manifest: {e}")

    def _get_next_version(self, task_type: str) -> int:
        if task_type not in self.manifest["models"]:
            return 1

        versions = list(self.manifest["models"][task_type].get("versions", {}).keys())
        if not versions:
            return 1

        # version keys are like "v1", "v2", ...
        return max(int(v.lstrip("v")) for v in versions) + 1

    def register_model(self, source_path, task_type, experiment_id, metrics, config):
        # Create task directory if needed
        task_dir = os.path.join(self.base_path, task_type)
        os.makedirs(task_dir, exist_ok=True)

        # Get version number
        version = self._get_next_version(task_type)

        # Create version directory
        version_name = f"v{version}"
        version_dir = os.path.join(task_dir, version_name)
        os.makedirs(version_dir, exist_ok=True)

        # Determine model filename based on source
        model_ext = os.path.splitext(source_path)[1]
        model_filename = f"model{model_ext}"
        dest_path = os.path.join(version_dir, model_filename)

        # Copy model file
        try:
            shutil.copy(source_path, dest_path)
            self.logger.info(f"Model registered: {dest_path}")
        except Exception as e:
            self.logger.error(f"Failed to copy model: {e}")
            return None

        # Create metadata file
        metadata = {
            "version": version_name,
            "task_type": task_type,
            "experiment_id": experiment_id,
            "registered_at": datetime.now().isoformat(),
            "metrics": metrics,
            "config": config,
            "model_path": dest_path,
        }

        metadata_path = os.path.join(version_dir, "metadata.json")
        try:
            atomic_write_json(Path(metadata_path), metadata)
            self.logger.info(f"Metadata saved: {metadata_path}")
        except Exception as e:
            self.logger.error(f"Failed to save metadata: {e}")

        # Update manifest
        if task_type not in self.manifest["models"]:
            self.manifest["models"][task_type] = {
                "versions": {},
                "latest": version_name,
            }

        self.manifest["models"][task_type]["versions"][version_name] = {
            "path": model_filename,
            "metrics": metrics,
            "registered_at": datetime.now().isoformat(),
            "experiment_id": experiment_id,
        }
        self.manifest["models"][task_type]["latest"] = version_name
        self._save_manifest()

        return dest_path

    def get_latest_model(self, task_type):
        if task_type not in self.manifest["models"]:
            self.logger.warning(f"No models found for task: {task_type}")
            return None

        version = self.manifest["models"][task_type].get("latest")
        if version:
            return self.get_model(task_type, version)
        return None

    def get_model(self, task_type, version):
        version_dir = os.path.join(self.base_path, task_type, version)
        metadata_path = os.path.join(version_dir, "metadata.json")

        if not os.path.exists(metadata_path):
            self.logger.warning(f"Model not found: {task_type}/{version}")
            return None

        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            metadata["version_dir"] = version_dir
            return metadata
        except Exception as e:
            self.logger.error(f"Failed to load model metadata: {e}")
            return None

    def list_models(self, task_type=None):
        if task_type:
            if task_type not in self.manifest["models"]:
                return {}
            return {"models": {task_type: self.manifest["models"][task_type]}}
        # For dashboard use, wrap under "models" key
        return {"models": self.manifest["models"]}

    def get_model_versions(self, task_type):
        if task_type not in self.manifest["models"]:
            return []

        versions = self.manifest["models"][task_type].get("versions", {})
        return list(versions.keys())

    def set_production(self, task_type, version):
        if task_type not in self.manifest["models"]:
            self.logger.error(f"Task type not found: {task_type}")
            return False

        # Update manifest to mark as production
        self.manifest["models"][task_type]["production"] = version
        self._save_manifest()

        # Copy to production directory
        source_dir = os.path.join(self.base_path, task_type, version)
        prod_dir = os.path.join(self.base_path, "production", task_type)
        os.makedirs(prod_dir, exist_ok=True)

        try:
            # Copy model file(s)
            for file in os.listdir(source_dir):
                if file.endswith((".h5", ".pkl", ".keras")):
                    src = os.path.join(source_dir, file)
                    dst = os.path.join(prod_dir, file)
                    shutil.copy(src, dst)

            self.logger.info(f"Model set to production: {task_type}/{version}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to set production model: {e}")
            return False


_registry = None


def get_registry():
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry

