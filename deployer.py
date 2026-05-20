"""Deployment packager and platform deploy helpers."""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import requests

from logger import get_logger
from paths import REGISTRY_DIR, run_dir


class ModelDeployer:
    """Create deployable artifacts and publish to supported platforms."""

    def __init__(self, dataset_id: str, run_id: str) -> None:
        self.dataset_id = dataset_id
        self.run_id = run_id
        self.logger = get_logger("deployer", dataset_id=dataset_id)
        self.src_run = run_dir(dataset_id, run_id)
        self.package_dir = self.src_run / "deploy_package"

    def _atomic_write_json(self, path: Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    def package(self) -> str:
        """Create deploy package in run folder."""
        try:
            self.package_dir.mkdir(parents=True, exist_ok=True)
            model_src = self.src_run / "model.h5"
            classes_src = self.src_run / "class_names.json"
            if not model_src.exists():
                raise FileNotFoundError(f"Missing model artifact: {model_src}")
            if not classes_src.exists():
                raise FileNotFoundError(f"Missing class names artifact: {classes_src}")

            shutil.copy2(model_src, self.package_dir / "model.h5")
            shutil.copy2(classes_src, self.package_dir / "class_names.json")

            app_template = """from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io, json

app = FastAPI(title="AutoVision Deploy API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
model = tf.keras.models.load_model("model.h5")
with open("class_names.json","r",encoding="utf-8") as f:
    class_names = json.load(f)
if isinstance(class_names, dict):
    class_names = class_names.get("class_names", [])

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB").resize((224,224))
        arr = np.expand_dims(np.array(image)/255.0, axis=0)
        pred = model.predict(arr, verbose=0)[0]
        top_idx = np.argsort(pred)[::-1][:3]
        top3 = [{"class": class_names[i] if i < len(class_names) else str(i), "probability": float(pred[i])} for i in top_idx]
        return {"predicted_class": top3[0]["class"], "confidence": top3[0]["probability"], "top3": top3}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
"""
            (self.package_dir / "app.py").write_text(app_template, encoding="utf-8")
            (self.package_dir / "requirements.txt").write_text(
                "fastapi==0.115.0\nuvicorn==0.30.6\ntensorflow==2.15.0\npillow==10.4.0\nnumpy==1.26.4\npython-multipart==0.0.9\n",
                encoding="utf-8",
            )
            (self.package_dir / "README.md").write_text(
                "# AutoVision Deploy Package\n\n## Endpoints\n- `GET /health`\n- `POST /predict` (multipart image upload)\n",
                encoding="utf-8",
            )
            self.logger.info(f"Deploy package ready at {self.package_dir}")
            return str(self.package_dir)
        except Exception as e:
            self.logger.error(f"Failed to package deploy artifacts: {e}")
            raise

    def deploy_to_huggingface(self, hf_token: str, repo_name: str) -> str:
        """Upload deploy package to HuggingFace Space."""
        try:
            from huggingface_hub import HfApi
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Missing dependency 'huggingface_hub'. Install it with: pip install huggingface-hub"
            ) from e

        self.package()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=repo_name, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=str(self.package_dir), repo_id=repo_name, repo_type="space")
        url = f"https://huggingface.co/spaces/{repo_name}"
        self.logger.info(f"Deployed to HuggingFace: {url}")
        return url

    def deploy_to_render(self, render_api_key: str, service_name: str) -> str:
        """Create a Render web service from packaged app."""
        self.package()
        dockerfile = """FROM python:3.10-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
"""
        (self.package_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        headers = {"Authorization": f"Bearer {render_api_key}", "Content-Type": "application/json"}
        payload = {
            "type": "web_service",
            "name": service_name,
            "env": "docker",
            "dockerContext": ".",
            "dockerfilePath": "Dockerfile",
        }
        try:
            resp = requests.post("https://api.render.com/v1/services", headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            url = data.get("service", {}).get("serviceDetails", {}).get("url") or data.get("url", "")
            self.logger.info(f"Deployed to Render: {url}")
            return url
        except Exception as e:
            self.logger.error(f"Render deploy failed: {e}")
            raise

