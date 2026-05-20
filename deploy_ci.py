import argparse
import json
import os
import requests
import sys
import time


def deploy_render(api_image, dashboard_image, render_key):
    """
    Uses Render API v1 to create/update two web services.
    Render free tier: 750 hours/month, spins down after 15min idle.
    """
    headers = {
        "Authorization": f"Bearer {render_key}",
        "Content-Type": "application/json"
    }
    base = "https://api.render.com/v1"
    
    services = [
        {
            "name": "autovision-api",
            "image": api_image,
            "port": 8000,
            "plan": "free",
            "envVars": [
                {"key": "OLLAMA_URL", "value": os.getenv("OLLAMA_URL", "")},
                {"key": "PYTHONUNBUFFERED", "value": "1"},
            ]
        },
        {
            "name": "autovision-dashboard", 
            "image": dashboard_image,
            "port": 8501,
            "plan": "free",
            "envVars": [
                {"key": "API_BASE_URL", 
                 "value": os.getenv("RENDER_API_URL", "")},
            ]
        }
    ]
    
    for svc in services:
        r = requests.get(f"{base}/services?name={svc['name']}", headers=headers)
        existing = r.json()
        
        if existing:
            service_id = existing[0]['service']['id']
            requests.post(
                f"{base}/services/{service_id}/deploys",
                headers=headers,
                json={"imageUrl": svc["image"]}
            )
            print(f"Redeployed {svc['name']}: {service_id}")
        else:
            payload = {
                "name": svc["name"],
                "type": "web_service",
                "runtime": "image",
                "image": {"url": svc["image"]},
                "plan": svc["plan"],
                "region": "oregon",
                "numInstances": 1,
                "envVars": svc["envVars"],
            }
            r = requests.post(f"{base}/services", headers=headers, json=payload)
            print(f"Created {svc['name']}: {r.json()}")


def deploy_huggingface(hf_token, repo_prefix):
    """
    Deploys a Gradio-wrapped inference app to HuggingFace Spaces.
    HF Spaces free tier: CPU, always-on, 16GB RAM.
    Only the inference API is deployed here (not the full dashboard).
    """
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    
    repo_id = f"{repo_prefix}/autovision-inference"
    
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=False
    )
    
    gradio_app = '''
import gradio as gr
import numpy as np
from PIL import Image
import json, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

model = tf.keras.models.load_model("model.h5")
with open("class_names.json") as f:
    class_names = json.load(f)

def predict(image):
    img = Image.fromarray(image).convert("RGB").resize((224, 224))
    arr = np.array(img)[None] / 255.0
    preds = model.predict(arr)[0]
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}

gr.Interface(
    fn=predict,
    inputs=gr.Image(),
    outputs=gr.Label(num_top_classes=3),
    title="AutoVision Inference",
    description="Upload an image to classify it."
).launch()
'''
    
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        (p / "app.py").write_text(gradio_app)
        (p / "requirements.txt").write_text(
            "gradio\ntensorflow\nnumpy\nPillow\n"
        )
        import shutil
        src = pathlib.Path("registry/production/image_classification")
        if (src / "model.h5").exists():
            shutil.copy(src / "model.h5", p / "model.h5")
            shutil.copy(src / "class_names.json", p / "class_names.json")
        
        api.upload_folder(
            folder_path=str(p),
            repo_id=repo_id,
            repo_type="space"
        )
    
    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"Deployed to HuggingFace Spaces: {url}")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=["render", "huggingface", "both"])
    parser.add_argument("--api-image", default="")
    parser.add_argument("--dashboard-image", default="")
    parser.add_argument("--render-key", default=os.getenv("RENDER_API_KEY"))
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
    parser.add_argument("--hf-repo-prefix", default="autovision")
    args = parser.parse_args()
    
    if args.platform in ("render", "both"):
        deploy_render(args.api_image, args.dashboard_image, args.render_key)
    if args.platform in ("huggingface", "both"):
        deploy_huggingface(args.hf_token, args.hf_repo_prefix)
