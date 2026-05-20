"""AutoVision Streamlit dashboard with Upload/Train/Experiments/Registry/Test/Deploy tabs."""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st
from PIL import Image

from auto_train_pipeline import train_with_dataset
from dataset_preprocessor import DatasetPreprocessor
from dataset_uploader import get_uploader
from decision_engine import generate_training_plan
from deployer import ModelDeployer
from experiment_tracker import get_tracker
from logger import get_logger
from model_registry import get_registry
from paths import REGISTRY_DIR, dataset_dir, dataset_logs_dir, run_dir
from task_router import detect_task

st.set_page_config(page_title="AutoVision Dashboard", page_icon="🤖", layout="wide")
logger = get_logger("dashboard")
uploader = get_uploader()
tracker = get_tracker()
registry = get_registry()


def _autorefresh(interval_ms: int, key: str) -> None:
    """
    Streamlit does not provide `st.autorefresh`.
    Use the community component if installed; otherwise, degrade gracefully.
    """
    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=interval_ms, key=key)
    except Exception:
        # If the component isn't installed (or fails), keep the page usable without auto-refresh.
        return


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _all_datasets() -> Dict[str, Dict[str, Any]]:
    return uploader.list_datasets() or {}


def _tail_file(path: Path, max_lines: int = 120) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def _promote_run_to_production(dataset_id: str, run_id: str, task_type: str) -> bool:
    try:
        src = run_dir(dataset_id, run_id)
        model_src = src / "model.h5"
        classes_src = src / "class_names.json"
        if not model_src.exists():
            return False
        dst = REGISTRY_DIR / "production" / dataset_id / task_type
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_src, dst / "model.h5")
        if classes_src.exists():
            shutil.copy2(classes_src, dst / "class_names.json")
        return True
    except Exception as e:
        logger.error(f"Failed production promotion for {dataset_id}/{run_id}: {e}")
        return False


def _render_upload_tab() -> None:
    st.subheader("Upload Dataset")
    col1, col2 = st.columns([2, 1])
    with col1:
        dataset_name = st.text_input("Dataset Name", value="my_dataset")
        folder_path = st.text_input("Folder Path", value="", placeholder="E:\\path\\to\\dataset")
        if st.button("Upload Dataset", use_container_width=True):
            if not dataset_name or not folder_path:
                st.warning("Provide dataset name and path.")
            else:
                try:
                    info = uploader.upload_dataset_folder(folder_path, dataset_name)
                    st.session_state["current_dataset_id"] = info["id"]
                    st.success(f"Uploaded: {info['id']}")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

        datasets = _all_datasets()
        if not datasets:
            return
        selected_id = st.selectbox("Dataset", list(datasets.keys()), key="upload_dataset_select")
        info = datasets[selected_id]
        st.session_state["current_dataset_id"] = selected_id

        task_options = {
            "Image Classification": "image_classification",
            "Object Detection": "object_detection",
            "Image Segmentation": "image_segmentation",
            "Tabular Classification": "tabular_classification",
            "Tabular Regression": "tabular_regression",
            "NLP / Text Classification": "nlp_text_classification",
        }
        suggested = detect_task(info["path"])
        reverse_map = {v: k for k, v in task_options.items()}
        default_label = reverse_map.get(suggested, "Image Classification")
        selected_label = st.radio(
            "Task Selector",
            options=list(task_options.keys()),
            index=list(task_options.keys()).index(default_label),
            horizontal=True,
        )
        if st.button("Confirm Task & Preprocess", use_container_width=True):
            confirmed = task_options[selected_label]
            try:
                uploader.update_dataset_task_type(selected_id, confirmed)
                report = DatasetPreprocessor(selected_id, confirmed).run()
                uploader.update_dataset_metadata(
                    selected_id,
                    {
                        "preprocessed": True,
                        "task_type": confirmed,
                        "preprocessing_issues": report.issues_found,
                        "preprocessing_fixes": report.fixes_applied,
                        "preprocessing_warnings": report.warnings,
                        "ready_for_training": report.ready_for_training,
                        "preprocessing_blocking_reason": report.blocking_reason,
                    },
                )
                st.success("Preprocessing complete.")
                st.rerun()
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")

        info = uploader.get_dataset_info(selected_id) or info
        with st.expander("Preprocessing Report", expanded=False):
            # Prefer manifest fields; fall back to on-disk report for older entries.
            if not any(
                [
                    info.get("preprocessing_fixes"),
                    info.get("preprocessing_warnings"),
                    info.get("preprocessing_issues"),
                ]
            ):
                try:
                    rp = dataset_dir(selected_id) / "preprocessing_report.json"
                    if rp.exists():
                        st.json(json.loads(rp.read_text(encoding="utf-8")))
                except Exception:
                    pass
            for x in info.get("preprocessing_fixes", []):
                st.success(x)
            for x in info.get("preprocessing_warnings", []):
                st.warning(x)
            for x in info.get("preprocessing_issues", []):
                st.error(x)

        fs = info.get("folder_structure", {}) or {}
        st.markdown("### Dataset Health")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total images/rows", fs.get("num_images", fs.get("num_rows", 0)))
        c2.metric("Issues found", len(info.get("preprocessing_issues", [])))
        c3.metric("Fixes applied", len(info.get("preprocessing_fixes", [])))

        class_dist = fs.get("class_distribution", {})
        if class_dist:
            st.bar_chart(pd.DataFrame({"class": list(class_dist.keys()), "count": list(class_dist.values())}).set_index("class"))
        warnings = info.get("preprocessing_warnings", [])
        if warnings:
            st.markdown("Warnings:")
            for w in warnings:
                st.write(f"- {w}")

    with col2:
        st.subheader("Uploaded Datasets")
        for did, d in _all_datasets().items():
            with st.expander(f"{d.get('name')} ({did[:8]})"):
                st.write(f"Task: `{d.get('task_type', 'unknown')}`")
                st.write(f"Preprocessed: `{d.get('preprocessed', False)}`")
                st.write(f"Ready: `{d.get('ready_for_training', True)}`")
                delete_key = f"delete_ds_{did}"
                if st.button("Delete dataset", key=delete_key, use_container_width=True):
                    # Track deletion intent in session state for a lightweight confirmation.
                    st.session_state["confirm_delete_dataset_id"] = did

        confirm_id = st.session_state.get("confirm_delete_dataset_id")
        if confirm_id:
            st.warning(f"Confirm delete dataset `{confirm_id}`. This removes data + runs.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Confirm delete", type="primary", use_container_width=True):
                    try:
                        tracker.delete_dataset(confirm_id)
                    except Exception:
                        pass
                    ok = uploader.delete_dataset(confirm_id)
                    st.session_state["confirm_delete_dataset_id"] = None
                    st.success("Deleted." if ok else "Delete failed.")
                    st.rerun()
            with c2:
                if st.button("Cancel", use_container_width=True):
                    st.session_state["confirm_delete_dataset_id"] = None
                    st.rerun()


def _render_train_tab() -> None:
    st.subheader("Train")
    datasets = {k: v for k, v in _all_datasets().items() if v.get("preprocessed")}
    if not datasets:
        st.info("No preprocessed datasets available.")
        return
    ds_id = st.selectbox("Dataset", list(datasets.keys()), key="train_ds")
    info = datasets[ds_id]
    st.write(f"Task Type: `{info.get('task_type', 'unknown')}`")
    st.session_state["current_dataset_id"] = ds_id

    # Initialize training state
    if "training_active" not in st.session_state:
        st.session_state["training_active"] = False
    if "stop_training_flag" not in st.session_state:
        st.session_state["stop_training_flag"] = False

    if st.button("Show LLM Training Plan"):
        metadata = {
            "task_type": info.get("task_type", "image_classification"),
            "dataset_size": info.get("folder_structure", {}).get("num_images", 0),
            "num_classes": info.get("folder_structure", {}).get("num_classes", 0),
        }
        plan = generate_training_plan(metadata, "image_classification", [])
        st.session_state["editable_plan"] = plan

    plan = st.session_state.get("editable_plan", [])
    edited = []
    for i, cfg in enumerate(plan):
        with st.expander(f"Config {i+1}: {cfg.get('model','unknown')}", expanded=False):
            model = st.text_input("Model", value=str(cfg.get("model", "")), key=f"m{i}")
            lr = st.number_input("LR", value=float(cfg.get("learning_rate", 1e-3)), format="%.6f", key=f"lr{i}")
            bs = st.number_input("Batch Size", value=int(cfg.get("batch_size", 32)), step=1, key=f"bs{i}")
            ep = st.number_input("Epochs", value=int(cfg.get("epochs", 20)), step=1, key=f"ep{i}")
            reason = st.text_area("LLM reason", value=str(cfg.get("reason", "")), key=f"r{i}")
            edited.append({"model": model, "learning_rate": lr, "batch_size": int(bs), "epochs": int(ep), "reason": reason})
    if edited:
        st.session_state["editable_plan"] = edited

    # Training control buttons
    col1, col2 = st.columns([3, 1])
    with col1:
        start_training = st.button("Start Training", use_container_width=True, disabled=st.session_state["training_active"])
    with col2:
        if st.session_state["training_active"]:
            if st.button("Stop Training", use_container_width=True, type="secondary"):
                st.session_state["stop_training_flag"] = True
                st.warning("Training stop requested - waiting for current epoch to finish...")
                st.rerun()

    if start_training:
        st.session_state["training_active"] = True
        st.session_state["stop_training_flag"] = False
        with st.spinner("Training started..."):
            try:
                result = train_with_dataset(ds_id, auto_train_enabled=True, max_retries=2)
                st.session_state["latest_train_result"] = result
                st.success(result.get("status", "done"))
            except Exception as e:
                st.error(f"Training error: {e}")
            finally:
                st.session_state["training_active"] = False
                st.session_state["stop_training_flag"] = False

    # Training status indicator
    status_col, info_col = st.columns([1, 3])
    with status_col:
        if st.session_state["training_active"]:
            st.success("● TRAINING ACTIVE")
        else:
            st.info("○ Idle")
    with info_col:
        if st.session_state["stop_training_flag"]:
            st.warning("⚠ Stop requested - waiting for epoch completion...")

    st.markdown("### Live Training Monitor")
    _autorefresh(interval_ms=3000, key="monitor_refresh")
    # Real-time terminal-like logs for training.
    log_text = _tail_file(dataset_logs_dir(ds_id) / "training.log", max_lines=140)
    if log_text:
        st.markdown("#### Live Training Terminal")
        st.code(log_text, language="text")
    runs = tracker.get_runs_for_dataset(ds_id)
    if runs:
        last = runs[0]
        detail = tracker.get_run_detail(ds_id, last.get("run_id"))
        metrics = detail.get("metrics_per_epoch", []) if detail else []
        st.write(f"Watchdog status: `{last.get('status', 'running').title()}`")
        if last.get("failure_reason"):
            st.warning(f"Run failed ({last.get('failure_reason')}) -> Re-planning with new config...")
        if metrics:
            mdf = pd.DataFrame(metrics)
            st.line_chart(mdf.set_index("epoch")[["train_loss", "val_loss", "val_accuracy"]])
            tail = metrics[-1]
            st.write(
                f"Epoch {tail.get('epoch')} | train_loss={tail.get('train_loss')} | val_loss={tail.get('val_loss')} | val_accuracy={tail.get('val_accuracy')}"
            )
        else:
            run_id = last.get("run_id")
            if run_id:
                progress_path = run_dir(ds_id, run_id) / "training_progress.json"
                if progress_path.exists():
                    progress = json.loads(progress_path.read_text(encoding="utf-8"))
                    epochs = progress.get("epochs", []) or []
                    if epochs:
                        pdf = pd.DataFrame(epochs)
                        cols = [c for c in ["epoch", "loss", "accuracy", "val_loss", "val_accuracy"] if c in pdf.columns]
                        if "epoch" in cols:
                            pdf = pdf[cols].set_index("epoch")
                        st.line_chart(pdf[[c for c in pdf.columns if c != "timestamp"]])


def _render_experiments_tab() -> None:
    st.subheader("Experiments")
    datasets = _all_datasets()
    if not datasets:
        st.info("No datasets.")
        return
    default_ds = st.session_state.get("current_dataset_id", list(datasets.keys())[0])
    ds_id = st.selectbox("Dataset Filter", list(datasets.keys()), index=list(datasets.keys()).index(default_ds) if default_ds in datasets else 0)
    runs = tracker.get_runs_for_dataset(ds_id)
    if not runs:
        st.info("No runs for this dataset.")
        return
    rows = []
    for r in runs:
        rows.append(
            {
                "run_id": r.get("run_id", "")[:8],
                "model": r.get("model", ""),
                "val_accuracy": r.get("best_val_accuracy", 0.0),
                "status": r.get("status", ""),
                "duration": r.get("duration_seconds", 0.0),
                "timestamp": r.get("timestamp", ""),
                "_full_run_id": r.get("run_id", ""),
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df.drop(columns=["_full_run_id"]), use_container_width=True)
    selected = st.selectbox("Run Detail", [r["_full_run_id"] for r in rows])
    detail = tracker.get_run_detail(ds_id, selected)
    if detail:
        with st.expander("Run Detail", expanded=True):
            st.json(detail.get("config", {}))
            m = detail.get("metrics_per_epoch", [])
            if m:
                mdf = pd.DataFrame(m)
                st.line_chart(mdf.set_index("epoch")[["train_loss", "val_loss", "val_accuracy"]])
            st.text_area("LLM reasoning", value=detail.get("llm_reasoning", ""), height=120)
            fr = detail.get("run_summary", {}).get("failure_reason", "")
            if fr:
                st.error(f"Failure reason: {fr}")
            if st.button("Set as Production", key=f"set_prod_{selected}"):
                task_type = datasets[ds_id].get("task_type", "image_classification")
                ok = _promote_run_to_production(ds_id, selected, task_type)
                st.success("Promoted" if ok else "Promotion failed")
            if st.button("Delete run", key=f"del_run_{selected}"):
                ok = tracker.delete_run(ds_id, selected)
                st.success("Deleted" if ok else "Delete failed")
                st.rerun()


def _render_registry_tab() -> None:
    st.subheader("Registry")
    models = (registry.list_models() or {}).get("models", {})
    rows = []
    for task_type, block in models.items():
        for version, meta in (block.get("versions", {}) or {}).items():
            rows.append(
                {
                    "dataset": (meta.get("config", {}) or {}).get("dataset_id", "unknown"),
                    "version": version,
                    "task_type": task_type,
                    "val_accuracy": (meta.get("metrics", {}) or {}).get("val_accuracy", 0.0),
                    "created_at": meta.get("registered_at", ""),
                    "status": "production" if block.get("production") == version else "draft",
                }
            )
    if not rows:
        st.info("No registry entries.")
        return
    rdf = pd.DataFrame(rows)
    st.dataframe(rdf, use_container_width=True)
    selected = st.multiselect("Compare two versions", options=rdf["version"].tolist())
    if len(selected) == 2:
        a = rdf[rdf["version"] == selected[0]].iloc[0].to_dict()
        b = rdf[rdf["version"] == selected[1]].iloc[0].to_dict()
        st.json({"left": a, "right": b, "diff_val_accuracy": a["val_accuracy"] - b["val_accuracy"]})
    task = st.selectbox("Task type for promotion", options=list(models.keys()))
    ver = st.selectbox("Version", options=list((models[task].get("versions") or {}).keys()))
    if st.button("Promote to Production"):
        ok = registry.set_production(task, ver)
        st.success("Promoted" if ok else "Failed")


def _render_test_tab() -> None:
    st.subheader("Test")
    datasets = _all_datasets()
    if not datasets:
        st.info("No datasets.")
        return
    ds_id = st.selectbox("Dataset", list(datasets.keys()), key="test_ds")
    task = datasets[ds_id].get("task_type", "image_classification")
    api_base = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")

    if task.startswith("image"):
        file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
        if file:
            st.image(Image.open(file), caption="Input", use_container_width=True)
            if st.button("Predict Image"):
                resp = requests.post(
                    f"{api_base}/predict_image",
                    params={"dataset_id": ds_id},
                    files={"file": (file.name, file.getvalue(), file.type or "image/jpeg")},
                    timeout=60,
                )
                out = resp.json()
                st.json(out)
                top3 = out.get("top3", [])
                if top3:
                    bar = pd.DataFrame({"class": [x["class"] for x in top3], "probability": [x["probability"] for x in top3]}).set_index("class")
                    st.bar_chart(bar)
                    st.write("Confident" if top3[0]["probability"] > 0.7 else "Uncertain")
    elif task.startswith("tabular"):
        with st.form("tab_form"):
            raw = st.text_area("JSON row", value='{"feature1": 0}')
            ok = st.form_submit_button("Predict Tabular")
        if ok:
            out = requests.post(f"{api_base}/predict_tabular", params={"dataset_id": ds_id}, json=json.loads(raw), timeout=60).json()
            st.json(out)
    else:
        text = st.text_area("Text")
        if st.button("Predict NLP"):
            out = requests.post(f"{api_base}/predict_nlp", params={"dataset_id": ds_id}, json={"text": text}, timeout=60).json()
            st.json(out)


def _render_deploy_tab() -> None:
    st.subheader("Deploy production model")
    datasets = _all_datasets()
    if not datasets:
        st.info("No datasets.")
        return
    ds_id = st.selectbox("Dataset", list(datasets.keys()), key="deploy_ds")
    runs = tracker.get_runs_for_dataset(ds_id)
    if not runs:
        st.info("No runs available.")
        return
    run_id = st.selectbox("Run", [r.get("run_id") for r in runs], key="deploy_run")
    selected = next((r for r in runs if r.get("run_id") == run_id), {})
    deployer = ModelDeployer(ds_id, run_id)

    st.info(
        f"dataset={ds_id} | task_type={selected.get('task_type','image_classification')} | "
        f"val_accuracy={selected.get('best_val_accuracy', 0.0)} | "
        f"model version={run_id} | registered_at={selected.get('timestamp','')}"
    )

    tab_hf, tab_render, tab_local, tab_jenkins = st.tabs(
        ["HuggingFace Spaces", "Render", "Local Docker", "Jenkins"]
    )
    deploy_url = ""
    with tab_hf:
        hf_token = st.text_input("HF Token", type="password", key="hf_token")
        repo_name = st.text_input("Repo name", placeholder="username/my-classifier")
        if st.button("Deploy to HuggingFace Spaces"):
            with st.spinner("Deploying..."):
                deploy_url = deployer.deploy_to_huggingface(hf_token, repo_name)
                st.success(f"Live at: {deploy_url}")
                st.link_button("Open Space", deploy_url)

    with tab_render:
        rk = st.text_input("Render API Key", type="password", key="render_key")
        service = st.text_input("Service name", placeholder="autovision-api")
        if st.button("Deploy to Render"):
            with st.spinner("Deploying..."):
                deploy_url = deployer.deploy_to_render(rk, service)
                st.success(f"Live at: {deploy_url}")

    with tab_local:
        if st.button("Package for Docker"):
            deployer.package()
            st.success("deploy_package/ folder created")
            st.code(
                """docker build -t autovision-model ./deploy_package
docker run -p 8000:8000 autovision-model
# Test: curl http://localhost:8000/health"""
            )

    with tab_jenkins:
        st.info("Jenkins CI/CD is running at http://localhost:8080")
        st.markdown(
            """
    Your Jenkinsfile is configured to:
    - Run on every push to main branch
    - Lint, test, build Docker images
    - Push to DockerHub
    - Auto-deploy to Render
    
    To trigger manually: push a commit to main or 
    click Build Now in the Jenkins UI.
    """
        )
        if st.button("Trigger Jenkins Build via API"):
            r = requests.post(
                "http://localhost:8080/job/autovision/build",
                auth=("admin", st.session_state.get("jenkins_pass", "")),
                timeout=30,
            )
            if r.status_code in (200, 201):
                st.success("Build triggered")
            else:
                st.error(f"Failed: {r.status_code}")

    if deploy_url:
        history_path = REGISTRY_DIR / ds_id / "deployments.json"
        history = []
        if history_path.exists():
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append(
            {
                "platform": "auto",
                "url": deploy_url,
                "deployed_at": datetime.now().isoformat(),
                "model_version": run_id,
                "status": "success",
            }
        )
        _atomic_write_json(history_path, history)
    hist_path = REGISTRY_DIR / ds_id / "deployments.json"
    if hist_path.exists():
        st.dataframe(pd.DataFrame(json.loads(hist_path.read_text(encoding="utf-8"))), use_container_width=True)


st.title("AutoVision")
tabs = st.tabs(["Upload", "Train", "Experiments", "Registry", "Test", "Deploy"])
with tabs[0]:
    _render_upload_tab()
with tabs[1]:
    _render_train_tab()
with tabs[2]:
    _render_experiments_tab()
with tabs[3]:
    _render_registry_tab()
with tabs[4]:
    _render_test_tab()
with tabs[5]:
    _render_deploy_tab()
