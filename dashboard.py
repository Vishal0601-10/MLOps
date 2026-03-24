import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import json
from datetime import datetime
from experiment_tracker import get_tracker
from model_registry import get_registry
from logger import get_logger
from dataset_uploader import get_uploader
from auto_trainer import get_auto_trainer
from auto_train_pipeline import train_with_dataset
from training_progress import get_training_progress
from PIL import Image
import numpy as np
import subprocess
import threading
import requests

st.set_page_config(
    page_title="AutoVision Dashboard",
    page_icon="🤖",
    layout="wide"
)

if 'tracker' not in st.session_state:
    st.session_state.tracker = get_tracker()
if 'registry' not in st.session_state:
    st.session_state.registry = get_registry()
if 'logger' not in st.session_state:
    st.session_state.logger = get_logger()
if 'uploader' not in st.session_state:
    st.session_state.uploader = get_uploader()
if 'auto_trainer' not in st.session_state:
    st.session_state.auto_trainer = get_auto_trainer()

st.sidebar.title("AutoVision MLOps")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Upload Dataset", "Experiments", "Models", "Predictions", "System Info"]
)

if page == "Dashboard":
    st.title("🤖 AutoVision ML Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    summary = st.session_state.tracker.get_summary()
    
    with col1:
        st.metric("Total Experiments", summary.get("total_experiments", 0))
    
    with col2:
        best_exp = st.session_state.tracker.get_best_experiment()
        best_acc = best_exp.get("metrics", {}).get("val_accuracy", 0) if best_exp else 0
        st.metric("Best Accuracy", f"{best_acc:.4f}")
    
    with col3:
        task_counts = summary.get("by_task_type", {})
        st.metric("Task Types", len(task_counts))
    
    with col4:
        status_counts = summary.get("by_status", {})
        completed = status_counts.get("completed", 0)
        st.metric("Completed", completed)
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Experiments by Task Type")
        task_counts = summary.get("by_task_type", {})
        if task_counts:
            fig = px.bar(
                x=list(task_counts.keys()),
                y=list(task_counts.values()),
                title="Experiment Count by Task",
                labels={"x": "Task Type", "y": "Count"}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Experiments by Status")
        status_counts = summary.get("by_status", {})
        if status_counts:
            fig = px.pie(
                names=list(status_counts.keys()),
                values=list(status_counts.values()),
                title="Experiment Status Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Recent Experiments")
    experiments = st.session_state.tracker.get_experiment_history(limit=5)
    if experiments:
        exp_data = []
        for exp in experiments:
            exp_data.append({
                "ID": exp["id"][:8] + "...",
                "Task": exp.get("task_type", "N/A"),
                "Status": exp.get("status", "N/A"),
                "Accuracy": exp.get("metrics", {}).get("val_accuracy", 0),
                "Time": exp.get("timestamp", "N/A")[:10]
            })
        st.dataframe(pd.DataFrame(exp_data), use_container_width=True)

elif page == "Upload Dataset":
    st.title("📤 Upload & Auto-Train Dataset")
    
    st.markdown("""
    Upload your dataset and let the AI automatically:
    - Select the best model for your data
    - Train with multiple model attempts
    - Fine-tune if needed
    - Retry with different configurations
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📁 Upload Dataset Folder")
        
        dataset_name = st.text_input("Dataset Name", value="my_dataset", 
                                    help="A memorable name for your dataset")
        
        folder_path = st.text_input(
            "📂 Dataset Folder Path",
            value="",
            placeholder="e.g., C:\\Users\\Desktop\\dataset or /home/user/dataset",
            help="Full path to your dataset folder. Should contain train/ and test/ subfolders for supervised learning"
        )
        
        st.info("""
        **📁 Expected Folder Structure:**
        ```
        your_dataset/
        ├── train/
        │   ├── class1/
        │   │   ├── image1.jpg
        │   │   └── image2.jpg
        │   └── class2/
        │       └── image3.jpg
        └── test/
            ├── class1/
            └── class2/
        ```
        Supports up to 10 GB datasets. System will auto-detect train/test split.
        """)
        
        if st.button("📤 Upload & Analyze Dataset", use_container_width=True):
            if folder_path and dataset_name:
                with st.spinner("Uploading and analyzing dataset..."):
                    try:
                        dataset_info = st.session_state.uploader.upload_dataset_folder(
                            folder_path,
                            dataset_name
                        )
                        
                        st.session_state.current_dataset = dataset_info
                        st.success(f"✅ Dataset uploaded: {dataset_info['id']}")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error uploading dataset: {str(e)}")
                        st.info("Ensure the folder path is correct and accessible")
            else:
                st.warning("⚠️ Please provide both dataset name and folder path")
        
        if 'current_dataset' in st.session_state:
            dataset_info = st.session_state.current_dataset
            
            st.divider()
            st.success(f"✅ **Dataset Ready for Training**")
            
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.metric("Size (GB)", dataset_info["total_size_gb"])
                st.metric("Task Type", dataset_info["task_type"])
            with col_info2:
                structure = dataset_info["folder_structure"]
                st.metric("Has Train Split", "✅ Yes" if structure.get("has_train") else "❌ No")
                st.metric("Has Test Split", "✅ Yes" if structure.get("has_test") else "❌ No")
            
            st.divider()
            
            st.subheader("📊 Dataset Structure")
            structure = dataset_info["folder_structure"]
            
            col_struct1, col_struct2, col_struct3 = st.columns(3)
            with col_struct1:
                st.metric("Number of Classes", structure.get("num_classes", "N/A"))
            with col_struct2:
                st.metric("Images in Dataset", structure.get("num_images", "N/A"))
            with col_struct3:
                st.metric("Training Set Size", structure.get("split_info", {}).get("train", {}).get("count", "N/A"))
            
            st.divider()
            st.subheader("🚀 Train It")
            
            col_train1, col_train2 = st.columns([2, 1])
            
            with col_train1:
                if st.button("🚀 Start Training Now", use_container_width=True, key="train_now_btn"):
                    st.session_state.training_started = True
                    st.rerun()
            
            with col_train2:
                if st.button("📋 Show Models", use_container_width=True, key="show_models_btn"):
                    st.session_state.show_models = not st.session_state.get("show_models", False)
                    st.rerun()
            
            if st.session_state.get("show_models", False):
                task_type = dataset_info["task_type"]
                recommended_models = st.session_state.auto_trainer.get_recommended_models(task_type)
                
                st.markdown("### 📋 Recommended Deep Learning Models")
                st.info(f"Will systematically try {len(recommended_models)} different DL models")
                
                with st.expander("View All Recommended Models", expanded=True):
                    for idx, model_info in enumerate(recommended_models, 1):
                        st.write(f"**{idx}. {model_info['model']}** - {model_info['reason']}")

                # LLM explanation for model choices
                from llm_model_explainer import explain_model_choices
                st.markdown(f"#### Dataset: {dataset_info['name']}")
                st.json(dataset_info)
                st.markdown("#### Model Selection Rationale (LLM)")
                with st.spinner("Asking LLM for explanation..."):
                    llm_explanation = explain_model_choices(dataset_info, recommended_models)
                st.info(llm_explanation)
            
            if st.session_state.get("training_started", False):
                st.session_state.training_started = False
                dataset_id = dataset_info["id"]
                
                st.divider()
                col_progress1, col_progress2 = st.columns([3, 1])
                
                with col_progress1:
                    st.markdown("## 📊 Live Training Progress")
                
                with col_progress2:
                    if st.button("🔄", help="Refresh", use_container_width=True):
                        st.rerun()
                
                status_placeholder = st.empty()
                progress_placeholder = st.empty()
                metrics_placeholder = st.empty()
                epoch_table_placeholder = st.empty()
                curves_col1, curves_col2 = st.columns(2)
                loss_placeholder = curves_col1.empty()
                acc_placeholder = curves_col2.empty()
                
                try:
                    status_placeholder.info("⏳ Starting training pipeline...")
                    progress_placeholder.progress(5)
                    
                    results = train_with_dataset(
                        dataset_id=dataset_id,
                        auto_train_enabled=True,
                        max_retries=2
                    )
                    
                    progress_placeholder.progress(100)
                    
                    if results.get("status") == "completed":
                        status_placeholder.success(f"""
                        ## 🎉 Training Complete!
                        
                        **Best Model:** {results.get('best_model', 'N/A')}
                        **Best Accuracy:** {results.get('best_accuracy', 0):.2%}
                        **Total Attempts:** {results.get('total_attempts', 0)}
                        
                        ✅ Best model automatically registered to production.
                        📊 Check 'Experiments' page for detailed logs.
                        """)
                    else:
                        status_placeholder.warning(f"""
                        ### ⚠️ Training Status
                        {results.get('error', 'Unknown error during training')}
                        Check the Experiments page for details.
                        """)
                
                except Exception as e:
                    status_placeholder.error(f"❌ Error during training: {str(e)}")
    
    with col2:
        st.subheader("📚 Uploaded Datasets")
        
        datasets = st.session_state.uploader.list_datasets()
        
        if datasets:
            for dataset_id, info in list(datasets.items())[-5:]:
                with st.expander(f"📁 {info['name']}", expanded=False):
                    st.metric("Size (GB)", info["total_size_gb"])
                    st.metric("Task Type", info["task_type"])
                    
                    structure = info.get("folder_structure", {})
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.text(f"Train Split: {'✅' if structure.get('has_train') else '❌'}")
                        st.text(f"Test Split: {'✅' if structure.get('has_test') else '❌'}")
                    with col_b:
                        st.text(f"Classes: {structure.get('num_classes', 'N/A')}")
                        st.text(f"Images: {structure.get('num_images', 'N/A')}")
                    
                    st.caption(f"Created: {info['created_at'][:10]}")

                    use_key = f"use_{dataset_id}"
                    del_key = f"del_{dataset_id}"
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        if st.button("✅ Use for Training", key=use_key):
                            st.session_state.current_dataset = info
                            st.success(f"Selected dataset: {info['name']}")
                            st.rerun()
                    with col_btn2:
                        if st.button("🗑️ Delete", key=del_key):
                            if st.session_state.uploader.delete_dataset(dataset_id):
                                st.success(f"Deleted {info['name']}")
                                st.rerun()
        else:
            st.info("No datasets uploaded yet")
    
    st.divider()
    
    st.subheader("📋 Auto-Training Pipeline")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 📁 Folder Upload
        - Input entire dataset folders
        - Auto-detect train/test splits
        - Support up to 10 GB datasets
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 40+ DL Models
        - Pure Deep Learning only
        - Auto-selects best models
        - Unlimited model attempts
        """)
    
    with col3:
        st.markdown("""
        ### 🚀 Autonomous Training
        - Auto-retry on failures
        - Auto fine-tune underperformers
        - Zero human intervention
        """)

elif page == "Experiments":
    st.title("📊 Experiments & Live Training")
    
    st.subheader("🔴 Live Training Monitor")
    
    col_refresh1, col_refresh2 = st.columns([3, 1])
    with col_refresh2:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    
    experiments_dir = "experiments"
    active_experiments = []
    
    if os.path.exists(experiments_dir):
        for exp_id in os.listdir(experiments_dir):
            progress_file = os.path.join(experiments_dir, exp_id, "training_progress.json")
            if os.path.exists(progress_file):
                try:
                    with open(progress_file, 'r') as f:
                        progress_data = json.load(f)
                        active_experiments.append((exp_id, progress_data))
                except:
                    pass
    
    if active_experiments:
        st.success(f"✅ Found {len(active_experiments)} training session(s)")
        
        for exp_id, progress in active_experiments:
            with st.container(border=True):
                col_status1, col_status2, col_status3 = st.columns(3)
                
                with col_status1:
                    st.metric("Model", progress.get("model_name", "Unknown"))
                
                with col_status2:
                    st.metric("Status", progress.get("status", "Unknown").upper())
                
                with col_status3:
                    st.metric("Epochs", progress.get("total_epochs", 0))
                
                epochs = progress.get("epochs", [])
                if epochs:
                    epoch_data = []
                    for epoch_log in epochs:
                        epoch_data.append({
                            "Epoch": epoch_log.get("epoch", "N/A"),
                            "Loss": f"{epoch_log.get('loss', 0):.4f}",
                            "Accuracy": f"{epoch_log.get('accuracy', 0):.4f}",
                            "Val Loss": f"{epoch_log.get('val_loss', 0):.4f}",
                            "Val Accuracy": f"{epoch_log.get('val_accuracy', 0):.4f}"
                        })
                    
                    epoch_df = pd.DataFrame(epoch_data)
                    st.dataframe(epoch_df, use_container_width=True, hide_index=True)
                    
                    if len(epochs) > 1:
                        col_p1, col_p2 = st.columns(2)
                        
                        with col_p1:
                            fig_loss = go.Figure()
                            fig_loss.add_trace(go.Scatter(
                                x=[e["epoch"] for e in epochs],
                                y=[e["loss"] for e in epochs],
                                mode='lines+markers',
                                name='Loss',
                                line=dict(color='#FF6B6B')
                            ))
                            fig_loss.add_trace(go.Scatter(
                                x=[e["epoch"] for e in epochs],
                                y=[e["val_loss"] for e in epochs],
                                mode='lines+markers',
                                name='Val Loss',
                                line=dict(color='#FFA07A')
                            ))
                            fig_loss.update_layout(
                                title="Loss Over Epochs",
                                xaxis_title="Epoch",
                                yaxis_title="Loss",
                                height=350,
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig_loss, use_container_width=True)
                        
                        with col_p2:
                            fig_acc = go.Figure()
                            fig_acc.add_trace(go.Scatter(
                                x=[e["epoch"] for e in epochs],
                                y=[e["accuracy"] for e in epochs],
                                mode='lines+markers',
                                name='Accuracy',
                                line=dict(color='#4ECDC4')
                            ))
                            fig_acc.add_trace(go.Scatter(
                                x=[e["epoch"] for e in epochs],
                                y=[e["val_accuracy"] for e in epochs],
                                mode='lines+markers',
                                name='Val Accuracy',
                                line=dict(color='#45B7D1')
                            ))
                            fig_acc.update_layout(
                                title="Accuracy Over Epochs",
                                xaxis_title="Epoch",
                                yaxis_title="Accuracy",
                                height=350,
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig_acc, use_container_width=True)
    else:
        st.info("ℹ️ No active training sessions. Start training to see live logs here.")
    
    st.divider()
    
    st.subheader("📋 Training History & Analysis")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        task_filter = st.selectbox(
            "Filter by Task Type",
            ["All"] + list(st.session_state.tracker.results.get("summary", {}).get("by_task_type", {}).keys())
        )
    
    with col2:
        limit = st.slider("Show last N experiments", 1, 50, 10)
    
    with col3:
        sort_by = st.selectbox("Sort by", ["Recent", "Best Accuracy"])
    
    task_type_filter = None if task_filter == "All" else task_filter
    experiments = st.session_state.tracker.get_experiment_history(
        task_type=task_type_filter,
        limit=limit
    )
    
    if experiments:
        # Build dataset filter options from experiments' configs
        dataset_names = sorted(
            {
                exp.get("config", {}).get("dataset_name", "Unknown")
                for exp in experiments
            }
        )
        selected_dataset = st.selectbox(
            "📊 Select Dataset to Analyze",
            ["All"] + dataset_names,
        )
        
        filtered_experiments = []
        for exp in experiments:
            cfg = exp.get("config", {}) or {}
            ds_name = cfg.get("dataset_name", "Unknown")
            if selected_dataset == "All" or ds_name == selected_dataset:
                filtered_experiments.append(exp)
        
        if filtered_experiments and selected_dataset != "All":
            # Get dataset info from uploader
            all_datasets = st.session_state.uploader.list_datasets() if hasattr(st.session_state.uploader, 'list_datasets') else {}
            dataset_info = None
            
            for ds_id, ds_info in all_datasets.items():
                if ds_info.get('name') == selected_dataset:
                    dataset_info = ds_info
                    break
            
            # Display dataset header with name and details
            st.markdown(f"## 📁 Dataset: **{selected_dataset}**")
            
            if dataset_info:
                col_ds1, col_ds2, col_ds3, col_ds4 = st.columns(4)
                with col_ds1:
                    st.metric("Size (GB)", dataset_info.get("total_size_gb", "N/A"))
                with col_ds2:
                    st.metric("Classes", dataset_info.get("folder_structure", {}).get("num_classes", "N/A"))
                with col_ds3:
                    st.metric("Total Images", dataset_info.get("folder_structure", {}).get("num_images", "N/A"))
                with col_ds4:
                    st.metric("Task Type", dataset_info.get("task_type", "N/A"))
                
                st.markdown("**Dataset Details:**")
                st.json(dataset_info)
            
            st.divider()
            
            # Show all models tried for this dataset
            exp_data = []
            model_accuracies = {}
            all_models = st.session_state.auto_trainer.get_recommended_models(
                filtered_experiments[0].get("task_type", "image_classification")
            ) if filtered_experiments else []
            
            for exp in filtered_experiments:
                cfg = exp.get("config", {}) or {}
                model_name = cfg.get("model", "N/A")
                accuracy = exp.get("metrics", {}).get("val_accuracy", 0)
                model_accuracies[model_name] = accuracy
                
                exp_data.append({
                    "Experiment ID": exp["id"][:8] + "...",
                    "Model": model_name,
                    "Accuracy": f"{accuracy:.4f}",
                    "Status": exp.get("status", "N/A"),
                    "Timestamp": exp.get("timestamp", "N/A")[:10]
                })
            
            # Show training table
            st.markdown("### 📊 Training Attempts")
            df = pd.DataFrame(exp_data)
            if sort_by == "Best Accuracy" and len(df) > 0:
                df = df.sort_values("Accuracy", ascending=False)
            st.dataframe(df, use_container_width=True)
            
            # Separate tried vs not tried models
            tried_models = set(model_accuracies.keys())
            not_tried_models = [m for m in all_models if m.get('model') not in tried_models]
            
            # Show model comparison graphs
            if model_accuracies:
                st.markdown("### 📈 Model Performance Comparison")
                fig_comparison = go.Figure()
                models_list = list(model_accuracies.keys())
                accuracies_list = list(model_accuracies.values())
                
                colors = ['#2ecc71' if acc >= 0.75 else '#e74c3c' for acc in accuracies_list]
                
                fig_comparison.add_trace(go.Bar(
                    x=models_list,
                    y=accuracies_list,
                    marker=dict(color=colors),
                    text=[f"{acc:.2%}" for acc in accuracies_list],
                    textposition='auto'
                ))
                fig_comparison.update_layout(
                    title=f"Model Accuracy on {selected_dataset}",
                    xaxis_title="Model",
                    yaxis_title="Accuracy",
                    height=400,
                    showlegend=False
                )
                st.plotly_chart(fig_comparison, use_container_width=True)
            
            st.divider()
            
            # LLM explanation for model choices
            st.markdown("### 🧠 LLM Model Selection Explanation")
            
            from llm_model_explainer import explain_model_choices
            
            explanation_prompt = f"""
For dataset '{selected_dataset}' with {dataset_info.get('folder_structure', {}).get('num_classes', 'N/A')} classes 
and {dataset_info.get('folder_structure', {}).get('num_images', 'N/A')} images:

Models TRIED (and their results):
{json.dumps({m: f"{acc:.2%}" for m, acc in model_accuracies.items()}, indent=2)}

Models NOT TRIED:
{json.dumps([m.get('model') for m in not_tried_models], indent=2)}

Provide a brief analysis:
1. Why were certain models tried? Explain based on dataset characteristics.
2. Why were some models NOT chosen? What makes them unsuitable?
3. Which model performed best and why?
4. Recommendation for next steps.
"""
            
            with st.spinner("Analyzing model choices with LLM..."):
                try:
                    llm_explanation = explain_model_choices(dataset_info, all_models)
                    st.success(llm_explanation)
                except Exception as e:
                    st.warning(f"Could not get LLM explanation: {str(e)}")
            
            st.divider()
            
            # Detailed experiment view
            st.subheader("Experiment Details")
            selected_exp_id = st.selectbox(
                "Select experiment to view details",
                [e["Experiment ID"] for e in exp_data] if exp_data else []
            )
            
            if selected_exp_id:
                full_exp_id = [e["id"] for e in filtered_experiments if e["id"].startswith(selected_exp_id.split("...")[0])][0]
                selected_exp = st.session_state.tracker.export_experiment(full_exp_id)
                if selected_exp:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.json(selected_exp["config"])
                    
                    with col2:
                        st.json(selected_exp["metrics"])
        else:
            exp_data = []
            for exp in filtered_experiments:
                cfg = exp.get("config", {}) or {}
                exp_data.append({
                    "Experiment ID": exp["id"],
                    "Dataset": cfg.get("dataset_name", "Unknown"),
                    "Task Type": exp.get("task_type", "N/A"),
                    "Status": exp.get("status", "N/A"),
                    "Accuracy": exp.get("metrics", {}).get("val_accuracy", 0),
                    "Timestamp": exp.get("timestamp", "N/A"),
                    "Model": cfg.get("model", "N/A")
                })
            
            if exp_data:
                df = pd.DataFrame(exp_data)
                
                if sort_by == "Best Accuracy":
                    df = df.sort_values("Accuracy", ascending=False)
                
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No experiments match the selected filters")
    else:
        st.info("No experiments found")

elif page == "Models":
    st.title("🏆 Model Registry")
    
    models = st.session_state.registry.list_models()
    
    if models and models.get("models"):
        task_types = list(models["models"].keys())
        tabs = st.tabs(task_types + ["Model Comparison"])
        
        for idx, task_type in enumerate(task_types):
            with tabs[idx]:
                st.subheader(f"{task_type.replace('_', ' ').title()} Models")
                
                task_models = models["models"][task_type]
                versions = list(task_models.get("versions", {}).keys())
                
                if versions:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write(f"**Total Versions**: {len(versions)}")
                        st.write(f"**Latest Version**: v{task_models.get('latest', 'N/A')}")
                    
                    with col2:
                        production = task_models.get("production", "None")
                        st.write(f"**Production Model**: {production}")
                    
                    st.write("**Version History**")
                    version_data = []
                    for version in versions:
                        v_info = task_models["versions"][version]
                        version_data.append({
                            "Version": version,
                            "Accuracy": v_info.get("metrics", {}).get("val_accuracy", 0),
                            "Registered": v_info.get("registered_at", "N/A")[:10],
                            "Experiment": v_info.get("experiment_id", "N/A")[:8] + "..."
                        })
                    
                    st.dataframe(pd.DataFrame(version_data), use_container_width=True)
        
        with tabs[-1]:
            st.subheader("Model Comparison")
            comp_data = []
            for task_type, task_info in models["models"].items():
                for version, v_info in task_info.get("versions", {}).items():
                    comp_data.append({
                        "Task Type": task_type,
                        "Version": version,
                        "Accuracy": v_info.get("metrics", {}).get("val_accuracy", 0)
                    })
            
            if comp_data:
                comp_df = pd.DataFrame(comp_data)
                fig = px.bar(
                    comp_df,
                    x="Version",
                    y="Accuracy",
                    color="Task Type",
                    title="Model Performance Comparison"
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No registered models found")

elif page == "Predictions":
    st.title("🔮 Test Predictions")
    
    prediction_type = st.selectbox(
        "Select prediction type",
        ["Image Classification", "Tabular", "Text", "Object Detection"]
    )
    
    if prediction_type == "Image Classification":
        st.subheader("Image Classification")

        api_url = st.text_input(
            "FastAPI URL",
            value="http://127.0.0.1:8000/predict_image",
            help="Running FastAPI endpoint for image prediction",
        )
        
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "gif"]
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("Make Prediction"):
                if not api_url:
                    st.error("Please provide the FastAPI prediction URL.")
                else:
                    try:
                        files = {
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type or "image/jpeg",
                            )
                        }
                        resp = requests.post(api_url, files=files, timeout=60)
                        if resp.status_code != 200:
                            st.error(f"API error ({resp.status_code}): {resp.text}")
                        else:
                            result = resp.json()
                            st.success(
                                f"Prediction: {result.get('prediction_label', 'N/A')} "
                                f"(confidence {result.get('confidence', 0):.4f})"
                            )
                            with st.expander("Raw prediction details"):
                                st.json(result)
                    except Exception as e:
                        st.error(f"Failed to call prediction API: {e}")
    
    elif prediction_type == "Tabular":
        st.subheader("Tabular Data Prediction")
        st.write("Upload CSV or enter data manually")
        st.info("Prediction endpoint: POST /predict_tabular")
    
    elif prediction_type == "Text":
        st.subheader("Text Classification")
        text_input = st.text_area("Enter text to classify")
        if st.button("Predict"):
            st.info("Prediction endpoint: POST /predict_text")
    
    elif prediction_type == "Object Detection":
        st.subheader("Object Detection")
        uploaded_file = st.file_uploader(
            "Upload an image for detection",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            st.info("Prediction endpoint: POST /predict_objects")

elif page == "System Info":
    st.title("⚙️ System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Experiment Summary")
        summary = st.session_state.tracker.get_summary()
        
        summary_text = f"""
        - **Total Experiments**: {summary.get('total_experiments', 0)}
        - **Best Accuracy**: {summary.get('best_accuracy', 0):.4f}
        - **Best Model ID**: {summary.get('best_experiment_id', 'N/A')[:8]}...
        
        **By Task Type**:
        """
        for task, count in summary.get("by_task_type", {}).items():
            summary_text += f"\n- {task}: {count}"
        
        st.write(summary_text)
    
    with col2:
        st.subheader("Registry Status")
        models = st.session_state.registry.list_models()
        
        if not models or not models.get("models"):
            st.info("No models registered yet. Run training to register models.")
        else:
            registry_text = "**Registered Models**:\n"
            for task_type, info in models["models"].items():
                versions = len(info.get("versions", {}))
                latest = info.get("latest", "N/A")
                registry_text += f"\n- {task_type}: {versions} versions (v{latest})"
            
            st.write(registry_text)
    
    st.divider()
    
    st.subheader("System Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Refresh Data"):
            st.session_state.tracker = get_tracker()
            st.session_state.registry = get_registry()
            st.success("Data refreshed!")
            st.rerun()
    
    with col2:
        if st.button("📁 View Logs"):
            if os.path.exists("logs"):
                log_files = os.listdir("logs")
                st.write("**Available Logs**:")
                for log_file in log_files[:10]:
                    st.write(f"- {log_file}")
    
    with col3:
        if st.button("🎯 Start Training"):
            st.info("Run `python main.py` or `python train_pipeline.py` to start training")
    
    st.divider()
    
    st.subheader("Project Structure")
    
    if st.checkbox("Show directory tree"):
        key_dirs = {
            "🗂️ Experiments": "experiments",
            "📦 Registry": "registry",
            "📝 Logs": "logs",
            "🎯 Dataset": "dataset"
        }
        
        for label, directory in key_dirs.items():
            if os.path.exists(directory):
                files = os.listdir(directory)[:5]
                st.write(f"**{label}**: {len(os.listdir(directory))} items")
                with st.expander(f"View {label}"):
                    for file in files:
                        st.write(f"- {file}")

st.divider()
st.markdown(
    """
    <div style='text-align: center'>
        <p>🤖 <strong>AutoVision MLOps Platform</strong> | Autonomous ML Pipeline</p>
        <p>Last updated: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
    </div>
    """,
    unsafe_allow_html=True
)
