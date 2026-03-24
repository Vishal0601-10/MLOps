"""
LLM Model Explainer: Explains why a model was chosen or not for a dataset.
"""

import openai
import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """
You are an expert AutoML system. Given a dataset description and a list of deep learning models (with reasons for each), explain:
- Why each model is a good fit or not for the dataset
- Which models are NOT recommended and why
- Which model(s) are best and why
- Use clear, concise, technical language
"""

def explain_model_choices(dataset_info, model_list):
    """
    dataset_info: dict with keys like 'name', 'task_type', 'folder_structure', etc.
    model_list: list of dicts, each with 'model' and 'reason'
    Returns: explanation string
    """
    if isinstance(dataset_info, dict) and dataset_info.get('name'):
        dataset_desc = f"""
**Dataset:** {dataset_info.get('name', 'N/A')}
**Task Type:** {dataset_info.get('task_type', 'N/A')}
**Number of Classes:** {dataset_info.get('folder_structure', {}).get('num_classes', 'N/A')}
**Total Images:** {dataset_info.get('folder_structure', {}).get('num_images', 'N/A')}
**Dataset Size:** {dataset_info.get('total_size_gb', 'N/A')} GB
**Train/Test Split:** Train: {dataset_info.get('folder_structure', {}).get('split_info', {}).get('train', {}).get('count', 'N/A')}, Test: {dataset_info.get('folder_structure', {}).get('split_info', {}).get('test', {}).get('count', 'N/A')}
"""
    else:
        dataset_desc = "Dataset details unavailable."
    
    model_desc = "\n".join([f"- **{m.get('model', 'Unknown')}**: {m.get('reason', 'No reason provided')}" for m in model_list])
    
    prompt = f"""{dataset_desc}

**Available Models:**
{model_desc}

Provide a concise analysis:
1. **Why these models are good for this dataset** - Based on dataset characteristics
2. **Why some models might NOT be ideal** - What dataset properties make them unsuitable
3. **Best model recommendation** - Which model is likely best and why
4. **Key insights** - Dataset characteristics that influenced the model selection
"""
    
    if not OPENAI_API_KEY:
        # Fallback: Local analysis without LLM
        return fallback_model_explanation(dataset_info, model_list)
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.3
        )
        return response.choices[0].message['content'].strip()
    except Exception as e:
        return fallback_model_explanation(dataset_info, model_list, error=str(e))


def fallback_model_explanation(dataset_info, model_list, error=None):
    """Provide model selection explanation without LLM"""
    
    num_classes = dataset_info.get('folder_structure', {}).get('num_classes', 1)
    num_images = dataset_info.get('folder_structure', {}).get('num_images', 0)
    dataset_size_gb = dataset_info.get('total_size_gb', 0)
    task_type = dataset_info.get('task_type', 'unknown')
    
    explanation = f"""
### 🤖 Model Selection Analysis (Local Analysis)
{f"*Note: {error}*" if error else ""}

**Dataset Characteristics:**
- Task: {task_type}
- Classes: {num_classes}
- Images: {num_images:,}
- Size: {dataset_size_gb} GB

**Model Recommendations:**

"""
    
    # Local heuristics for model selection
    if num_images < 1000:
        explanation += "📌 **For Small Datasets (<1000 images):**\n"
        explanation += "- **MobileNet variants** (MobileNetV2, V3): Fast, lightweight, good for small data\n"
        explanation += "- **EfficientNet (B0-B2)**: Excellent for small datasets with data efficiency\n"
        explanation += "- ❌ **Avoid**: Large models like ResNet101, VGG19 (risk of overfitting)\n\n"
    elif num_images < 10000:
        explanation += "📌 **For Medium Datasets (1000-10000 images):**\n"
        explanation += "- **EfficientNet (B1-B2)**: Balanced accuracy and training time\n"
        explanation += "- **MobileNet variants**: Still good for speed\n"
        explanation += "- **ResNet50**: Deep learning with skip connections\n"
        explanation += "- ❌ **Avoid**: Over-parameterized models that may overfit\n\n"
    else:
        explanation += "📌 **For Large Datasets (>10000 images):**\n"
        explanation += "- **ResNet50/101**: Can leverage large data effectively\n"
        explanation += "- **DenseNet121/169**: Dense connections for feature reuse\n"
        explanation += "- **InceptionV3**: Multi-scale feature extraction\n"
        explanation += "- **NASNetLarge**: Best accuracy with large computational budget\n\n"
    
    if num_classes <= 3:
        explanation += "📌 **For Few Classes (≤3):**\n"
        explanation += "- Simpler models often work well\n"
        explanation += "- MobileNet or EfficientNet recommended\n\n"
    elif num_classes > 10:
        explanation += f"📌 **For Many Classes ({num_classes}):**\n"
        explanation += "- Need deeper models with more capacity\n"
        explanation += "- ResNet, DenseNet better for capturing class diversity\n\n"
    
    explanation += f"**Models to Try** (in recommended order):\n"
    for idx, model in enumerate(model_list[:5], 1):
        explanation += f"{idx}. **{model.get('model', 'Unknown')}** - {model.get('reason', 'N/A')}\n"
    
    if len(model_list) > 5:
        explanation += f"\n...and {len(model_list) - 5} more models available.\n"
    
    explanation += f"\n✅ **Recommendation**: Start with smaller models (MobileNet/EfficientNet) for quick validation, then try larger models if accuracy needs improvement."
    
    return explanation

