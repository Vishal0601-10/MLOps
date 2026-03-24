import os
import pandas as pd

def detect_task(dataset_path):

    for file in os.listdir(dataset_path):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(dataset_path, file))

            numeric_cols = df.select_dtypes(include=['int64','float64']).columns

            if len(numeric_cols) > len(df.columns) / 2:
                return "tabular"
            else:
                return "nlp"

    subfolders = [f for f in os.listdir(dataset_path)
                  if os.path.isdir(os.path.join(dataset_path, f))]

    if len(subfolders) > 1:
        return "image_classification"

    return "object_detection"
