import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from training_progress import TrainingProgressTracker

def train_tabular_model(config, dataset_path, experiment_id=None, model_name=None):
    file = [f for f in os.listdir(dataset_path) if f.endswith(".csv")][0]
    df = pd.read_csv(os.path.join(dataset_path, file))

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(
        n_estimators=config.get("n_estimators", 100),
        max_depth=config.get("max_depth", None),
        random_state=42,
        n_jobs=-1
    )

    # Use warm_start to implement early stopping pattern
    warm_start_model = RandomForestClassifier(
        max_depth=config.get("max_depth", None),
        random_state=42,
        n_jobs=-1,
        warm_start=True
    )
    
    # Initialize progress tracker (optional for live tracking)
    tracker = None
    if experiment_id and model_name:
        tracker = TrainingProgressTracker(
            experiment_id=experiment_id,
            model_name=model_name or config.get("model", "unknown")
        )
    
    # Early stopping with incremental training
    best_val_acc = 0
    patience = config.get("patience", 5)
    patience_counter = 0
    n_estimators_per_step = 10
    
    for iteration in range(1, config.get("n_estimators", 100) // n_estimators_per_step + 1):
        warm_start_model.n_estimators = iteration * n_estimators_per_step
        warm_start_model.fit(X_train, y_train)
        
        val_preds = warm_start_model.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        
        # Log progress if tracker is available
        if tracker:
            train_preds = warm_start_model.predict(X_train)
            train_acc = accuracy_score(y_train, train_preds)
            tracker.log_epoch(epoch=iteration, accuracy=train_acc, val_accuracy=val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            model = warm_start_model  # Keep best model
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # Mark training as complete
    if tracker:
        tracker.finish()
    
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)

    joblib.dump(model, "model.pkl")

    return {"val_accuracy": acc}
