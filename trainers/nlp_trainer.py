import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
from training_progress import TrainingProgressTracker

def train_nlp_model(config, dataset_path, experiment_id=None, model_name=None):
    file = [f for f in os.listdir(dataset_path) if f.endswith(".csv")][0]
    df = pd.read_csv(os.path.join(dataset_path, file))

    X = df.iloc[:, 0]
    y = df.iloc[:, 1]

    vectorizer = TfidfVectorizer(max_features=config.get("max_features", 5000))
    X_vec = vectorizer.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(X_vec, y, test_size=0.2, random_state=42)

    # Use early stopping with warm_start for logistic regression
    model = LogisticRegression(
        max_iter=config.get("max_iter", 1000),
        warm_start=True,
        random_state=42
    )
    
    # Initialize progress tracker (optional for live tracking)
    tracker = None
    if experiment_id and model_name:
        tracker = TrainingProgressTracker(
            experiment_id=experiment_id,
            model_name=model_name or config.get("model", "unknown")
        )
    
    # Monitor validation accuracy for early stopping
    best_val_acc = 0
    patience = config.get("patience", 5)
    patience_counter = 0
    
    # Incremental training with early stopping
    n_iter_max = config.get("epochs", 20)
    for epoch in range(n_iter_max):
        model.fit(X_train, y_train)
        
        # Get training and validation accuracy
        train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        
        val_pred = model.predict(X_val)
        val_acc_current = accuracy_score(y_val, val_pred)
        
        # Log progress if tracker is available
        if tracker:
            tracker.log_epoch(epoch=epoch + 1, accuracy=train_acc, val_accuracy=val_acc_current)
        
        if val_acc_current > best_val_acc:
            best_val_acc = val_acc_current
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # Mark training as complete
    if tracker:
        tracker.finish()
    
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)

    joblib.dump((model, vectorizer), "nlp_model.pkl")

    return {"val_accuracy": acc}
