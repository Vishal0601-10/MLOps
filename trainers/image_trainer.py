import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
from training_progress import TrainingProgressCallback

def train_image_model(config, dataset_path, experiment_id=None, model_name=None):
    img_size = (224, 224)
    batch_size = config.get("batch_size", 32)

    # Load datasets
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )

    # Save class info BEFORE mapping
    class_names = train_ds.class_names
    num_classes = len(class_names)

    # Preprocess
    train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
    val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

    # Choose backbone
    if config.get("model") == "EfficientNetB0":
        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
    else:
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )

    base_model.trainable = False

    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.get("learning_rate", 0.0001)
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Early stopping callback
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=config.get("patience", 5),
        restore_best_weights=True,
        verbose=1
    )
    
    # Progress callback (optional for live tracking)
    callbacks = [early_stopping]
    if experiment_id and model_name:
        progress_callback = TrainingProgressCallback(
            experiment_id=experiment_id,
            model_name=model_name or config.get("model", "unknown")
        )
        callbacks.append(progress_callback)
    
    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.get("epochs", 10),
        callbacks=callbacks
    )

    val_acc = history.history["val_accuracy"][-1]

    # Save model
    model.save("model.h5")

    return {"val_accuracy": float(val_acc)}
