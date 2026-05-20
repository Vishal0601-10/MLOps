import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import tensorflow as tf
from tensorflow.keras import layers, models

from logger import get_logger
from training_progress import TrainingProgressCallback
from paths import run_dir

logger = get_logger()


MODEL_REGISTRY = {
    "mobilenetv2": tf.keras.applications.MobileNetV2,
    "mobilenetv3small": tf.keras.applications.MobileNetV3Small,
    "mobilenetv3large": tf.keras.applications.MobileNetV3Large,
    "efficientnetb0": tf.keras.applications.EfficientNetB0,
    "efficientnetb1": tf.keras.applications.EfficientNetB1,
    "efficientnetb2": tf.keras.applications.EfficientNetB2,
    "efficientnetb3": tf.keras.applications.EfficientNetB3,
    "efficientnetv2s": tf.keras.applications.EfficientNetV2S,
    "efficientnetv2m": tf.keras.applications.EfficientNetV2M,
    "resnet50": tf.keras.applications.ResNet50,
    "resnet101": tf.keras.applications.ResNet101,
    "vgg16": tf.keras.applications.VGG16,
    "inceptionv3": tf.keras.applications.InceptionV3,
    "xception": tf.keras.applications.Xception,
    "densenet121": tf.keras.applications.DenseNet121,
    "nasnetmobile": tf.keras.applications.NASNetMobile,
    "convnexttiny": tf.keras.applications.ConvNeXtTiny,
    "convnextsmall": tf.keras.applications.ConvNeXtSmall,
}


def _normalize_model_name(name: str) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def _build_backbone(model_name: str):
    key = _normalize_model_name(model_name)
    backbone_cls = MODEL_REGISTRY.get(key)
    if backbone_cls is None:
        logger.warning(f"Unknown model {model_name}, falling back to MobileNetV2")
        backbone_cls = tf.keras.applications.MobileNetV2

    return backbone_cls(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )


def _parse_image_size(config: Dict[str, Any]) -> tuple[int, int]:
    v = config.get("input_shape") or config.get("image_size") or config.get("input_size") or 224
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return int(v[0]), int(v[1])
    return int(v), int(v)


def _load_image_datasets(dataset_path: str, batch_size: int, image_size: tuple[int, int]):
    path = Path(dataset_path)
    train_path = path / "train"
    val_path = path / "val"
    if train_path.exists() and val_path.exists():
        train_ds = tf.keras.utils.image_dataset_from_directory(
            str(train_path),
            seed=123,
            image_size=image_size,
            batch_size=batch_size,
            label_mode='categorical',
        ).prefetch(tf.data.AUTOTUNE)
        val_ds = tf.keras.utils.image_dataset_from_directory(
            str(val_path),
            seed=123,
            image_size=image_size,
            batch_size=batch_size,
            label_mode='categorical',
        ).prefetch(tf.data.AUTOTUNE)
        return train_ds, val_ds

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='categorical',
    ).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='categorical',
    ).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


class _ValAccuracyCapture(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.best = 0.0

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        v = float(logs.get("val_accuracy", 0.0) or 0.0)
        if v > self.best:
            self.best = v


def train_image_model(
    config: Dict[str, Any],
    dataset_path: str,
    dataset_id: Optional[str] = None,
    experiment_id: Optional[str] = None,
    model_name: Optional[str] = None,
    extra_callbacks: Optional[List[tf.keras.callbacks.Callback]] = None,
    output_model_path: str = "model.h5",
    class_names_path: Optional[str] = None,
) -> Dict[str, Any]:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    batch_size = int(config.get("batch_size", 32))
    image_size = _parse_image_size(config)
    train_ds, val_ds = _load_image_datasets(dataset_path, batch_size, image_size=image_size)

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)

    # Keep preprocessing generic to support all backbones consistently.
    train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))

    base_model = _build_backbone(model_name or config.get("model", "MobileNetV2"))
    base_model.trainable = False

    head: list[Any] = [
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(float(config.get("dropout", 0.2))),
    ]
    if num_classes == 2:
        head.append(layers.Dense(1, activation="sigmoid"))
    else:
        head.append(layers.Dense(num_classes, activation="softmax"))
    model = models.Sequential(head)

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=float(config.get("learning_rate", 1e-4)),
        clipnorm=float(config.get("gradient_clipnorm", 0.0)) or None,
    )
    if num_classes == 2:
        loss = "binary_crossentropy"
        metrics = ["accuracy"]
    else:
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=int(config.get("patience", 5)),
        restore_best_weights=True,
        verbose=1,
    )
    capture = _ValAccuracyCapture()
    callbacks: List[tf.keras.callbacks.Callback] = [early_stopping, capture]
    if dataset_id and experiment_id:
        progress_path = run_dir(dataset_id, experiment_id) / "training_progress.json"
        callbacks.append(
            TrainingProgressCallback(
                experiment_id=experiment_id,
                model_name=model_name or config.get("model", "unknown"),
                log_file=str(progress_path),
            )
        )
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(config.get("epochs", 10)),
        callbacks=callbacks,
        verbose=1,
    )

    # Requirement: use logs.get('val_accuracy', 0.0) (handled by _ValAccuracyCapture)
    val_acc = float(getattr(capture, "best", 0.0) or 0.0)
    try:
        model.save(output_model_path)
    except Exception as e:
        logger.error(f"Failed to save model to {output_model_path}: {e}")
        raise

    if class_names_path:
        try:
            p = Path(class_names_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
            tmp.rename(p)
        except Exception as e:
            logger.error(f"Failed to persist class names to {class_names_path}: {e}")
            raise

    return {"val_accuracy": val_acc, "class_names": class_names}
