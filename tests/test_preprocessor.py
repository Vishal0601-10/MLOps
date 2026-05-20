import json
from datetime import datetime

from PIL import Image

from dataset_preprocessor import DatasetPreprocessor
from dataset_uploader import get_uploader
from paths import dataset_dir


def test_image_preprocessor_flat_dataset(sample_image_dataset):
    uploader = get_uploader()
    ds = uploader.upload_dataset_folder(str(sample_image_dataset), f"t_{datetime.now().strftime('%H%M%S%f')}")
    dataset_id = ds["id"]
    root = dataset_dir(dataset_id)

    # Add corrupt and non-RGB
    (root / "a" / "corrupt.jpg").write_bytes(b"notanimage")
    pal = Image.new("P", (32, 32))
    pal.save(root / "b" / "palette.png")

    report = DatasetPreprocessor(dataset_id, "image_classification").run()
    assert report.ready_for_training
    assert (root / "train").exists()
    assert (root / "val").exists()
    assert (root / "test").exists()
    assert (root / "quarantine").exists()
    assert (root / "preprocessing_report.json").exists()

    data = json.loads((root / "preprocessing_report.json").read_text(encoding="utf-8"))
    assert data["ready_for_training"] is True
