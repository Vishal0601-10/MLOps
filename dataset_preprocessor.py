import json
import random
import re
import shutil
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from logger import get_logger
from paths import atomic_write_json, dataset_dir, dataset_manifest_path
from models import PreprocessingError


@dataclass
class PreprocessingReport:
    dataset_id: str = ""
    task_type: str = ""
    issues_found: List[str] = field(default_factory=list)
    fixes_applied: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ready_for_training: bool = True
    blocking_reason: str | None = None
    stats: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0


class DatasetPreprocessor:
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}
    VALID_IMAGE_EXTS = IMAGE_EXTS
    SYSTEM_JUNK_DELETE = {".ds_store", "thumbs.db", ".gitkeep"}
    SYSTEM_JUNK_DIRS_DELETE = {"__macosx"}
    TARGET_PRIORITY = [
        "label",
        "target",
        "class",
        "y",
        "output",
        "result",
        "Category",
        "Label",
        "Target",
    ]

    def __init__(self, dataset_id: str, task_type: str):
        self.dataset_id = dataset_id
        self.task_type = (task_type or "").strip().lower()
        self.root = dataset_dir(dataset_id)
        self.quarantine = self.root / "quarantine"
        self.quarantine.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("preprocessor", dataset_id=dataset_id)
        self.report = PreprocessingReport(dataset_id=dataset_id, task_type=self.task_type)

        # Reasonable default: set deterministic seed for split reproducibility.
        random.seed(42)
        np.random.seed(42)

    def run(self) -> PreprocessingReport:
        started = time.time()
        try:
            if "image_classification" in self.task_type:
                self._process_image_classification()
            elif "object_detection" in self.task_type:
                self._process_object_detection()
            elif "tabular" in self.task_type:
                self._process_tabular()
            elif "nlp" in self.task_type or "text" in self.task_type:
                self._process_nlp()
            elif "segmentation" in self.task_type:
                self._process_segmentation()
            else:
                self.report.ready_for_training = False
                self.report.blocking_reason = f"Unsupported task type: {self.task_type}"
                self.report.issues_found.append(self.report.blocking_reason)
        except Exception as e:
            self.report.ready_for_training = False
            self.report.blocking_reason = f"Preprocessing failed: {e}"
            self.report.issues_found.append(self.report.blocking_reason)
            self.logger.error(self.report.blocking_reason, exc_info=True)

        self.report.duration_seconds = float(time.time() - started)
        self._write_report()
        self._update_manifest()
        return self.report

    # -------------------- core helpers --------------------
    def _ensure_quarantine(self, category: str) -> Path:
        q = self.root / "quarantine" / category
        q.mkdir(parents=True, exist_ok=True)
        return q

    def _move_to_quarantine_root(self, path: Path, category: str) -> None:
        q = self._ensure_quarantine(category)
        dst = q / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(path), str(dst))
        except Exception as e:
            self.logger.error(f"Failed moving to quarantine ({category}) {path}: {e}")
            raise

    def _atomic_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.rename(path)

    # -------------------- shared helpers --------------------
    def _write_report(self) -> None:
        report_path = self.root / "preprocessing_report.json"
        atomic_write_json(report_path, self.report)

    def _update_manifest(self) -> None:
        manifest_path = dataset_manifest_path()
        if not manifest_path.exists():
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as e:
            self.logger.error(f"Failed to read dataset manifest for update: {e}")
            return
        datasets = data.get("datasets", {})
        if self.dataset_id in datasets:
            datasets[self.dataset_id]["preprocessed"] = True
            datasets[self.dataset_id]["preprocessing_issues"] = self.report.issues_found
            datasets[self.dataset_id]["preprocessing_fixes"] = self.report.fixes_applied
            datasets[self.dataset_id]["preprocessing_warnings"] = self.report.warnings
            datasets[self.dataset_id]["ready_for_training"] = self.report.ready_for_training
            if not self.report.ready_for_training:
                datasets[self.dataset_id]["preprocessing_blocking_reason"] = (
                    self.report.blocking_reason
                )
        atomic_write_json(manifest_path, data)

    def _image_files(self, folder: Path) -> List[Path]:
        return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS]

    def _move_to_quarantine(self, path: Path, reason: str, category: str = "unknown") -> None:
        self._move_to_quarantine_root(path, category=category)
        self.report.fixes_applied.append(f"Moved to quarantine/{category}: {path.name} ({reason})")

    # -------------------- image classification --------------------
    def _detect_split_dirs(self) -> Dict[str, Optional[Path]]:
        found = {"train": None, "val": None, "test": None}
        for child in self.root.iterdir():
            if not child.is_dir():
                continue
            low = child.name.lower()
            if low in {"train", "training"}:
                found["train"] = child
            elif low in {"val", "validation"}:
                found["val"] = child
            elif low in {"test", "testing"}:
                found["test"] = child
        return found

    def _process_image_classification(self) -> None:
        # Step 1: Count all images and check size limits
        all_images = self._image_files(self.root)
        img_count = len(all_images)
        if img_count > 100_000:
            raise PreprocessingError(
                "Dataset exceeds 100k images. Subsample first."
            )
        if img_count > 10_000:
            self.report.warnings.append("Large dataset (>10k images). Streaming will be used.")

        split_dirs = self._detect_split_dirs()
        if not split_dirs["train"]:
            # No existing split - create one automatically
            self._split_flat_image_classification_70_15_15()
            split_dirs = self._detect_split_dirs()
            if not split_dirs["train"]:
                raise PreprocessingError("Unable to create train/val/test split")

        self._cleanup_non_images_and_junk(split_dirs, task="image_classification")
        self._quarantine_corrupt_images(split_dirs)
        self._convert_non_rgb_in_place(split_dirs)
        self._check_resolution_variance(split_dirs)
        self._rebalance_with_augmentations(split_dirs)
        self.report.stats["splits"] = {k: (str(v) if v else None) for k, v in split_dirs.items()}
        self.report.stats["image_counts"] = self._count_images_by_split(split_dirs)
        self.report.ready_for_training = True

    def _split_flat_image_classification_70_15_15(self) -> None:
        """
        Flat folder detection:
        - expects class folders directly under dataset root
        - moves files (no copy) into train/val/test with 70/15/15 stratified split
        """
        class_dirs = [
            d
            for d in self.root.iterdir()
            if d.is_dir() and d.name.lower() not in {"quarantine", *self.SYSTEM_JUNK_DIRS_DELETE}
        ]
        if len(class_dirs) < 2:
            raise PreprocessingError("No class folders found for image classification")

        files: list[Path] = []
        labels: list[str] = []
        for cd in class_dirs:
            for p in cd.rglob("*"):
                if p.is_file():
                    files.append(p)
                    labels.append(cd.name)

        if not files:
            raise PreprocessingError("No files found in class folders")

        # Keep only image-like files in the split; non-image cleanup is handled after move.
        img_mask = [p.suffix.lower() in self.VALID_IMAGE_EXTS for p in files]
        img_files = [p for p, ok in zip(files, img_mask) if ok]
        img_labels = [l for l, ok in zip(labels, img_mask) if ok]
        if not img_files:
            raise PreprocessingError("No images found in class folders")

        train_files, tmp_files, train_y, tmp_y = train_test_split(
            img_files,
            img_labels,
            test_size=0.30,
            random_state=42,
            stratify=img_labels,
        )
        val_files, test_files, _, _ = train_test_split(
            tmp_files,
            tmp_y,
            test_size=0.50,
            random_state=42,
            stratify=tmp_y,
        )

        for split, subset in [("train", train_files), ("val", val_files), ("test", test_files)]:
            for src in subset:
                cls = src.parent.name
                dst = self.root / split / cls / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))

        # Remove original class dirs if empty
        for cd in class_dirs:
            shutil.rmtree(cd, ignore_errors=True)

        self.report.fixes_applied.append("Auto-split flat image dataset into train/val/test (70/15/15 stratified)")

    def _cleanup_non_images_and_junk(self, split_dirs: Dict[str, Optional[Path]], task: str) -> None:
        unknown_q = self._ensure_quarantine("unknown")
        for split in ("train", "val", "test"):
            sdir = split_dirs.get(split)
            if not sdir or not sdir.exists():
                continue

            for p in list(sdir.rglob("*")):
                if p.is_dir() and p.name.lower() in self.SYSTEM_JUNK_DIRS_DELETE:
                    shutil.rmtree(p, ignore_errors=True)
                    self.report.fixes_applied.append(f"Deleted system junk dir: {p.name}")
                    continue

                if not p.is_file():
                    continue

                if p.name.lower() in self.SYSTEM_JUNK_DELETE:
                    p.unlink(missing_ok=True)
                    self.report.fixes_applied.append(f"Deleted system junk file: {p.name}")
                    continue

                if p.suffix.lower() not in self.VALID_IMAGE_EXTS:
                    # Unknown files are moved (not deleted) to avoid data loss.
                    shutil.move(str(p), str(unknown_q / p.name))
                    self.report.fixes_applied.append(f"Moved unknown file to quarantine/unknown: {p.name}")

    def _quarantine_corrupt_images(self, split_dirs: Dict[str, Optional[Path]]) -> None:
        corrupt_q = self._ensure_quarantine("corrupt")
        for split in ("train", "val", "test"):
            sdir = split_dirs.get(split)
            if not sdir or not sdir.exists():
                continue
            for p in list(self._image_files(sdir)):
                try:
                    with Image.open(p) as img:
                        img.verify()
                except (OSError, SyntaxError, UnidentifiedImageError):
                    shutil.move(str(p), str(corrupt_q / p.name))
                    self.report.fixes_applied.append(f"Moved corrupt image to quarantine/corrupt: {p.name}")

    def _convert_non_rgb_in_place(self, split_dirs: Dict[str, Optional[Path]]) -> None:
        for split in ("train", "val", "test"):
            sdir = split_dirs.get(split)
            if not sdir or not sdir.exists():
                continue
            for p in list(self._image_files(sdir)):
                try:
                    with Image.open(p) as img:
                        if img.mode != "RGB":
                            rgb = img.convert("RGB")
                            rgb.save(p)
                            self.report.fixes_applied.append(f"Converted image to RGB: {p.name}")
                except Exception as e:
                    self.logger.warning(f"Skipping RGB conversion for {p}: {e}")

    def _count_images_by_split(self, split_dirs: Dict[str, Optional[Path]]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for split in ("train", "val", "test"):
            sdir = split_dirs.get(split)
            out[split] = len(self._image_files(sdir)) if sdir and sdir.exists() else 0
        return out

    def _check_resolution_variance(self, split_dirs: Dict[str, Optional[Path]]) -> None:
        all_imgs: list[Path] = []
        for split in ("train", "val", "test"):
            sdir = split_dirs.get(split)
            if sdir and sdir.exists():
                all_imgs.extend(self._image_files(sdir))

        sizes: list[tuple[int, int]] = []
        for p in all_imgs:
            try:
                with Image.open(p) as img:
                    sizes.append(img.size)
            except Exception:
                continue
        if not sizes:
            return
        widths = np.array([w for w, _ in sizes], dtype=float)
        heights = np.array([h for _, h in sizes], dtype=float)
        self.report.stats["resolution_mean"] = [float(np.mean(widths)), float(np.mean(heights))]
        self.report.stats["resolution_std"] = [float(np.std(widths)), float(np.std(heights))]
        if float(np.std(widths)) > 200 or float(np.std(heights)) > 200:
            self.report.warnings.append("Resolution variance std > 200px; trainer will resize during training")

    def _rebalance_with_augmentations(self, split_dirs: Dict[str, Optional[Path]]) -> None:
        train_dir = split_dirs.get("train")
        if not train_dir or not train_dir.exists():
            return

        class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
        class_counts = {d.name: len(self._image_files(d)) for d in class_dirs}
        nonzero = [v for v in class_counts.values() if v > 0]
        if len(nonzero) < 2:
            return

        major = max(nonzero)
        minor = min(nonzero)
        if minor <= 0:
            raise PreprocessingError("At least one class has 0 images in train split")

        ratio = major / minor
        self.report.stats["class_counts_train"] = dict(class_counts)
        self.report.stats["imbalance_ratio_train"] = float(ratio)
        if ratio <= 3.0:
            return

        aug = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.7),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.GaussianBlur(blur_limit=3, p=0.3),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
            ]
        )

        # Generate augmented images for minority classes until reaching:
        # min(majority_count * 0.5, original_minority * 3)
        for cdir in class_dirs:
            cls = cdir.name
            originals = self._image_files(cdir)
            orig_count = len(originals)
            if orig_count <= 0:
                continue

            target = int(min(major * 0.5, orig_count * 3))
            if orig_count >= target:
                continue

            need = target - orig_count
            produced = 0
            for i in range(need):
                src = originals[i % orig_count]
                try:
                    with Image.open(src) as img:
                        arr = np.array(img.convert("RGB"))
                    transformed = aug(image=arr)["image"]
                    out_name = f"aug_{i}_{src.name}".rsplit(".", 1)[0] + ".jpg"
                    out_path = cdir / out_name
                    Image.fromarray(transformed).save(out_path, format="JPEG", quality=95)
                    produced += 1
                except Exception as e:
                    self.logger.warning(f"Augmentation failed for {src}: {e}")
                    continue
            if produced:
                self.report.fixes_applied.append(f"Augmented class '{cls}' with {produced} images to reduce imbalance")

    # -------------------- object detection --------------------
    def _process_object_detection(self) -> None:
        original = self._detect_detection_annotation_format()
        atomic_write_json(self.root / "annotation_format.json", {"original": original, "canonical": "yolo"})

        # Ensure canonical structure if split does not exist
        if not (self.root / "train").exists():
            self._autosplit_detection_70_15_15()

        # Convert / validate labels into YOLO under each split
        for split in ("train", "val", "test"):
            images_dir = self.root / split / "images"
            labels_dir = self.root / split / "labels"
            if not images_dir.exists():
                continue
            labels_dir.mkdir(parents=True, exist_ok=True)
            for img in self._image_files(images_dir):
                w, h = self._safe_image_size(img)
                if not w or not h:
                    self._move_to_quarantine(img, "unreadable image", category="corrupt")
                    continue
                out_txt = labels_dir / f"{img.stem}.txt"
                if original == "yolo":
                    # Validate existing label file (either alongside or in labels/)
                    candidate = (self.root / "labels" / f"{img.stem}.txt")
                    if not candidate.exists():
                        candidate = img.with_suffix(".txt")
                    if not candidate.exists():
                        self._move_to_quarantine(img, "missing label", category="unannotated")
                        continue
                    lines, changed = self._validate_yolo_file(candidate)
                    self._atomic_text(out_txt, "\n".join(lines))
                    if changed:
                        self.report.fixes_applied.append(f"Corrected YOLO labels for {candidate.name}")
                elif original == "voc":
                    lines = self._voc_xml_to_yolo_lines(img, w, h)
                    if lines is None:
                        self._move_to_quarantine(img, "missing VOC xml", category="unannotated")
                        continue
                    self._atomic_text(out_txt, "\n".join(lines))
                elif original == "coco":
                    lines = self._coco_to_yolo_lines(img, w, h)
                    if lines is None:
                        self._move_to_quarantine(img, "missing COCO annotation", category="unannotated")
                        continue
                    self._atomic_text(out_txt, "\n".join(lines))
                elif original == "csv":
                    lines = self._csv_to_yolo_lines(img, w, h)
                    if lines is None:
                        self._move_to_quarantine(img, "missing CSV annotation", category="unannotated")
                        continue
                    self._atomic_text(out_txt, "\n".join(lines))
                else:
                    raise PreprocessingError("Unknown detection annotation format")

        # Write dataset.yaml (YOLO style)
        names = sorted(self._infer_detection_class_names())
        yaml_text = (
            f"train: data/train/images\n"
            f"val: data/val/images\n"
            f"nc: {len(names)}\n"
            f"names: {json.dumps(names)}\n"
        )
        self._atomic_text(self.root / "dataset.yaml", yaml_text)
        self.report.fixes_applied.append("Wrote YOLO dataset.yaml")
        self.report.ready_for_training = True

    def _detect_detection_annotation_format(self) -> str:
        if (self.root / "labels").exists() and list((self.root / "labels").glob("*.txt")):
            return "yolo"
        if (self.root / "annotations").exists() and list((self.root / "annotations").glob("*.xml")):
            return "voc"
        if list(self.root.glob("*.xml")) or list(self.root.rglob("annotations/*.xml")):
            return "voc"
        for jp in self.root.rglob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "annotations" in data:
                    return "coco"
            except Exception:
                continue
        for cp in self.root.rglob("*.csv"):
            try:
                df = pd.read_csv(cp, nrows=5)
                cols = [c.lower() for c in df.columns]
                if all(x in cols for x in ["filename", "x1", "y1", "x2", "y2", "class"]):
                    return "csv"
            except Exception:
                continue
        return "yolo" if list(self.root.rglob("*.txt")) else "unknown"

    def _safe_image_size(self, img_path: Path) -> Tuple[int, int]:
        try:
            with Image.open(img_path) as img:
                return img.size
        except Exception:
            return 0, 0

    def _validate_yolo_file(self, path: Path) -> tuple[list[str], bool]:
        """
        Each line: class_id cx cy w h (floats), cx/cy/w/h in 0-1.
        If any coord > 1.0 -> clip to 1.0 and rewrite.
        """
        changed = False
        out: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = [float(x) for x in parts[1:]]
            except Exception:
                continue
            clipped = [min(1.0, max(0.0, v)) for v in (cx, cy, bw, bh)]
            if list(clipped) != [cx, cy, bw, bh]:
                changed = True
            cx, cy, bw, bh = clipped
            out.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return out, changed

    def _autosplit_detection_70_15_15(self) -> None:
        """
        If no train/val structure exists, split images/ into train/val/test and move files.
        Canonical structure: <root>/<split>/images and <root>/<split>/labels
        """
        # Find images in images/ or root
        base_images = self.root / "images"
        imgs = self._image_files(base_images if base_images.exists() else self.root)
        if not imgs:
            raise PreprocessingError("No detection images found")
        idx = list(range(len(imgs)))
        train_i, tmp_i = train_test_split(idx, test_size=0.30, random_state=42)
        val_i, test_i = train_test_split(tmp_i, test_size=0.50, random_state=42)
        for split, indices in [("train", train_i), ("val", val_i), ("test", test_i)]:
            out_dir = self.root / split / "images"
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in indices:
                src = imgs[i]
                shutil.move(str(src), str(out_dir / src.name))
        # Clean up base images dir if empty
        if base_images.exists():
            try:
                shutil.rmtree(base_images, ignore_errors=True)
            except Exception:
                pass
        self.report.fixes_applied.append("Auto-split detection dataset into train/val/test (70/15/15)")

    def _infer_detection_class_names(self) -> set[str]:
        """
        Best-effort: infer class names from COCO categories or CSV class column.
        If unavailable, return generic names from max observed class id.
        """
        fmt = self._detect_detection_annotation_format()
        if fmt == "coco":
            for jp in self.root.rglob("*.json"):
                try:
                    data = json.loads(jp.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and "categories" in data:
                        return {c.get("name", str(i)) for i, c in enumerate(data.get("categories", []))}
                except Exception:
                    continue
        if fmt == "csv":
            for cp in self.root.rglob("*.csv"):
                try:
                    df = pd.read_csv(cp)
                    if "class" in [c.lower() for c in df.columns]:
                        ccol = next(c for c in df.columns if c.lower() == "class")
                        return set(str(x) for x in df[ccol].dropna().unique().tolist())
                except Exception:
                    continue

        # Fallback: scan produced YOLO labels to determine max class id
        max_id = -1
        for txt in self.root.rglob("*.txt"):
            try:
                for line in txt.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        max_id = max(max_id, int(float(parts[0])))
            except Exception:
                continue
        if max_id < 0:
            return set()
        return {f"class{i}" for i in range(max_id + 1)}

    def _voc_xml_to_yolo_lines(self, img_path: Path, w: int, h: int) -> Optional[list[str]]:
        xml_candidates = [
            self.root / "annotations" / f"{img_path.stem}.xml",
            img_path.with_suffix(".xml"),
        ]
        xml_path = next((p for p in xml_candidates if p.exists()), None)
        if not xml_path:
            return None
        tree = ET.parse(xml_path)
        root = tree.getroot()
        cls_map: dict[str, int] = {}
        lines: list[str] = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "object").strip()
            if name not in cls_map:
                cls_map[name] = len(cls_map)
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = float(bb.findtext("xmin", "0"))
            ymin = float(bb.findtext("ymin", "0"))
            xmax = float(bb.findtext("xmax", "0"))
            ymax = float(bb.findtext("ymax", "0"))
            lines.append(self._to_yolo_line(cls_map[name], xmin, ymin, xmax, ymax, w, h))
        return [l for l in lines if l]

    def _load_coco(self) -> Optional[dict]:
        for jp in self.root.rglob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "annotations" in data and "images" in data:
                    return data
            except Exception:
                continue
        return None

    def _coco_to_yolo_lines(self, img_path: Path, w: int, h: int) -> Optional[list[str]]:
        data = self._load_coco()
        if not data:
            return None
        image_id = None
        for im in data.get("images", []):
            if Path(im.get("file_name", "")).stem == img_path.stem:
                image_id = im.get("id")
                break
        if image_id is None:
            return None
        cat_to_idx: dict[int, int] = {}
        for c in data.get("categories", []):
            cid = int(c.get("id"))
            if cid not in cat_to_idx:
                cat_to_idx[cid] = len(cat_to_idx)
        lines: list[str] = []
        for ann in data.get("annotations", []):
            if ann.get("image_id") != image_id:
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            x, y, bw, bh = [float(v) for v in bbox]
            cls = cat_to_idx.get(int(ann.get("category_id", 0)), 0)
            lines.append(self._to_yolo_line(cls, x, y, x + bw, y + bh, w, h))
        return [l for l in lines if l]

    def _csv_to_yolo_lines(self, img_path: Path, w: int, h: int) -> Optional[list[str]]:
        csvs = list(self.root.rglob("*.csv"))
        if not csvs:
            return None
        df = pd.read_csv(csvs[0])
        cols = {c.lower(): c for c in df.columns}
        required = ["filename", "x1", "y1", "x2", "y2", "class"]
        if not all(k in cols for k in required):
            return None
        subset = df[df[cols["filename"]].astype(str).apply(lambda v: Path(v).stem == img_path.stem)]
        if subset.empty:
            return None
        cls_map: dict[str, int] = {}
        lines: list[str] = []
        for _, row in subset.iterrows():
            cls_val = row[cols["class"]]
            if isinstance(cls_val, str):
                if cls_val not in cls_map:
                    cls_map[cls_val] = len(cls_map)
                cls_id = cls_map[cls_val]
            else:
                cls_id = int(cls_val)
            x1 = float(row[cols["x1"]])
            y1 = float(row[cols["y1"]])
            x2 = float(row[cols["x2"]])
            y2 = float(row[cols["y2"]])
            lines.append(self._to_yolo_line(cls_id, x1, y1, x2, y2, w, h))
        return [l for l in lines if l]

    def _clip_box(self, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[float, float, float, float]:
        nx1 = max(0.0, min(float(w), x1))
        ny1 = max(0.0, min(float(h), y1))
        nx2 = max(0.0, min(float(w), x2))
        ny2 = max(0.0, min(float(h), y2))
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        return nx1, ny1, nx2, ny2

    def _to_yolo_line(self, cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
        x1, y1, x2, y2 = self._clip_box(x1, y1, x2, y2, w, h)
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0
        if w <= 0 or h <= 0:
            return ""
        return f"{int(cls_id)} {cx/w:.6f} {cy/h:.6f} {bw/w:.6f} {bh/h:.6f}"

    def _get_yolo_for_image(self, img_path: Path, fmt: str, w: int, h: int) -> Optional[List[str]]:
        if fmt == "yolo":
            ann = img_path.with_suffix(".txt")
            if not ann.exists():
                labels_dir = self.root / "labels"
                ann = labels_dir / f"{img_path.stem}.txt"
            if not ann.exists():
                return None
            lines = []
            for line in ann.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = [float(v) for v in parts[1:]]
                    x1 = (cx - bw / 2.0) * w
                    y1 = (cy - bh / 2.0) * h
                    x2 = (cx + bw / 2.0) * w
                    y2 = (cy + bh / 2.0) * h
                    fixed = self._to_yolo_line(cls_id, x1, y1, x2, y2, w, h)
                    if fixed:
                        lines.append(fixed)
                except Exception:
                    continue
            return lines

        if fmt == "voc":
            xml_candidates = [img_path.with_suffix(".xml"), self.root / "annotations" / f"{img_path.stem}.xml"]
            xml_path = next((p for p in xml_candidates if p.exists()), None)
            if not xml_path:
                return None
            root = ET.parse(xml_path).getroot()
            lines = []
            cls_map: Dict[str, int] = {}
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "0").strip()
                if name not in cls_map:
                    cls_map[name] = len(cls_map)
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                x1 = float(bb.findtext("xmin", "0"))
                y1 = float(bb.findtext("ymin", "0"))
                x2 = float(bb.findtext("xmax", "0"))
                y2 = float(bb.findtext("ymax", "0"))
                line = self._to_yolo_line(cls_map[name], x1, y1, x2, y2, w, h)
                if line:
                    lines.append(line)
            return lines

        if fmt == "coco":
            json_files = [p for p in self.root.rglob("*.json")]
            coco_path = None
            coco_data = None
            for p in json_files:
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and "images" in data and "annotations" in data:
                        coco_path = p
                        coco_data = data
                        break
                except Exception:
                    continue
            if not coco_data:
                return None
            image_ids = [im["id"] for im in coco_data.get("images", []) if Path(im.get("file_name", "")).stem == img_path.stem]
            if not image_ids:
                return None
            wanted = set(image_ids)
            cat_to_idx = {}
            for c in coco_data.get("categories", []):
                cat_to_idx[c["id"]] = len(cat_to_idx)
            lines = []
            for ann in coco_data.get("annotations", []):
                if ann.get("image_id") not in wanted:
                    continue
                bbox = ann.get("bbox", [])
                if len(bbox) != 4:
                    continue
                x, y, bw, bh = [float(v) for v in bbox]
                cls = cat_to_idx.get(ann.get("category_id"), 0)
                line = self._to_yolo_line(cls, x, y, x + bw, y + bh, w, h)
                if line:
                    lines.append(line)
            return lines

        if fmt == "csv":
            csvs = list(self.root.rglob("*.csv"))
            if not csvs:
                return None
            df = pd.read_csv(csvs[0])
            lower_cols = {c.lower(): c for c in df.columns}
            file_col = lower_cols.get("filename") or lower_cols.get("file") or lower_cols.get("image")
            x1c = lower_cols.get("xmin") or lower_cols.get("x1")
            y1c = lower_cols.get("ymin") or lower_cols.get("y1")
            x2c = lower_cols.get("xmax") or lower_cols.get("x2")
            y2c = lower_cols.get("ymax") or lower_cols.get("y2")
            cls_col = lower_cols.get("class_id") or lower_cols.get("class") or lower_cols.get("label")
            if not all([file_col, x1c, y1c, x2c, y2c]):
                return None
            subset = df[df[file_col].astype(str).apply(lambda v: Path(v).stem == img_path.stem)]
            if subset.empty:
                return None
            cls_map = {}
            lines = []
            for _, row in subset.iterrows():
                cls_val = row[cls_col] if cls_col else 0
                if isinstance(cls_val, str):
                    if cls_val not in cls_map:
                        cls_map[cls_val] = len(cls_map)
                    cls_id = cls_map[cls_val]
                else:
                    cls_id = int(cls_val) if not pd.isna(cls_val) else 0
                line = self._to_yolo_line(
                    cls_id,
                    float(row[x1c]),
                    float(row[y1c]),
                    float(row[x2c]),
                    float(row[y2c]),
                    w,
                    h,
                )
                if line:
                    lines.append(line)
            return lines
        return None

    # -------------------- tabular --------------------
    def _process_tabular(self) -> None:
        csvs = list(self.root.rglob("*.csv"))
        if not csvs:
            raise PreprocessingError("No CSV file found")
        csv_path = csvs[0]
        df = pd.read_csv(csv_path)
        original_rows = len(df)

        target = self._detect_target_column(df)
        if not target:
            target = df.columns[-1]
            self.report.warnings.append(f"Assumed last column as target: {target}")

        # Drop columns with >40% missing
        drop_cols = []
        for col in df.columns:
            miss = float(df[col].isna().mean())
            if miss > 0.40:
                drop_cols.append(col)
                self.report.fixes_applied.append(f"Dropped column {col} ({int(miss*100)}% missing)")
        if drop_cols:
            df = df.drop(columns=drop_cols)
            if target in drop_cols:
                raise PreprocessingError(f"Target column {target} dropped due to >40% missing")

        # Numeric-looking strings -> numeric if >80% converts
        for col in df.columns:
            if df[col].dtype != object:
                continue
            cleaned = df[col].astype(str).str.replace(",", "", regex=False)
            numeric = pd.to_numeric(cleaned, errors="coerce")
            non_null = df[col].notna().sum()
            if non_null and numeric.notna().sum() >= 0.80 * non_null:
                df[col] = numeric
                self.report.fixes_applied.append(f"Casted numeric-looking string column: {col}")

        # Impute missing values
        for col in df.columns:
            if not df[col].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode = df[col].mode(dropna=True)
                df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "unknown")

        before = len(df)
        df = df.drop_duplicates()
        if before != len(df):
            self.report.fixes_applied.append(f"Dropped exact duplicate rows: {before - len(df)}")

        # High-cardinality warnings
        for col in df.columns:
            if col == target:
                continue
            if df[col].dtype == object and int(df[col].nunique(dropna=True)) > 50:
                self.report.warnings.append(f"High-cardinality categorical column: {col}")

        is_reg = "regression" in self.task_type
        if is_reg and not pd.api.types.is_numeric_dtype(df[target]):
            raise PreprocessingError("Regression target is not numeric")

        if len(df) < 2:
            raise PreprocessingError("Not enough rows after cleaning")

        if not is_reg:
            strat = df[target] if int(df[target].nunique(dropna=True)) > 1 else None
            train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=strat)
        else:
            train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

        train_df.to_csv(self.root / "train.csv", index=False)
        val_df.to_csv(self.root / "val.csv", index=False)
        self.report.fixes_applied.append("Saved train.csv and val.csv")
        self.report.stats["rows_original"] = int(original_rows)
        self.report.stats["rows_after_cleaning"] = int(len(df))
        self.report.stats["target_column"] = target

    def _detect_target_column(self, df: pd.DataFrame) -> Optional[str]:
        mapping = {c.lower(): c for c in df.columns}
        for hint in self.TARGET_PRIORITY:
            k = hint.lower()
            if k in mapping:
                return mapping[k]
        return None

    # -------------------- NLP --------------------
    def _process_nlp(self) -> None:
        csvs = list(self.root.rglob("*.csv"))
        if not csvs:
            raise PreprocessingError("No CSV file found")
        df = pd.read_csv(csvs[0])
        text_col = self._detect_text_column(df)
        label_col = self._detect_target_column(df)
        if not text_col:
            raise PreprocessingError("Could not detect text column")
        if not label_col:
            label_col = df.columns[-1]
            self.report.warnings.append(f"Assumed label column: {label_col}")

        before = len(df)
        df[text_col] = df[text_col].astype(str)
        df = df[df[text_col].notna()].copy()
        df = df[df[text_col].astype(str).str.len() >= 10].copy()
        dropped = before - len(df)
        if dropped:
            self.report.fixes_applied.append(f"Dropped rows with null/short text: {dropped}")

        # Step 5: Truncate to 50k rows if needed
        if len(df) > 50_000:
            df = df.sample(n=50_000, random_state=42, replace=False)
            self.report.fixes_applied.append("NLP dataset truncated to 50k rows.")
            self.report.warnings.append("NLP dataset truncated to 50k rows.")

        uniq_labels = int(df[label_col].nunique(dropna=True))
        if uniq_labels > 20:
            self.report.warnings.append("May be regression task (unique labels > 20)")

        strat = df[label_col] if uniq_labels > 1 else None
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=strat)
        train_df.to_csv(self.root / "train.csv", index=False)
        val_df.to_csv(self.root / "val.csv", index=False)
        self.report.fixes_applied.append("Saved NLP train.csv and val.csv (80/20 stratified)")
        self.report.stats["text_column"] = text_col
        self.report.stats["label_column"] = label_col
        self.report.stats["rows_after_cleaning"] = int(len(df))
        self.report.ready_for_training = True

    def _detect_text_column(self, df: pd.DataFrame) -> Optional[str]:
        lower = {c.lower(): c for c in df.columns}
        hints = ["text", "content", "review", "tweet", "comment", "sentence", "body", "message"]
        for h in hints:
            for k, v in lower.items():
                if h in k:
                    return v
        # fallback: first object col
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        return obj_cols[0] if obj_cols else None

    # -------------------- segmentation --------------------
    def _process_segmentation(self) -> None:
        images_dir = self._first_existing_dir(["images", "img", "data"])
        masks_dir = self._first_existing_dir(["masks", "labels", "annotations"])
        if not images_dir or not masks_dir:
            raise PreprocessingError("Missing images/ or masks/ directory for segmentation")

        images = self._image_files(images_dir)
        if not images:
            raise PreprocessingError("No segmentation images found")

        missing = 0
        pairs: list[tuple[Path, Path]] = []
        for img in images:
            mask = self._find_mask_by_stem(img.stem, masks_dir)
            if not mask:
                missing += 1
                self._move_to_quarantine(img, "missing mask", category="unannotated")
                continue
            pairs.append((img, mask))
        if missing:
            self.report.fixes_applied.append(f"Quarantined {missing} images missing masks")
        if not pairs:
            raise PreprocessingError("No valid image-mask pairs found")

        unique_vals: set[int] = set()
        for _, mask_path in pairs:
            with Image.open(mask_path) as m:
                if m.mode != "L":
                    m = m.convert("L")
                    m.save(mask_path)
                    self.report.fixes_applied.append(f"Converted mask to grayscale: {mask_path.name}")
                arr = np.array(m)
                unique_vals.update(int(v) for v in np.unique(arr).tolist())

        ids = sorted(unique_vals)
        classes = {int(i): ("background" if int(i) == 0 else f"class{int(i)}") for i in ids}
        atomic_write_json(self.root / "classes.json", classes)
        self.report.fixes_applied.append("Wrote classes.json")

        if not (self.root / "train").exists():
            idx = list(range(len(pairs)))
            train_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=42)
            val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, random_state=42)
            self._write_seg_split("train", pairs, train_idx)
            self._write_seg_split("val", pairs, val_idx)
            self._write_seg_split("test", pairs, test_idx)
            self.report.fixes_applied.append("Created segmentation train/val/test split (70/15/15)")
        self.report.ready_for_training = True

    def _first_existing_dir(self, names: list[str]) -> Optional[Path]:
        for n in names:
            p = self.root / n
            if p.exists() and p.is_dir():
                return p
        return None

    def _find_mask_by_stem(self, stem: str, masks_dir: Path) -> Optional[Path]:
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"]:
            p = masks_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    def _write_seg_split(self, split: str, pairs: List[Tuple[Path, Path]], indices: List[int]) -> None:
        img_out = self.root / split / "images"
        mask_out = self.root / split / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)
        for i in indices:
            img, mask = pairs[i]
            shutil.copy2(img, img_out / img.name)
            target_mask = mask_out / f"{img.stem}.png"
            with Image.open(mask) as m:
                m.convert("L").save(target_mask)

