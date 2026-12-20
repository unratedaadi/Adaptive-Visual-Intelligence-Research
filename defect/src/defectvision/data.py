from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "image_id", "relative_path", "factory_id", "product_category", "product_id",
    "batch_id", "capture_time", "label", "defect_type", "mask_path", "camera_id",
    "lighting_id", "review_status", "annotator_id", "split",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def validate_dataset(root: Path) -> list[str]:
    """Return validation errors; does not alter source data."""
    errors: list[str] = []
    if not root.exists():
        return [f"Data root does not exist: {root}"]
    categories = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not categories:
        return [f"No category directories found under {root}"]
    for category in categories:
        for rel in ("train/good", "test/good"):
            if not (category / rel).is_dir():
                errors.append(f"{category.name}: missing {rel}")
        meta_path = category / "metadata.csv"
        if not meta_path.is_file():
            errors.append(f"{category.name}: missing metadata.csv")
            continue
        try:
            df = pd.read_csv(meta_path, dtype=str).fillna("")
        except Exception as exc:
            errors.append(f"{category.name}: cannot read metadata.csv ({exc})")
            continue
        missing_cols = REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            errors.append(f"{category.name}: missing metadata columns: {', '.join(sorted(missing_cols))}")
            continue
        if df.image_id.duplicated().any():
            errors.append(f"{category.name}: duplicate image_id values")
        if not set(df.label).issubset({"normal", "defective"}):
            errors.append(f"{category.name}: label must be normal or defective")
        if not set(df.split).issubset({"train", "validation", "test"}):
            errors.append(f"{category.name}: split must be train, validation, or test")
        for row in df.itertuples(index=False):
            image = category / row.relative_path
            if not image.is_file():
                errors.append(f"{category.name}: missing image {row.relative_path}")
            elif image.suffix.lower() not in IMAGE_EXTS:
                errors.append(f"{category.name}: unsupported image type {row.relative_path}")
            if row.label == "defective" and row.review_status not in {"verified", "adjudicated"}:
                errors.append(f"{category.name}: defective image {row.image_id} is not reviewed")
            if row.mask_path:
                mask = category / row.mask_path
                if not mask.is_file():
                    errors.append(f"{category.name}: missing mask {row.mask_path}")
        # Detect exact duplicates without printing or exporting any image content.
        hashes: dict[str, str] = {}
        for file in category.rglob("*"):
            if file.is_file() and file.suffix.lower() in IMAGE_EXTS and "ground_truth" not in file.parts:
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                if digest in hashes:
                    errors.append(f"{category.name}: exact duplicate images {hashes[digest]} and {file}")
                else:
                    hashes[digest] = str(file)
    return errors


def category_root(data_root: Path, category: str) -> Path:
    path = data_root / category
    if not path.is_dir():
        raise FileNotFoundError(f"Category not found: {path}")
    return path
