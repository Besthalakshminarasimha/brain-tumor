from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image, ImageOps

DATASET_ID = "Dharamanand/BrainTumorMRI"
DATASET_URL = "https://huggingface.co/datasets/Dharamanand/BrainTumorMRI"
DATASET_LICENSE = "CC0-1.0"
CITATION = "Dharamanand. BrainTumorMRI dataset. Hugging Face Datasets, 2024."
CACHE_SCHEMA_VERSION = 2
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "brain-tumor-mri-cc0"
CLASS_NAMES = {
    0: "glioma",
    1: "meningioma",
    2: "no_tumor",
    3: "pituitary",
}


def prepared_dataset_is_valid(output_dir: Path, metadata: dict[str, Any]) -> bool:
    if metadata.get("dataset_id") != DATASET_ID:
        return False
    if "cache_schema_version" in metadata and metadata["cache_schema_version"] != CACHE_SCHEMA_VERSION:
        return False
    if "source_url" in metadata and metadata["source_url"] != DATASET_URL:
        return False
    if "license" in metadata and metadata["license"] != DATASET_LICENSE:
        return False
    if "classes" in metadata:
        if metadata["classes"] != list(CLASS_NAMES.values()):
            return False

    split_counts = metadata.get("split_counts")
    if not isinstance(split_counts, dict):
        return False
    if set(split_counts) != {"train", "test"}:
        return False

    expected_classes = set(CLASS_NAMES.values())
    image_count = metadata.get("image_count")
    if not isinstance(image_count, int) or isinstance(image_count, bool) or image_count < 1:
        return False

    total_images = 0
    for split in ("train", "test"):
        counts = split_counts.get(split)
        if not isinstance(counts, dict):
            return False
        if set(counts) != expected_classes:
            return False
        for class_name in CLASS_NAMES.values():
            expected_count = counts.get(class_name)
            class_dir = output_dir / split / class_name
            if (
                not isinstance(expected_count, int)
                or isinstance(expected_count, bool)
                or expected_count < 1
                or not class_dir.is_dir()
            ):
                return False
            image_paths = list(class_dir.glob("*.png"))
            if len(image_paths) != expected_count:
                return False
            for image_path in image_paths:
                try:
                    with Image.open(image_path) as image:
                        if image.width < 1 or image.height < 1:
                            return False
                        image.verify()
                except (OSError, SyntaxError, Image.DecompressionBombError):
                    return False
            total_images += expected_count

    return image_count == total_images


def export_split(
    records: Iterable[dict[str, Any]],
    split: str,
    output_dir: Path,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, int]:
    if split not in {"train", "test"}:
        raise ValueError("Only the source train and test splits are supported.")

    counts = {name: 0 for name in CLASS_NAMES.values()}
    expected_paths: dict[str, set[Path]] = {name: set() for name in CLASS_NAMES.values()}
    for index, record in enumerate(records):
        try:
            raw_label = record["label"]
            if isinstance(raw_label, bool):
                raise ValueError("Boolean labels are not valid class indices.")
            label = int(raw_label)
            class_name = CLASS_NAMES[label]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid source record at {split} index {index}.") from error
        target_dir = output_dir / split / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{split}_{index:05d}.png"
        expected_paths[class_name].add(target_path)
        if target_path.is_file():
            try:
                with Image.open(target_path) as existing_image:
                    if existing_image.width < 1 or existing_image.height < 1:
                        raise OSError("Cached image has invalid dimensions.")
                    existing_image.verify()
                counts[class_name] += 1
                if progress_callback is not None:
                    progress_callback(index + 1, class_name)
                continue
            except (OSError, SyntaxError, Image.DecompressionBombError):
                target_path.unlink(missing_ok=True)

        owns_source_image = False
        try:
            source_image = record["image"]
            if isinstance(source_image, dict):
                image_bytes = source_image.get("bytes")
                if image_bytes is None:
                    raise ValueError("The source row does not contain decoded image bytes.")
                source_image = Image.open(io.BytesIO(image_bytes))
                owns_source_image = True
        except (KeyError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Source image at {split} index {index} could not be decoded.") from error
        if not isinstance(source_image, Image.Image):
            raise ValueError(f"Source image at {split} index {index} could not be decoded.")

        image = None
        temporary_path = target_path.with_name(target_path.name + ".tmp")
        try:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            if image.width < 1 or image.height < 1:
                raise ValueError("The source image has invalid dimensions.")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", optimize=False)
            temporary_path.write_bytes(buffer.getvalue())
            temporary_path.replace(target_path)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            temporary_path.unlink(missing_ok=True)
            raise ValueError(f"Source image at {split} index {index} could not be converted.") from error
        finally:
            if owns_source_image:
                source_image.close()
            if image is not None:
                image.close()
        counts[class_name] += 1
        if progress_callback is not None:
            progress_callback(index + 1, class_name)

    for class_name, class_paths in expected_paths.items():
        target_dir = output_dir / split / class_name
        if not target_dir.is_dir():
            continue
        for stale_path in target_dir.glob("*.png"):
            if stale_path not in class_paths:
                stale_path.unlink()
        for temporary_path in target_dir.glob("*.tmp"):
            temporary_path.unlink()

    return counts


def prepare_dataset(
    output_dir: Path = OUTPUT_DIR,
    progress_callback: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    metadata_path = output_dir / "dataset-source.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if isinstance(metadata, dict) and prepared_dataset_is_valid(output_dir, metadata):
            return metadata

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Dataset download requires the optional 'datasets' package. Install requirements-ml.txt first.") from error

    split_counts = {}
    for split in ("train", "test"):
        from datasets import Image as DatasetImage

        source_split = load_dataset(DATASET_ID, split=split, streaming=True)
        source_split = source_split.cast_column("image", DatasetImage(decode=False))
        split_progress = (
            (lambda index, class_name, split_name=split: progress_callback(split_name, index, class_name))
            if progress_callback is not None
            else None
        )
        split_counts[split] = export_split(source_split, split, output_dir, split_progress)

    metadata = {
        "dataset_id": DATASET_ID,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "source_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "citation": CITATION,
        "classes": list(CLASS_NAMES.values()),
        "split_counts": split_counts,
        "image_count": sum(sum(counts.values()) for counts in split_counts.values()),
        "patient_level_split": False,
        "integrity_check": "Every exported PNG was decoded during conversion or verified when resumed.",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_metadata_path = metadata_path.with_name(metadata_path.name + ".tmp")
    temporary_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary_metadata_path.replace(metadata_path)
    return metadata


if __name__ == "__main__":
    result = prepare_dataset()
    print(json.dumps(result, indent=2))
