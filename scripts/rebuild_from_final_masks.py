from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interactive.exporter import AnnotationExporter, MaskAnnotation


CLASS_NAMES = ["M", "P", "S"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GENERATED_PATHS = (
    Path("annotations_coco.json"),
    Path("classes_yolo_bbox.txt"),
    Path("classes_yolo_seg.txt"),
)


def _source_images(source_dir: Path) -> dict[str, Path]:
    images = {
        path.stem: path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if len(images) != len(
        [path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    ):
        raise ValueError(f"Duplicate source image stems in {source_dir}")
    return images


def _image_output_dirs(output_dir: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in output_dir.iterdir()
        if path.is_dir() and path.name not in {"autosave", "dataset"} and not path.name.startswith(".")
    }


def _load_final_annotations(image_path: Path, image_output: Path) -> list[MaskAnnotation]:
    coco_path = image_output / "annotations_coco.json"
    if not coco_path.is_file():
        raise ValueError(f"Missing COCO file: {coco_path}")
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    categories = {int(category["id"]): str(category["name"]) for category in coco.get("categories", [])}
    annotations: list[MaskAnnotation] = []
    for index, record in enumerate(coco.get("annotations", [])):
        label = categories.get(int(record.get("category_id", -1)))
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown class in {coco_path}: {label!r}")
        mask_path = image_output / f"{image_path.stem}_mask_{index}_{label}.png"
        if not mask_path.is_file():
            raise ValueError(f"Missing Mask for annotation {index + 1}: {mask_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Unreadable Mask: {mask_path}")
        binary = (mask > 0).astype(np.uint8)
        if not binary.any():
            raise ValueError(f"Empty Mask: {mask_path}")
        annotations.append(
            MaskAnnotation(
                image_path=image_path,
                category_name=label,
                mask=binary,
                score=float(record.get("score", 1.0)),
            )
        )

    expected = {f"{image_path.stem}_mask_{index}_{ann.category_name}.png" for index, ann in enumerate(annotations)}
    actual = {path.name for path in image_output.glob(f"{image_path.stem}_mask_*_*.png")}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Mask/annotation mismatch for {image_path.stem}: missing={missing}, extra={extra}")
    if not annotations:
        raise ValueError(f"No annotations in {coco_path}")
    return annotations


def _decode_rle(segmentation: dict[str, Any]) -> np.ndarray:
    height, width = [int(value) for value in segmentation["size"]]
    values: list[int] = []
    bit = 0
    for count in segmentation["counts"]:
        values.extend([bit] * int(count))
        bit = 1 - bit
    if len(values) != height * width:
        raise ValueError("Invalid uncompressed RLE length")
    return np.asarray(values, dtype=np.uint8).reshape((height, width), order="F")


def _rasterize_polygons(polygons: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError("Invalid polygon coordinate count")
        points = np.rint(np.asarray(polygon, dtype=float).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(canvas, [points], 1)
    return canvas


def _decode_coco_segmentation(segmentation: object, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(segmentation, dict):
        return _decode_rle(segmentation)
    if isinstance(segmentation, list):
        return _rasterize_polygons(segmentation, shape)
    raise ValueError(f"Unsupported COCO segmentation type: {type(segmentation).__name__}")


def _yolo_mask(lines: list[str], class_id: int, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    polygons: list[list[float]] = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        try:
            line_class = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError as error:
            raise ValueError(f"Invalid YOLO line: {line}") from error
        if line_class != class_id:
            continue
        if len(values) < 6 or len(values) % 2:
            raise ValueError(f"Invalid YOLO polygon: {line}")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"Out-of-range YOLO coordinate: {line}")
        polygons.append(
            [
                value * (width if index % 2 == 0 else height)
                for index, value in enumerate(values)
            ]
        )
    return _rasterize_polygons(polygons, shape) if polygons else np.zeros(shape, dtype=np.uint8)


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left > 0, right > 0).sum()
    union = np.logical_or(left > 0, right > 0).sum()
    return float(intersection / union) if union else 1.0


def _write_dataset_yaml(dataset_dir: Path) -> None:
    text = "\n".join(
        [
            f"train: {(dataset_dir / 'train' / 'images').resolve().as_posix()}",
            f"val:   {(dataset_dir / 'val' / 'images').resolve().as_posix()}",
            f"test:  {(dataset_dir / 'test' / 'images').resolve().as_posix()}",
            "",
            "nc: 3",
            "names: [M, P, S]",
            "",
        ]
    )
    (dataset_dir / "dataset.yaml").write_text(text, encoding="utf-8")


def _validate_staged_image(
    staged_output: Path,
    annotations: list[MaskAnnotation],
) -> list[dict[str, object]]:
    coco = json.loads((staged_output / "annotations_coco.json").read_text(encoding="utf-8"))
    if [category["name"] for category in coco["categories"]] != CLASS_NAMES:
        raise ValueError(f"Invalid COCO class order in {staged_output}")
    if len(coco["annotations"]) != len(annotations):
        raise ValueError(f"COCO annotation count mismatch in {staged_output}")

    yolo_lines = [
        line.strip()
        for line in (staged_output / "labels_yolo_seg" / f"{annotations[0].image_path.stem}.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    limitations: list[dict[str, object]] = []
    line_position = 0
    exporter = AnnotationExporter()
    for index, (annotation, record) in enumerate(zip(annotations, coco["annotations"], strict=True)):
        binary = (annotation.mask > 0).astype(np.uint8)
        decoded = _decode_coco_segmentation(record["segmentation"], binary.shape)
        if not np.array_equal(decoded, binary):
            raise ValueError(f"COCO segmentation differs from Mask: {annotation.image_path.stem} #{index + 1}")
        if record["bbox"] != exporter._bbox_xywh(binary):
            raise ValueError(f"COCO bbox differs from Mask: {annotation.image_path.stem} #{index + 1}")
        if abs(float(record["area"]) - float(binary.sum())) > 0.5:
            raise ValueError(f"COCO area differs from Mask: {annotation.image_path.stem} #{index + 1}")

        polygons = exporter._mask_to_polygons(binary)
        chunk = yolo_lines[line_position : line_position + len(polygons)]
        line_position += len(polygons)
        yolo = _yolo_mask(chunk, CLASS_NAMES.index(annotation.category_name), binary.shape)
        score = _iou(binary, yolo)
        if score < 1.0:
            limitations.append(
                {
                    "image": annotation.image_path.stem,
                    "instance": index + 1,
                    "class": annotation.category_name,
                    "iou": score,
                }
            )
        if annotation.category_name == "S" and not chunk:
            raise ValueError(f"S annotation has no YOLO polygon: {annotation.image_path.stem} #{index + 1}")
    if line_position != len(yolo_lines):
        raise ValueError(f"Unexpected extra YOLO rows in {staged_output}")
    return limitations


def _stage_group(source_dir: Path, output_dir: Path, stage_root: Path, copy_dataset_images: bool) -> dict[str, object]:
    sources = _source_images(source_dir)
    outputs = _image_output_dirs(output_dir)
    if set(sources) != set(outputs):
        raise ValueError(
            f"Source/output mismatch: missing={sorted(set(sources) - set(outputs))}, "
            f"extra={sorted(set(outputs) - set(sources))}"
        )

    generated_root = stage_root / "generated"
    dataset_root = stage_root / "dataset"
    for split in ("train", "val", "test"):
        (dataset_root / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_root / split / "labels").mkdir(parents=True, exist_ok=True)
    (dataset_root / "classes.txt").write_text("M\nP\nS", encoding="utf-8")
    _write_dataset_yaml(dataset_root)

    exporter = AnnotationExporter(polygon_epsilon_ratio=0.0)
    report: dict[str, object] = {
        "source_images": len(sources),
        "annotations": 0,
        "class_counts": {name: 0 for name in CLASS_NAMES},
        "s_annotations": 0,
        "yolo_limitations": [],
    }
    for stem in sorted(sources):
        image_path = sources[stem]
        annotations = _load_final_annotations(image_path, outputs[stem])
        staged_output = generated_root / stem
        exporter.export_coco(
            annotations,
            staged_output / "annotations_coco.json",
            class_names=CLASS_NAMES,
        )
        exporter.export_yolo_seg(
            annotations,
            staged_output / "labels_yolo_seg",
            staged_output / "classes_yolo_seg.txt",
            class_names=CLASS_NAMES,
        )
        exporter.export_yolo_bbox(
            annotations,
            staged_output / "labels_yolo_bbox",
            staged_output / "classes_yolo_bbox.txt",
            class_names=CLASS_NAMES,
        )
        limitations = _validate_staged_image(staged_output, annotations)
        report["yolo_limitations"].extend(limitations)
        report["annotations"] += len(annotations)
        for annotation in annotations:
            report["class_counts"][annotation.category_name] += 1
            if annotation.category_name == "S":
                report["s_annotations"] += 1

        if copy_dataset_images:
            shutil.copy2(image_path, dataset_root / "train" / "images" / image_path.name)
        shutil.copy2(
            staged_output / "labels_yolo_seg" / f"{stem}.txt",
            dataset_root / "train" / "labels" / f"{stem}.txt",
        )
    return report


def _generated_targets(output_dir: Path, stage_root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    generated_root = stage_root / "generated"
    for staged_image in generated_root.iterdir():
        target_image = output_dir / staged_image.name
        for relative in GENERATED_PATHS:
            pairs.append((staged_image / relative, target_image / relative))
        for label_kind in ("labels_yolo_seg", "labels_yolo_bbox"):
            relative = Path(label_kind) / f"{staged_image.name}.txt"
            pairs.append((staged_image / relative, target_image / relative))
    return pairs


def _apply_staged(output_dir: Path, stage_root: Path) -> None:
    backup_root = stage_root / "generated_backup"
    replaced: list[tuple[Path, Path | None]] = []
    dataset = output_dir / "dataset"
    dataset_backup = output_dir.parent / f".{output_dir.name}_dataset_backup_{uuid.uuid4().hex}"
    dataset_swapped = False
    try:
        for staged, target in _generated_targets(output_dir, stage_root):
            relative = target.relative_to(output_dir)
            backup = backup_root / relative
            if target.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
                backup_path: Path | None = backup
            else:
                backup_path = None
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
            replaced.append((target, backup_path))

        if dataset.exists():
            dataset.replace(dataset_backup)
        (stage_root / "dataset").replace(dataset)
        dataset_swapped = True
        _write_dataset_yaml(dataset)

        images = [path for path in (dataset / "train" / "images").iterdir() if path.is_file()]
        labels = [path for path in (dataset / "train" / "labels").iterdir() if path.is_file()]
        if len(images) != len(labels):
            raise ValueError("Final dataset image/label count mismatch")
        if dataset_backup.exists():
            shutil.rmtree(dataset_backup)
    except Exception:
        if dataset_swapped and dataset.exists():
            shutil.rmtree(dataset)
        if dataset_backup.exists():
            dataset_backup.replace(dataset)
        for target, backup in reversed(replaced):
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                shutil.copy2(backup, target)
        raise


def rebuild_group(source_dir: Path, output_dir: Path, apply: bool = False) -> dict[str, object]:
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")
    if not output_dir.is_dir():
        raise ValueError(f"Output directory does not exist: {output_dir}")

    stage_path = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}_rebuild_", dir=str(output_dir.parent)))
    try:
        report = _stage_group(source_dir, output_dir, stage_path, copy_dataset_images=apply)
        if apply:
            _apply_staged(output_dir, stage_path)
        report["applied"] = apply
        return report
    finally:
        shutil.rmtree(stage_path, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild SnapSeg outputs from authoritative final Mask PNGs")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    result = rebuild_group(args.source, args.output, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
