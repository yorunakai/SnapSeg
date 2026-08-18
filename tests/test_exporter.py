import json
from pathlib import Path

import cv2
import numpy as np

from src.interactive.exporter import AnnotationExporter, MaskAnnotation


def _rasterize_polygons(polygons: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        points = np.rint(np.asarray(polygon, dtype=float).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(canvas, [points], 1)
    return canvas


def _decode_uncompressed_rle(rle: dict[str, object]) -> np.ndarray:
    height, width = [int(value) for value in rle["size"]]
    values: list[int] = []
    bit = 0
    for count in rle["counts"]:
        values.extend([bit] * int(count))
        bit = 1 - bit
    return np.asarray(values, dtype=np.uint8).reshape((height, width), order="F")


def test_bbox_and_sanitize_behaviors() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[3:8, 2:6] = 1

    bbox = AnnotationExporter._bbox_xywh(mask)
    assert bbox == [2.0, 3.0, 4.0, 5.0]

    assert AnnotationExporter._sanitize_bbox_xywh([1, 2, 3, 4]) == [1.0, 2.0, 3.0, 4.0]
    assert AnnotationExporter._sanitize_bbox_xywh([1, 2, 0, 4]) is None
    assert AnnotationExporter._sanitize_bbox_xywh(None) is None


def test_export_coco_and_yolo_outputs(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"dummy")

    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 5:11] = 1

    ann = MaskAnnotation(image_path=image_path, category_name="scratch", mask=mask, score=0.9)
    exp = AnnotationExporter(polygon_epsilon_ratio=0.01)

    coco_path = tmp_path / "out" / "annotations_coco.json"
    exp.export_coco([ann], coco_path)

    coco_text = coco_path.read_text(encoding="utf-8")
    assert '"file_name": "sample.jpg"' in coco_text
    assert '"name": "scratch"' in coco_text
    assert '"segmentation":' in coco_text

    labels_dir = tmp_path / "out" / "labels_yolo_seg"
    classes_path = tmp_path / "out" / "classes_yolo_seg.txt"
    exp.export_yolo_seg([ann], labels_dir, classes_path)

    label_file = labels_dir / "sample.txt"
    assert label_file.exists()
    first_line = label_file.read_text(encoding="utf-8").strip().splitlines()[0]
    assert first_line.startswith("0 ")
    assert len(first_line.split()) >= 7

    assert classes_path.read_text(encoding="utf-8").strip() == "scratch"


def test_long_thin_mask_is_exported_without_lossy_simplification(tmp_path: Path) -> None:
    image_path = tmp_path / "thin.jpg"
    image_path.write_bytes(b"dummy")
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    cv2.line(mask, (180, 0), (330, 1023), 1, thickness=6)
    ann = MaskAnnotation(image_path=image_path, category_name="S", mask=mask)
    exporter = AnnotationExporter(polygon_epsilon_ratio=0.005)

    coco_path = tmp_path / "out" / "annotations_coco.json"
    exporter.export_coco([ann], coco_path, class_names=["M", "P", "S"])
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    segmentation = coco["annotations"][0]["segmentation"]

    assert isinstance(segmentation, list)
    assert segmentation
    assert np.array_equal(_rasterize_polygons(segmentation, mask.shape), mask)

    labels_dir = tmp_path / "out" / "labels_yolo_seg"
    classes_path = tmp_path / "out" / "classes_yolo_seg.txt"
    exporter.export_yolo_seg([ann], labels_dir, classes_path, class_names=["M", "P", "S"])
    lines = (labels_dir / "thin.txt").read_text(encoding="utf-8").splitlines()
    assert lines
    assert all(line.startswith("2 ") for line in lines)

    polygons = []
    for line in lines:
        values = [float(value) for value in line.split()[1:]]
        polygons.append(
            [value * (mask.shape[1] if index % 2 == 0 else mask.shape[0]) for index, value in enumerate(values)]
        )
    assert np.array_equal(_rasterize_polygons(polygons, mask.shape), mask)


def test_coco_uses_exact_rle_for_mask_with_hole(tmp_path: Path) -> None:
    image_path = tmp_path / "ring.jpg"
    image_path.write_bytes(b"dummy")
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[4:28, 4:28] = 1
    mask[10:22, 10:22] = 0
    ann = MaskAnnotation(image_path=image_path, category_name="P", mask=mask)

    coco_path = tmp_path / "annotations.json"
    AnnotationExporter().export_coco([ann], coco_path, class_names=["M", "P", "S"])
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    segmentation = coco["annotations"][0]["segmentation"]

    assert isinstance(segmentation, dict)
    assert np.array_equal(_decode_uncompressed_rle(segmentation), mask)


def test_bbox_and_class_order_are_derived_from_mask_and_global_classes(tmp_path: Path) -> None:
    image_path = tmp_path / "classes.jpg"
    image_path.write_bytes(b"dummy")
    s_mask = np.zeros((20, 30), dtype=np.uint8)
    s_mask[5:10, 7:15] = 1
    m_mask = np.zeros((20, 30), dtype=np.uint8)
    m_mask[2:6, 20:24] = 1
    annotations = [
        MaskAnnotation(image_path=image_path, category_name="S", mask=s_mask, bbox_xywh=[0, 0, 30, 20]),
        MaskAnnotation(image_path=image_path, category_name="M", mask=m_mask, bbox_xywh=[0, 0, 30, 20]),
    ]
    exporter = AnnotationExporter()

    coco_path = tmp_path / "out" / "annotations.json"
    exporter.export_coco(annotations, coco_path, class_names=["M", "P", "S"])
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    assert [(category["id"], category["name"]) for category in coco["categories"]] == [
        (1, "M"),
        (2, "P"),
        (3, "S"),
    ]
    assert coco["annotations"][0]["category_id"] == 3
    assert coco["annotations"][0]["bbox"] == [7.0, 5.0, 8.0, 5.0]

    labels_dir = tmp_path / "out" / "bbox"
    classes_path = tmp_path / "out" / "classes.txt"
    exporter.export_yolo_bbox(annotations, labels_dir, classes_path, class_names=["M", "P", "S"])
    assert classes_path.read_text(encoding="utf-8").splitlines() == ["M", "P", "S"]
    lines = (labels_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("2 ")
    assert lines[1].startswith("0 ")
    assert lines[0].split()[3:] == ["0.266667", "0.250000"]


def test_async_save_worker_passes_global_class_order_to_all_exporters() -> None:
    runtime_source = (Path(__file__).parents[1] / "src" / "interactive" / "runtime.py").read_text(encoding="utf-8")

    assert "exp.export_coco(\n                    task.annotations,\n                    task.image_out / \"annotations_coco.json\",\n                    class_names=task.class_list," in runtime_source
    assert "exp.export_yolo_seg(\n                    task.annotations,\n                    task.image_out / \"labels_yolo_seg\",\n                    task.image_out / \"classes_yolo_seg.txt\",\n                    class_names=task.class_list," in runtime_source
    assert "exp.export_yolo_bbox(\n                    task.annotations,\n                    task.image_out / \"labels_yolo_bbox\",\n                    task.image_out / \"classes_yolo_bbox.txt\",\n                    class_names=task.class_list," in runtime_source
