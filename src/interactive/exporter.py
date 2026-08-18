from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class MaskAnnotation:
    image_path: Path
    category_name: str
    mask: np.ndarray
    score: float = 1.0
    bbox_xywh: list[float] | None = None


class AnnotationExporter:
    def __init__(self, polygon_epsilon_ratio: float = 0.0) -> None:
        # Retained for API/session compatibility. Exported geometry is always
        # derived losslessly from the confirmed raster Mask.
        self.polygon_epsilon_ratio = max(0.0, float(polygon_epsilon_ratio))

    @staticmethod
    def _to_binary(mask: np.ndarray) -> np.ndarray:
        return (mask > 0).astype(np.uint8) * 255

    def _mask_to_polygons(self, mask: np.ndarray) -> list[list[float]]:
        binary = self._to_binary(mask)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons: list[list[float]] = []
        for contour in contours:
            if contour.shape[0] < 3 or abs(float(cv2.contourArea(contour))) <= 0.0:
                continue
            points = contour.squeeze(axis=1)
            if points.ndim != 2 or points.shape[0] < 3:
                continue
            polygons.append(points.astype(float).reshape(-1).tolist())
        return polygons

    @staticmethod
    def _rasterize_polygons(polygons: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
        canvas = np.zeros(shape, dtype=np.uint8)
        for polygon in polygons:
            if len(polygon) < 6 or len(polygon) % 2:
                continue
            points = np.rint(np.asarray(polygon, dtype=float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(canvas, [points], 1)
        return canvas

    @staticmethod
    def _mask_to_uncompressed_rle(mask: np.ndarray) -> dict[str, object]:
        binary = (mask > 0).astype(np.uint8)
        flat = binary.reshape(-1, order="F")
        counts: list[int] = []
        previous = 0
        run_length = 0
        for value in flat:
            bit = int(value)
            if bit == previous:
                run_length += 1
            else:
                counts.append(run_length)
                run_length = 1
                previous = bit
        counts.append(run_length)
        height, width = binary.shape[:2]
        return {"size": [int(height), int(width)], "counts": counts}

    def _coco_segmentation(self, mask: np.ndarray) -> list[list[float]] | dict[str, object]:
        polygons = self._mask_to_polygons(mask)
        binary = (mask > 0).astype(np.uint8)
        if polygons and np.array_equal(self._rasterize_polygons(polygons, binary.shape), binary):
            return polygons
        return self._mask_to_uncompressed_rle(binary)

    @staticmethod
    def _bbox_xywh(mask: np.ndarray) -> list[float]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return [0.0, 0.0, 0.0, 0.0]
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max()), float(ys.max())
        return [x1, y1, x2 - x1 + 1.0, y2 - y1 + 1.0]

    @staticmethod
    def _sanitize_bbox_xywh(bbox: list[float] | None) -> list[float] | None:
        if bbox is None or len(bbox) != 4:
            return None
        try:
            x, y, w, h = [float(v) for v in bbox]
        except Exception:
            return None
        if w <= 0.0 or h <= 0.0:
            return None
        return [x, y, w, h]

    @staticmethod
    def _ordered_classes(
        annotations: list[MaskAnnotation], class_names: list[str] | None
    ) -> list[str]:
        ordered: list[str] = []
        for name in class_names or []:
            normalized = str(name).strip()
            if normalized and normalized not in ordered:
                ordered.append(normalized)
        for annotation in annotations:
            if annotation.category_name not in ordered:
                ordered.append(annotation.category_name)
        return ordered or ["object"]

    def export_coco(
        self,
        annotations: list[MaskAnnotation],
        output_json: Path,
        class_names: list[str] | None = None,
    ) -> None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        classes = self._ordered_classes(annotations, class_names)
        categories = {name: index + 1 for index, name in enumerate(classes)}
        images: list[dict] = []
        anns: list[dict] = []
        image_id_by_path: dict[Path, int] = {}

        for ann_id, ann in enumerate(annotations, start=1):
            if ann.image_path not in image_id_by_path:
                height, width = ann.mask.shape[:2]
                image_id = len(image_id_by_path) + 1
                image_id_by_path[ann.image_path] = image_id
                images.append(
                    {
                        "id": image_id,
                        "file_name": ann.image_path.name,
                        "width": width,
                        "height": height,
                    }
                )

            binary = ann.mask > 0
            anns.append(
                {
                    "id": ann_id,
                    "image_id": image_id_by_path[ann.image_path],
                    "category_id": categories[ann.category_name],
                    "bbox": self._bbox_xywh(ann.mask),
                    "area": float(binary.sum()),
                    "iscrowd": 0,
                    "segmentation": self._coco_segmentation(ann.mask),
                    "score": float(ann.score),
                }
            )

        coco = {
            "info": {"description": "Interactive SAM annotation"},
            "images": images,
            "annotations": anns,
            "categories": [
                {"id": index + 1, "name": name, "supercategory": "auto"}
                for index, name in enumerate(classes)
            ],
        }
        output_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    def export_yolo_seg(
        self,
        annotations: list[MaskAnnotation],
        labels_dir: Path,
        class_names_path: Path,
        class_names: list[str] | None = None,
    ) -> None:
        labels_dir.mkdir(parents=True, exist_ok=True)
        classes = self._ordered_classes(annotations, class_names)
        class_map = {name: index for index, name in enumerate(classes)}
        by_image: dict[Path, list[MaskAnnotation]] = {}
        for ann in annotations:
            by_image.setdefault(ann.image_path, []).append(ann)

        for image_path, items in by_image.items():
            lines: list[str] = []
            for ann in items:
                height, width = ann.mask.shape[:2]
                class_id = class_map[ann.category_name]
                for polygon in self._mask_to_polygons(ann.mask):
                    coordinates: list[str] = []
                    for index in range(0, len(polygon), 2):
                        coordinates.extend(
                            [
                                f"{polygon[index] / width:.6f}",
                                f"{polygon[index + 1] / height:.6f}",
                            ]
                        )
                    if len(coordinates) >= 6:
                        lines.append(f"{class_id} " + " ".join(coordinates))
            (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        class_names_path.parent.mkdir(parents=True, exist_ok=True)
        class_names_path.write_text("\n".join(classes), encoding="utf-8")

    def export_yolo_bbox(
        self,
        annotations: list[MaskAnnotation],
        labels_dir: Path,
        class_names_path: Path,
        class_names: list[str] | None = None,
    ) -> None:
        labels_dir.mkdir(parents=True, exist_ok=True)
        classes = self._ordered_classes(annotations, class_names)
        class_map = {name: index for index, name in enumerate(classes)}
        by_image: dict[Path, list[MaskAnnotation]] = {}
        for ann in annotations:
            by_image.setdefault(ann.image_path, []).append(ann)

        for image_path, items in by_image.items():
            lines: list[str] = []
            for ann in items:
                height, width = ann.mask.shape[:2]
                class_id = class_map[ann.category_name]
                x, y, box_width, box_height = self._bbox_xywh(ann.mask)
                center_x = (x + (box_width / 2.0)) / float(max(1, width))
                center_y = (y + (box_height / 2.0)) / float(max(1, height))
                normalized_width = box_width / float(max(1, width))
                normalized_height = box_height / float(max(1, height))
                lines.append(
                    f"{class_id} {center_x:.6f} {center_y:.6f} "
                    f"{normalized_width:.6f} {normalized_height:.6f}"
                )
            (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        class_names_path.parent.mkdir(parents=True, exist_ok=True)
        class_names_path.write_text("\n".join(classes), encoding="utf-8")
