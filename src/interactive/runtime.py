from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import sleep
import json

import cv2
import numpy as np
import torch

from .exporter import AnnotationExporter, MaskAnnotation
from .dataset_packager import DatasetPackager
from .sam_service import SamEmbeddingCacheService, SamImageCache


def gpu_free_gb(device: str) -> float:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return 999.0
    try:
        dev_idx = 0
        if ":" in device:
            dev_idx = int(device.split(":")[1])
        free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
        return float(free_bytes) / float(1024 ** 3)
    except Exception:
        return 0.0


class PrefetchQueue:
    def __init__(
        self,
        device: str,
        min_free_gb: float = 2.0,
        backend: str = "sam",
        model_id: str | None = None,
        checkpoint_dir: Path | None = None,
        foreground_busy_event: threading.Event | None = None,
        cpu_post_compute_delay_s: float = 0.15,
    ) -> None:
        self.device = device
        self._is_cpu = device.startswith("cpu")
        self.min_free_gb = float(min_free_gb)
        self.max_retries = 3
        self._foreground_busy_event = foreground_busy_event
        self._cpu_post_compute_delay_s = max(0.0, float(cpu_post_compute_delay_s))
        self._service = SamEmbeddingCacheService(
            device=device,
            backend=backend,
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
        )
        self._lock = threading.Lock()
        self._requested: deque[Path] = deque()
        self._ready: dict[str, SamImageCache] = {}
        self._retry_count: dict[str, int] = {}
        self._last_free_gb: float = 999.0
        self._paused_low_vram: bool = False
        self._stop = False
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop = True

    def request(self, image_path: Path) -> None:
        with self._lock:
            key = str(image_path)
            if key in self._ready:
                return
            if any(str(p) == key for p in self._requested):
                return
            self._requested.append(image_path)

    def clear_pending(self, keep_paths: set[str] | None = None) -> None:
        with self._lock:
            if keep_paths is None:
                self._requested.clear()
                self._retry_count.clear()
                return
            self._requested = deque([p for p in self._requested if str(p) in keep_paths])
            self._retry_count = {k: v for k, v in self._retry_count.items() if k in keep_paths}

    def pop_ready(self, image_path: Path) -> SamImageCache | None:
        with self._lock:
            return self._ready.pop(str(image_path), None)

    def status(self) -> dict[str, float | bool]:
        with self._lock:
            return {
                "free_gb": float(self._last_free_gb),
                "paused_low_vram": bool(self._paused_low_vram),
            }

    def _loop(self) -> None:
        while not self._stop:
            with self._lock:
                target = self._requested.popleft() if self._requested else None
            if target is None:
                sleep(0.05)
                continue

            free_gb = gpu_free_gb(self.device)
            with self._lock:
                self._last_free_gb = free_gb
                self._paused_low_vram = free_gb < self.min_free_gb
            if free_gb < self.min_free_gb:
                with self._lock:
                    self._requested.insert(0, target)
                sleep(0.1)
                continue

            if self._is_cpu and self._foreground_busy_event is not None:
                while self._foreground_busy_event.is_set() and not self._stop:
                    sleep(0.02)
                if self._stop:
                    break

            try:
                cache = self._service.compute_embedding_for_prefetch(target)
                if cache is None:
                    raise RuntimeError("Prefetch embedding failed")
                with self._lock:
                    key = str(target)
                    self._ready[key] = cache
                    self._retry_count.pop(key, None)
                if self._is_cpu and self._cpu_post_compute_delay_s > 0.0:
                    sleep(self._cpu_post_compute_delay_s)
            except Exception:
                with self._lock:
                    key = str(target)
                    retries = int(self._retry_count.get(key, 0)) + 1
                    if retries <= self.max_retries:
                        self._retry_count[key] = retries
                        self._requested.append(target)
                    else:
                        self._retry_count.pop(key, None)
                sleep(0.2)


@dataclass
class SaveTask:
    image_path: Path
    image_out: Path
    annotations: list[MaskAnnotation]
    polygon_epsilon_ratio: float
    class_list: list[str]


class AsyncSaveManager:
    def __init__(self) -> None:
        self._q: queue.Queue[SaveTask] = queue.Queue()
        self._stop = False
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def pending(self) -> int:
        return self._q.qsize()

    def stop(self) -> None:
        self._stop = True

    def submit(self, task: SaveTask) -> None:
        self._q.put(task)

    def _loop(self) -> None:
        while not self._stop:
            try:
                task = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                task.image_out.mkdir(parents=True, exist_ok=True)
                # Prevent stale masks from older saves from being loaded later.
                for old_mask in task.image_out.glob(f"{task.image_path.stem}_mask_*_*.png"):
                    old_mask.unlink(missing_ok=True)
                for i, ann in enumerate(task.annotations):
                    mask_u8 = (ann.mask.astype(np.uint8) * 255)
                    cv2.imwrite(str(task.image_out / f"{task.image_path.stem}_mask_{i}_{ann.category_name}.png"), mask_u8)

                exp = AnnotationExporter(polygon_epsilon_ratio=task.polygon_epsilon_ratio)
                exp.export_coco(
                    task.annotations,
                    task.image_out / "annotations_coco.json",
                    class_names=task.class_list,
                )
                exp.export_yolo_seg(
                    task.annotations,
                    task.image_out / "labels_yolo_seg",
                    task.image_out / "classes_yolo_seg.txt",
                    class_names=task.class_list,
                )
                exp.export_yolo_bbox(
                    task.annotations,
                    task.image_out / "labels_yolo_bbox",
                    task.image_out / "classes_yolo_bbox.txt",
                    class_names=task.class_list,
                )
                # Keep a flat, training-ready YOLO-seg dataset in parallel.
                DatasetPackager(task.image_out.parent / "dataset").package_yolo_seg(
                    image_path=task.image_path,
                    image_out=task.image_out,
                    class_list=task.class_list,
                )
            finally:
                self._q.task_done()


@dataclass
class AutosaveTask:
    json_path: Path
    payload: dict | None
    masks: list[tuple[Path, np.ndarray]] | None = None
    delete_only: bool = False


class AsyncAutosaveManager:
    def __init__(self) -> None:
        self._q: queue.Queue[AutosaveTask] = queue.Queue()
        self._stop = False
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def pending(self) -> int:
        return self._q.qsize()

    def stop(self) -> None:
        self._stop = True

    def submit_write(self, json_path: Path, payload: dict, masks: list[tuple[Path, np.ndarray]] | None = None) -> None:
        self._q.put(AutosaveTask(json_path=json_path, payload=payload, masks=masks, delete_only=False))

    def submit_delete(self, json_path: Path) -> None:
        self._q.put(AutosaveTask(json_path=json_path, payload=None, delete_only=True))

    def _loop(self) -> None:
        while not self._stop:
            try:
                task = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if task.delete_only:
                    if task.json_path.exists():
                        task.json_path.unlink(missing_ok=True)
                    continue
                for mask_path, mask_u8 in (task.masks or []):
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(mask_path), mask_u8)
                task.json_path.parent.mkdir(parents=True, exist_ok=True)
                task.json_path.write_text(json.dumps(task.payload, ensure_ascii=False, indent=2), encoding="utf-8")
            finally:
                self._q.task_done()
