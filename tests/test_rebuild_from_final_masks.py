import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.rebuild_from_final_masks import rebuild_group


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture_image(
    source_dir: Path,
    output_dir: Path,
    stem: str,
    labels: list[str],
) -> list[Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    image_path = source_dir / f"{stem}.jpg"
    image_path.write_bytes(f"image-{stem}".encode())

    image_out = output_dir / stem
    image_out.mkdir(parents=True, exist_ok=True)
    masks: list[Path] = []
    annotations = []
    categories = {"M": 1, "P": 2, "S": 3}
    for index, label in enumerate(labels):
        mask = np.zeros((64, 64), dtype=np.uint8)
        if label == "S":
            cv2.line(mask, (5 + index, 0), (20 + index, 63), 255, thickness=3)
        else:
            mask[5 + index * 8 : 14 + index * 8, 7:18] = 255
        mask_path = image_out / f"{stem}_mask_{index}_{label}.png"
        assert cv2.imwrite(str(mask_path), mask)
        masks.append(mask_path)
        annotations.append(
            {
                "id": index + 1,
                "image_id": 1,
                "category_id": categories[label],
                "bbox": [0.0, 0.0, 64.0, 64.0],
                "area": float((mask > 0).sum()),
                "iscrowd": 0,
                "segmentation": [],
                "score": 0.8 + index / 100,
            }
        )
    payload = {
        "images": [{"id": 1, "file_name": image_path.name, "width": 64, "height": 64}],
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "M", "supercategory": "auto"},
            {"id": 2, "name": "P", "supercategory": "auto"},
            {"id": 3, "name": "S", "supercategory": "auto"},
        ],
    }
    (image_out / "annotations_coco.json").write_text(json.dumps(payload), encoding="utf-8")
    return masks


def test_rebuild_group_stages_then_replaces_generated_outputs(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "outputs" / "group"
    mask_paths = _write_fixture_image(source_dir, output_dir, "a", ["M", "S"])
    mask_paths += _write_fixture_image(source_dir, output_dir, "b", ["P"])
    original_hashes = {path: _sha256(path) for path in mask_paths}

    stale_images = output_dir / "dataset" / "train" / "images"
    stale_labels = output_dir / "dataset" / "train" / "labels"
    stale_images.mkdir(parents=True)
    stale_labels.mkdir(parents=True)
    (stale_images / "a_oldhash.jpg").write_bytes(b"old")
    (stale_labels / "a_oldhash.txt").write_text("0 0 0 1 1 1 0", encoding="utf-8")
    (stale_images / "unknown.jpg").write_bytes(b"unknown")
    (stale_labels / "unknown.txt").write_text("0 0 0 1 1 1 0", encoding="utf-8")

    before_coco = (output_dir / "a" / "annotations_coco.json").read_bytes()
    dry_run = rebuild_group(source_dir, output_dir, apply=False)
    assert dry_run["source_images"] == 2
    assert dry_run["annotations"] == 3
    assert (output_dir / "a" / "annotations_coco.json").read_bytes() == before_coco
    assert (stale_images / "unknown.jpg").exists()

    result = rebuild_group(source_dir, output_dir, apply=True)

    assert result["source_images"] == 2
    assert result["annotations"] == 3
    assert result["s_annotations"] == 1
    assert result["yolo_limitations"] == []
    assert all(_sha256(path) == digest for path, digest in original_hashes.items())

    dataset = output_dir / "dataset"
    assert sorted(path.name for path in (dataset / "train" / "images").glob("*")) == ["a.jpg", "b.jpg"]
    assert sorted(path.name for path in (dataset / "train" / "labels").glob("*")) == ["a.txt", "b.txt"]
    assert (dataset / "classes.txt").read_text(encoding="utf-8").splitlines() == ["M", "P", "S"]
    yaml_text = (dataset / "dataset.yaml").read_text(encoding="utf-8")
    assert "nc: 3" in yaml_text
    assert "names: [M, P, S]" in yaml_text

    rebuilt = json.loads((output_dir / "a" / "annotations_coco.json").read_text(encoding="utf-8"))
    assert rebuilt["annotations"][0]["bbox"] != [0.0, 0.0, 64.0, 64.0]
    assert rebuilt["annotations"][1]["segmentation"]
    assert (output_dir / "a" / "labels_yolo_seg" / "a.txt").read_text(encoding="utf-8").strip()


def test_rebuild_script_can_be_invoked_directly() -> None:
    project_root = Path(__file__).parents[1]
    result = subprocess.run(
        [sys.executable, str(project_root / "scripts" / "rebuild_from_final_masks.py"), "--help"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--source" in result.stdout
    assert "--output" in result.stdout
