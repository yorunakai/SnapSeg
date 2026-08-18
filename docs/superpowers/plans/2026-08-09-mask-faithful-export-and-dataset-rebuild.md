# Mask-Faithful Export and Dataset Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make final Mask PNGs authoritative, regenerate faithful COCO/YOLO outputs, rebuild clean group1/group2/group3 datasets, and deliver a full defect integrity review.

**Architecture:** Remove lossy contour approximation from `AnnotationExporter`, select polygon or exact COCO RLE based on raster fidelity, and add a staged rebuild utility that reads only final per-image Mask PNGs. Generate all replacements in temporary staging, validate them, then replace generated JSON/TXT/dataset artifacts while preserving Mask PNGs and autosave.

**Tech Stack:** Python 3.12, NumPy, OpenCV, pytest, pathlib, JSON, shutil.

## Global Constraints

- Final Mask PNG bytes are immutable and authoritative.
- Ignore autosave during reconstruction and validation.
- Global class mapping is exactly `M=0`, `P=1`, `S=2`.
- Standard YOLO polygon limitations for holes and one/two-pixel components must be reported, not hidden.
- Source-to-output image directories must remain one-to-one.
- The workspace has no Git repository, so test and audit checkpoints replace commit steps.

---

### Task 1: Lossless exporter behavior

**Files:**
- Modify: `tests/test_exporter.py`
- Modify: `src/interactive/exporter.py`

**Interfaces:**
- Produces: `AnnotationExporter._mask_to_polygons(mask) -> list[list[float]]` with no lossy approximation.
- Produces: `AnnotationExporter._mask_to_uncompressed_rle(mask) -> dict[str, object]`.
- Produces: `AnnotationExporter.export_coco(..., class_names: list[str] | None = None)`.
- Produces: `AnnotationExporter.export_yolo_seg(..., class_names: list[str] | None = None)`.
- Produces: `AnnotationExporter.export_yolo_bbox(..., class_names: list[str] | None = None)`.

- [ ] **Step 1: Write failing long-thin-mask and Mask-bbox tests**

Add tests that create a long diagonal Mask, instantiate the exporter with positive epsilon, export COCO/YOLO, rasterize the polygon, and require equality with the Mask. Pass an intentionally oversized prompt bbox and assert exported COCO/YOLO bbox is derived from Mask pixels.

- [ ] **Step 2: Run exporter tests and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_exporter.py
```

Expected: the long thin polygon is empty or differs from the Mask, and the prompt bbox is retained.

- [ ] **Step 3: Remove lossy approximation and derive bbox from Mask**

Implement raw external contour extraction:

```python
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for contour in contours:
    if len(contour) < 3 or abs(float(cv2.contourArea(contour))) <= 0.0:
        continue
    polygons.append(contour.squeeze(1).astype(float).reshape(-1).tolist())
```

Always call `_bbox_xywh(ann.mask)` in COCO and YOLO bbox exports.

- [ ] **Step 4: Add exact COCO RLE tests and implementation**

Add tests for a ring Mask and a Mask containing a two-pixel island. Require `segmentation` to be an uncompressed COCO RLE dictionary and decode it back to the exact Mask. Implement Fortran-order run-length counts and select RLE whenever rasterized exterior polygons do not exactly reproduce the binary Mask.

- [ ] **Step 5: Add fixed class-order test and implementation**

Export annotations encountered as `S`, then `M`, while passing `class_names=["M", "P", "S"]`. Assert COCO category IDs are `M=1`, `P=2`, `S=3`, YOLO IDs are `M=0`, `P=1`, `S=2`, and class files contain all three names in order.

- [ ] **Step 6: Run exporter tests and verify GREEN**

Run the Task 1 pytest command. Expected: all tests pass.

### Task 2: Future interactive saves use global classes

**Files:**
- Modify: `src/interactive/runtime.py`
- Modify: `tests/test_exporter.py`

**Interfaces:**
- Consumes: exporter `class_names` parameters from Task 1.
- Produces: future per-image COCO/YOLO files with stable M/P/S mapping supplied by `SaveTask.class_list`.

- [ ] **Step 1: Write a failing static/integration assertion**

Assert the save worker passes `task.class_list` to all three exporter methods.

- [ ] **Step 2: Run the targeted test and verify RED**

Expected: current runtime calls omit the class list.

- [ ] **Step 3: Pass `class_names=task.class_list` to exporters**

Update COCO, YOLO segmentation, and YOLO bbox calls without changing autosave behavior.

- [ ] **Step 4: Run exporter/runtime-related tests and verify GREEN**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_exporter.py tests\test_dataset_packager.py tests\test_polygon_mode.py
```

Expected: all tests pass.

### Task 3: Staged Mask-based rebuild utility

**Files:**
- Create: `scripts/rebuild_from_final_masks.py`
- Create: `tests/test_rebuild_from_final_masks.py`

**Interfaces:**
- Produces: `rebuild_group(source_dir: Path, output_dir: Path, apply: bool) -> dict[str, object]`.
- Consumes: final COCO annotation order/labels/scores and per-instance Mask PNGs.
- Produces: staged per-image COCO/YOLO files and a clean one-copy dataset.

- [ ] **Step 1: Write failing staged-rebuild tests**

Create a temporary source with two images and an output tree containing valid Masks, one stale duplicate dataset image, and one unknown dataset image. Require dry-run validation to report the intended counts without modifying files. Require apply mode to rebuild generated files, retain Mask hashes, remove stale/unknown dataset samples, and fix class metadata.

- [ ] **Step 2: Run the rebuild tests and verify RED**

Run:

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider tests\test_rebuild_from_final_masks.py
```

Expected: import fails because the utility does not exist.

- [ ] **Step 3: Implement strict discovery and reconstruction**

Validate exact source-stem/output-directory correspondence. For every current annotation index,
require exactly one `<stem>_mask_<index>_<class>.png`, decode it, reject empty masks, and build a
`MaskAnnotation` with the existing score. Do not read autosave.

- [ ] **Step 4: Implement staging and validation**

Use a temporary staging directory under the group output parent. Generate all per-image artifacts,
copy each source image once to `dataset/train/images/<source-name>`, and write the corresponding
global-ID label once to `dataset/train/labels/<source-stem>.txt`. Validate counts, JSON parsing,
class IDs, Mask/segmentation fidelity, and missing S lines before replacement.

- [ ] **Step 5: Implement replacement and rollback**

Replace only generated JSON/TXT/class files after complete staging validation. Swap the dataset
directory only after its staging validation succeeds; restore the old dataset if the swap fails.
Never replace Mask PNGs or autosave.

- [ ] **Step 6: Run rebuild tests and verify GREEN**

Run the Task 3 pytest command. Expected: all tests pass and temporary fixture Mask hashes are
unchanged.

### Task 4: Full regression suite and focused code review

**Files:**
- Review: `src/interactive/exporter.py`
- Review: `src/interactive/runtime.py`
- Review: `scripts/rebuild_from_final_masks.py`
- Review: all new/modified tests

- [ ] **Step 1: Run the complete test suite**

```powershell
C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe -m pytest -q -p no:cacheprovider
```

Expected: all tests pass.

- [ ] **Step 2: Review safety and data-flow invariants**

Check that no code path writes Mask PNGs during rebuild, autosave is excluded, staging completes
before replacement, class order is fixed, bbox derives from Mask, RLE uses Fortran order, and all
error paths abort without partial replacement.

- [ ] **Step 3: Run a dry-run against all three real groups**

Invoke the rebuild utility with the three approved source/output pairs and `--dry-run`. Expected:
all source images map exactly, all remaining annotations have one non-empty Mask, and only the
seven documented YOLO topology limitations are reported.

### Task 5: Rebuild real group1/group2/group3 data

**Files:**
- Modify generated files only under:
  - `outputs/group1_interactive`
  - `outputs/group2_interactive`
  - `outputs/group3_interactive`

- [ ] **Step 1: Record pre-rebuild Mask hashes and counts**

Hash every final Mask PNG and record source image, annotation, and dataset counts.

- [ ] **Step 2: Apply staged rebuild to group1**

Use source `D:\CODE\data\datawafer7000-6\dataset\bad\label資料\第一組` and verify 1,033 unique
dataset pairs.

- [ ] **Step 3: Apply staged rebuild to group2**

Use source `D:\CODE\data\datawafer7000-6\dataset\bad\label資料\第2組和美` and verify 598 unique
dataset pairs.

- [ ] **Step 4: Apply staged rebuild to group3**

Use source `D:\CODE\data\datawafer7000-6\dataset\bad\label資料\第3組` and verify 592 unique
dataset pairs.

- [ ] **Step 5: Verify Mask hashes are unchanged**

Expected: every pre/post Mask SHA-256 hash matches.

### Task 6: Final three-group integrity and defect review

**Files:**
- Read-only review of three source and output trees.

- [ ] **Step 1: Verify image and artifact completeness**

Report per group: source images, final directories, missing/extra images, COCO annotations, Masks,
empty/corrupt Masks, and missing core files.

- [ ] **Step 2: Verify M/P/S geometry and training labels**

Report per class: instance count, polygon/RLE mode, Mask/COCO IoU, Mask/YOLO IoU, empty labels,
invalid coordinates, multi-component rows, and seven documented YOLO limitations.

- [ ] **Step 3: Verify dataset integrity**

Report exact image/label pair counts, duplicates, unknowns, missing pairs, empty labels, class-ID
range, metadata contents, and source-image byte equality.

- [ ] **Step 4: Detect potential duplicate defects**

Within each image/class, report highly overlapping Mask pairs at IoU >= 0.95 without deleting them.

- [ ] **Step 5: Deliver code-review findings and final readiness verdict**

State whether each group is train-ready, identify any unavoidable YOLO representation exceptions,
and link all modified source/test files.
