# Instance Number Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add compact, non-obscuring numbers beside confirmed masks, synchronized with the right-hand instance list and visible only in annotation-overlay mode.

**Architecture:** Keep the feature in the existing backend frame compositor. Add a deterministic placement helper that searches around each mask while avoiding all annotation pixels and previously placed tags, then draw a small semi-transparent rounded tag after mask compositing. The existing `show_annotations` argument controls both masks and numbers, so the Space-key original view remains clean without frontend state changes.

**Tech Stack:** Python 3.10+, NumPy, OpenCV, pytest

## Global Constraints

- Display plain one-based digits without `#` or leader lines.
- Tags must stay inside the image and avoid confirmed and current mask pixels whenever a clear candidate exists.
- Only confirmed instances receive numbers.
- `show_annotations=False` must show neither masks nor number tags.
- Do not change annotation data, saved outputs, classes, hotkeys, or frontend state.
- This extracted project has no `.git` metadata, so commit steps cannot be executed.

---

### Task 1: Deterministic non-overlapping tag placement

**Files:**
- Create: `tests/test_instance_number_labels.py`
- Modify: `interactive_web.py` near `AnnotatorSession._mask_bbox_xywh`

**Interfaces:**
- Consumes: a binary instance mask, a binary union of occupied annotation pixels, tag width/height, and prior tag rectangles.
- Produces: `AnnotatorSession._pick_instance_tag_rect(mask, occupied_mask, tag_width, tag_height, reserved_rects) -> tuple[int, int, int, int] | None`.

- [ ] **Step 1: Write the failing placement test**

```python
import numpy as np

from interactive_web import AnnotatorSession


def test_instance_tag_rect_stays_in_bounds_and_off_masks() -> None:
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[2:8, 45:51] = 1
    occupied = mask.astype(bool)

    rect = AnnotatorSession._pick_instance_tag_rect(
        mask=mask,
        occupied_mask=occupied,
        tag_width=16,
        tag_height=16,
        reserved_rects=[],
    )

    assert rect is not None
    x1, y1, x2, y2 = rect
    assert 0 <= x1 < x2 <= 100
    assert 0 <= y1 < y2 <= 80
    assert not occupied[y1:y2, x1:x2].any()
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest tests/test_instance_number_labels.py::test_instance_tag_rect_stays_in_bounds_and_off_masks -q
```

Expected: FAIL because `_pick_instance_tag_rect` does not exist.

- [ ] **Step 3: Implement the minimal placement helper**

Add a static helper that:

```python
@staticmethod
def _pick_instance_tag_rect(
    mask: np.ndarray,
    occupied_mask: np.ndarray,
    tag_width: int,
    tag_height: int,
    reserved_rects: list[tuple[int, int, int, int]],
    gap: int = 4,
) -> tuple[int, int, int, int] | None:
```

The helper finds the mask bounding box, creates clamped candidates above, below, left, right, and around its corners, scores each candidate by annotation-pixel overlap and prior-tag overlap, and selects the nearest zero-overlap candidate. Empty masks return `None`.

- [ ] **Step 4: Run the placement test and verify GREEN**

Run the same targeted pytest command. Expected: `1 passed`.

---

### Task 2: Render compact number tags only with annotation overlays

**Files:**
- Modify: `tests/test_instance_number_labels.py`
- Modify: `interactive_web.py` in `AnnotatorSession.render_frame()` and adjacent rendering helpers

**Interfaces:**
- Consumes: `view: np.ndarray`, `instances: list[InstanceRecord]`, and optional `current_mask: np.ndarray | None`.
- Produces: `_draw_instance_number_tags(view, instances, current_mask) -> None`, mutating only the frame being rendered.

- [ ] **Step 1: Write the failing annotated/original rendering test**

```python
from pathlib import Path

import cv2
import numpy as np

from interactive_web import AnnotatorSession, ImageSessionState, InstanceRecord


def test_instance_numbers_render_only_in_annotation_mode() -> None:
    image_path = Path("sample.png")
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[6:12, 44:50] = 1
    base = np.full((96, 96, 3), 40, dtype=np.uint8)

    session = AnnotatorSession.__new__(AnnotatorSession)
    session.images = [image_path]
    session.current_idx = 0
    session.base_bgr = base.copy()
    session.states = {
        str(image_path): ImageSessionState(
            instances=[InstanceRecord(label="M", mask=mask, score=1.0)]
        )
    }
    session.current_mask = None
    session.current_box = None

    annotated = cv2.imdecode(
        np.frombuffer(session.render_frame(show_annotations=True), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    original = cv2.imdecode(
        np.frombuffer(session.render_frame(show_annotations=False), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    assert np.array_equal(original, base)
    changed_outside_mask = np.any(annotated != base, axis=2) & ~mask.astype(bool)
    assert changed_outside_mask.any()
```

- [ ] **Step 2: Run the rendering test and verify RED**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest tests/test_instance_number_labels.py::test_instance_numbers_render_only_in_annotation_mode -q
```

Expected: FAIL because annotated rendering currently changes pixels only inside the mask.

- [ ] **Step 3: Implement compact rounded tags**

Add `_draw_instance_number_tags` that builds the occupied union from every confirmed mask plus `current_mask`, calculates a compact text-dependent tag size using `cv2.getTextSize`, calls `_pick_instance_tag_rect`, blends a dark navy rounded rectangle at approximately 78% opacity, and centers a white one-based digit. Track each tag rectangle so later tags cannot cover earlier tags.

At the end of the existing `if show_annotations:` block in `render_frame()`, call:

```python
self._draw_instance_number_tags(view, self._instances(), self.current_mask)
```

- [ ] **Step 4: Run both new tests and verify GREEN**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest tests/test_instance_number_labels.py -q
```

Expected: `2 passed`.

- [ ] **Step 5: Run regression and syntax verification**

Run:

```powershell
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m compileall -q main.py interactive_web.py src
& 'C:\Users\USER\anaconda3\envs\SnapSeg-main\python.exe' -m pytest -q
```

Expected: compilation succeeds and the full pytest suite passes.

- [ ] **Step 6: Verify the browser behavior**

Open the local app, load an image with multiple confirmed instances, and verify that the small tags match the right-hand list. Press Space and verify that masks and numbers disappear together; press Space again and verify both return.
