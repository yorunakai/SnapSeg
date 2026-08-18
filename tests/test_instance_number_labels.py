from pathlib import Path

import cv2
import numpy as np

from interactive_web import AnnotatorSession, ImageSessionState, InstanceRecord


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
