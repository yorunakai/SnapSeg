from pathlib import Path
import threading
from typing import get_type_hints

from fastapi import HTTPException
import numpy as np
import pytest

from interactive_web import AnnotatorSession, ImageSessionState, build_app


def make_session(width: int = 20, height: int = 16) -> AnnotatorSession:
    session = AnnotatorSession.__new__(AnnotatorSession)
    image_path = Path("polygon_sample.png")
    session.images = [image_path]
    session.current_idx = 0
    session.class_idx = 0
    session.class_list = ["S"]
    session.base_bgr = np.zeros((height, width, 3), dtype=np.uint8)
    session.states = {str(image_path): ImageSessionState(instances=[])}
    session.points = [(2.0, 2.0)]
    session.point_labels = [1]
    session.current_box = (1.0, 1.0, 4.0, 4.0)
    session.sam_mask = np.ones((height, width), dtype=np.uint8)
    session.current_mask = None
    session.current_mask_source = None
    session.current_brush_radius = None
    session._last_brush_xy = None
    session._last_brush_erase = None
    session._brush_base_mask = None
    session._brush_base_source = None
    session._brush_undo_stack = []
    session._brush_stroke_active = False
    session.last_score = 0.0
    session.last_latency_ms = 0.0
    session._write_autosave_if_dirty = lambda: None
    return session


def test_set_polygon_rasterizes_and_replaces_prompt_state() -> None:
    session = make_session()

    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])

    assert session.current_mask is not None
    assert session.current_mask.dtype == np.uint8
    assert session.current_mask[5, 5] == 1
    assert session.current_mask[0, 0] == 0
    assert session.current_mask_source == "polygon"
    assert session.last_score == 1.0
    assert session.points == []
    assert session.point_labels == []
    assert session.current_box is None
    assert session.sam_mask is None


def test_set_polygon_clamps_coordinates_and_ignores_consecutive_duplicates() -> None:
    session = make_session(width=10, height=8)

    assert session.set_polygon([(-4, -3), (-4, -3), (30, -3), (30, 30), (-4, 30)])

    assert session.current_mask is not None
    assert session.current_mask.shape == (8, 10)
    assert np.all(session.current_mask == 1)


def test_set_polygon_rejects_invalid_geometry_without_changing_current_mask() -> None:
    session = make_session()
    original = np.zeros((16, 20), dtype=np.uint8)
    original[1, 1] = 1
    session.current_mask = original.copy()
    session.current_mask_source = "mask_auto"

    assert not session.set_polygon([(1, 1), (4, 4)])
    assert np.array_equal(session.current_mask, original)
    assert session.current_mask_source == "mask_auto"

    assert not session.set_polygon([(1, 1), (4, 4), (8, 8)])
    assert np.array_equal(session.current_mask, original)
    assert session.current_mask_source == "mask_auto"


def test_polygon_confirms_with_polygon_source_and_brush_undo_restores_it() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    assert session.current_mask is not None
    polygon_mask = session.current_mask.copy()

    assert session.brush(5, 5, 2, erase=True)
    assert session.current_mask_source == "brush"
    session._brush_stroke_active = False
    session.do_action("undo")
    assert session.current_mask_source == "polygon"
    assert np.array_equal(session.current_mask, polygon_mask)

    assert session.confirm()
    assert session.states[str(session.current_image)].instances[0].bbox_source == "polygon"


def test_undo_cancels_closed_unconfirmed_polygon_after_brush_undo() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    assert session.current_mask is not None
    polygon_mask = session.current_mask.copy()

    assert session.brush(5, 5, 2, erase=True)
    session._brush_stroke_active = False
    session.do_action("undo")
    assert session.current_mask_source == "polygon"
    assert np.array_equal(session.current_mask, polygon_mask)

    session.do_action("undo")
    assert session.current_mask is None
    assert session.sam_mask is None
    assert session.current_mask_source is None
    assert session.current_brush_radius is None
    assert session._last_brush_xy is None
    assert session._last_brush_erase is None
    assert session._brush_base_mask is None
    assert session._brush_base_source is None
    assert session._brush_undo_stack == []
    assert session._brush_stroke_active is False
    assert session.last_score == 0.0
    assert session.last_latency_ms == 0.0
    assert session.states[str(session.current_image)].instances == []


def test_undo_does_not_remove_confirmed_polygon_instance() -> None:
    session = make_session()
    assert session.set_polygon([(2, 2), (12, 2), (12, 10), (2, 10)])
    assert session.confirm()
    assert len(session.states[str(session.current_image)].instances) == 1

    session.do_action("undo")

    assert len(session.states[str(session.current_image)].instances) == 1


class EndpointSession:
    def __init__(self, accept: bool) -> None:
        self.lock = threading.Lock()
        self.accept = accept
        self.received: list[tuple[float, float]] | None = None

    def set_polygon(self, points: list[tuple[float, float]]) -> bool:
        self.received = points
        return self.accept

    def state(self) -> dict:
        return {"ready": True, "has_mask": self.accept}


def _polygon_endpoint(session: EndpointSession):
    app = build_app(session)  # type: ignore[arg-type]
    return next(
        route.endpoint for route in app.routes if getattr(route, "path", "") == "/api/polygon"
    )


def test_polygon_endpoint_forwards_points_and_rejects_invalid_geometry() -> None:
    accepted = EndpointSession(accept=True)
    accepted_endpoint = _polygon_endpoint(accepted)
    request_type = get_type_hints(accepted_endpoint)["data"]
    response = accepted_endpoint(
        request_type(points=[{"x": 1, "y": 2}, {"x": 8, "y": 2}, {"x": 4, "y": 9}])
    )
    assert response.status_code == 200
    assert accepted.received == [(1.0, 2.0), (8.0, 2.0), (4.0, 9.0)]

    rejected_endpoint = _polygon_endpoint(EndpointSession(accept=False))
    request_type = get_type_hints(rejected_endpoint)["data"]
    with pytest.raises(HTTPException) as exc_info:
        rejected_endpoint(
            request_type(points=[{"x": 1, "y": 1}, {"x": 2, "y": 2}, {"x": 3, "y": 3}])
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Polygon must contain at least three non-collinear points."
