from pathlib import Path
import re

from fastapi.responses import HTMLResponse

from interactive_web import build_app


ROOT = Path(__file__).resolve().parents[1]


def _root_endpoint():
    app = build_app(object())  # The root route does not access the annotation session.
    return next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/")


def test_root_page_disables_cache_and_versions_local_assets() -> None:
    response = _root_endpoint()()

    assert isinstance(response, HTMLResponse)
    assert response.headers["cache-control"] == "no-store"
    html = response.body.decode("utf-8")
    css_version = (ROOT / "web" / "styles.css").stat().st_mtime_ns
    js_version = (ROOT / "web" / "app.js").stat().st_mtime_ns
    assert f'href="/web/styles.css?v={css_version}"' in html
    assert f'src="/web/app.js?v={js_version}"' in html
    assert len(re.findall(r"[?&]v=\d+", html)) == 2
