# Polygon Shortcut and Asset Refresh Design

## Problem

The Polygon button works in a fresh browser, but an existing tab can show the new button while
still executing an older cached `/web/app.js`. The current HTML uses an unversioned script URL and
the root response does not prohibit caching. In that mixed state, the old `setMode()` treats
`polygon` as Point mode, so clicking Polygon appears to do nothing.

## Shortcut behavior

- Add `G` as the default **Toggle Polygon Mode** shortcut.
- Pressing `G` in Point, Box, or Brush switches to Polygon.
- Pressing `G` while Polygon is active switches back to Point.
- Keep all existing shortcuts unchanged, including `P` for previous class.
- Register the action in the existing customizable shortcut system and expose its English and
  Traditional Chinese labels.
- Add `G` to the visible Shortcuts panel and both README/control documents.

## Asset refresh behavior

- Change the root endpoint to return an explicit `HTMLResponse` with `Cache-Control: no-store`.
- Before returning the HTML, append each asset file's modification timestamp to the local
  stylesheet and JavaScript URLs, for example `/web/app.js?v=1786078257000000000`.
- Generate versions from `Path.stat().st_mtime_ns`, so future edits automatically create a new URL
  without manually updating a build number.
- Keep FastAPI static-file serving unchanged; query strings do not affect the resolved asset path.

## Scope

- No changes to Polygon geometry, Confirm/Save behavior, annotation data, exporters, or output
  formats.
- No new dependency and no reassignment of existing shortcuts.
- Point remains the initial mode.

## Testing

- A frontend contract test verifies `G`, `togglePolygonMode()`, shortcut registration, visible help,
  and both locale labels.
- A root-page test verifies `Cache-Control: no-store` and timestamped CSS/JS URLs.
- Existing Polygon, shortcut, backend, exporter, and packaging tests must continue to pass.
- A real-browser check verifies both the Polygon button and `G` toggle the active mode.
