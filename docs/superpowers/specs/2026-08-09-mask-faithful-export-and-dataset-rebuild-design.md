# Mask-Faithful Export and Dataset Rebuild Design

## Goal

Make each confirmed per-instance Mask PNG the authoritative annotation for group1, group2, and
group3. Rebuild COCO, YOLO segmentation, and the flat training datasets without relabeling or
altering those Mask PNGs, then perform a full image and defect integrity review.

## Scope

- Inputs:
  - `outputs/group1_interactive`
  - `outputs/group2_interactive`
  - `outputs/group3_interactive`
- Authoritative data: the final per-image subdirectories and their `*_mask_<index>_<class>.png`
  files.
- Ignored as annotation authority: `autosave`.
- Classes and global IDs: `M=0`, `P=1`, `S=2`.
- Existing Mask PNG bytes must not be modified.
- The already-approved removal of `group3/temp4016 #3 M` remains in effect.

## Export Semantics

### Polygon extraction

`AnnotationExporter` will stop applying lossy `cv2.approxPolyDP` simplification. It will use the
lossless raster boundary returned by `cv2.findContours(..., cv2.CHAIN_APPROX_SIMPLE)`. This removes
redundant collinear boundary points without changing the filled pixel region.

The existing polygon-epsilon input will no longer affect exported geometry. Compatibility may be
retained at the API boundary, but no positive epsilon may cause annotation loss or shape changes.

### COCO

- Masks that can be represented exactly as simple exterior polygons will use polygon
  `segmentation`.
- Masks with interior holes or degenerate one/two-pixel components will use standard COCO RLE so
  the COCO segmentation remains pixel-exact.
- COCO `area` and `bbox` will be recomputed from the Mask, rather than retaining a prompt box.
- Each COCO annotation must correspond to exactly one final Mask PNG.

### YOLO segmentation

- YOLO coordinates will be generated from unsimplified Mask contours.
- Valid polygon-representable Masks must rasterize back to the original Mask exactly at source
  resolution.
- Standard YOLO polygon labels cannot exactly encode interior holes or one/two-pixel components.
  Those seven known M/P cases will retain the closest legal exterior polygon and will be listed in
  the final exception report. Their authoritative Mask and exact COCO RLE remain unchanged.
- No valid S Mask may produce an empty YOLO label.
- If one Mask has multiple non-degenerate connected exterior components, the review must identify
  that YOLO represents them as multiple polygon rows. No silent merging or deletion is allowed.

## Existing Data Rebuild

For every per-image directory:

1. Read annotations in current instance order.
2. Match annotation index and class to its Mask filename.
3. Reject missing, corrupt, empty, or ambiguous Mask matches before replacing output files.
4. Regenerate `annotations_coco.json`, `labels_yolo_seg/<stem>.txt`,
   `classes_yolo_seg.txt`, `labels_yolo_bbox/<stem>.txt`, and `classes_yolo_bbox.txt`.
5. Preserve the original Mask PNGs unchanged.

The rebuild must be staged and validated before replacing existing generated files. A failure in
one image must stop the replacement phase and report the image instead of leaving mixed old/new
outputs.

## Dataset Rebuild

Each group dataset will be reconstructed from its verified per-image final output, not updated
incrementally.

- Exactly one dataset image and one label file per source image.
- Stable dataset names derived from the source stem without retaining legacy path-hash duplicates.
- `classes.txt` contains exactly `M`, `P`, `S` in that order.
- `dataset.yaml` declares `nc: 3` and `names: [M, P, S]`.
- Every label class ID must be 0, 1, or 2.
- No unknown images, missing pairs, stale copies, or duplicate source samples.
- `val` and `test` remain empty unless the existing workflow explicitly assigns samples to them.

## Tests

Regression tests will be written before production changes and must demonstrate the current
failure first.

- A long thin Mask that collapses under epsilon simplification exports a non-empty, pixel-faithful
  polygon.
- Normal M/P masks remain valid and pixel-faithful.
- COCO bbox and area are derived from the Mask.
- A Mask with an interior hole exports exact COCO RLE.
- A one/two-pixel component does not corrupt the export and is reported as a YOLO limitation.
- Class remapping is globally fixed to `M=0`, `P=1`, `S=2`.
- Dataset reconstruction removes duplicate and unknown legacy samples.
- A failed staged rebuild does not partially replace generated output.

## Final Review and Acceptance Criteria

The final report will cover group1, group2, and group3 separately and combined.

- Source image count equals final per-image directory count.
- Missing source images: 0.
- Extra final image directories: 0.
- Missing, corrupt, or empty authoritative Masks: 0.
- Annotation count equals Mask count for every image.
- Empty S COCO segmentation: 0.
- Empty S YOLO output: 0.
- Polygon-representable Mask/COCO and Mask/YOLO IoU: 1.0 at source resolution.
- All COCO bbox and area values match their Masks.
- Dataset has exactly one image/label pair per source image.
- Dataset unknown, stale, and duplicate samples: 0.
- Dataset class IDs are limited to 0, 1, and 2 with the agreed global mapping.
- Highly overlapping potential duplicate defects are reported for review rather than deleted.
- Multi-component YOLO instances and the seven unavoidable hole/tiny-component limitations are
  explicitly listed.
- Automated tests pass, and the exporter/data-rebuild code receives a focused code review.

## Safety and Recovery

- Never modify or delete final Mask PNGs.
- Build replacement JSON/TXT/dataset artifacts in staging directories.
- Validate staged artifacts before replacing generated outputs.
- Keep replacement limited to generated COCO, YOLO, and dataset files within the three named group
  directories.
- Do not modify autosave.
