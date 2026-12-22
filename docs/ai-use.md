# AI use

Each entry: what AI wrote, and how it was checked.

| Date | What AI (Claude Code) wrote | How it was checked |
|---|---|---|
| 2026-12-22 | `.gitignore`, `.gitattributes`, the first entries in `docs/` | `git check-ignore` on sample paths |
| 2026-12-22 | All of `iou` in `detector/boxes.py` and its five tests | Tests run and seen failing before the function was written, then passing. Claude chose the expected values from simple box arithmetic |
| 2026-12-22 | All of `detector/letterbox.py` and its tests | Round trip on four image shapes: a drawn rectangle comes back within one model pixel. Removing the padding step on purpose makes the tests fail |
| 2026-12-22 | All of `scripts/export_onnx.py` and `training/export.Dockerfile` | The script feeds one random image to PyTorch and ONNX and compares outputs: largest difference 0.005. The file also loads in ONNX Runtime on Windows |
| 2026-12-22 | `nms` and `iou_with_all` in `detector/boxes.py`, all of `detector/model.py` and `detector/draw.py`, and their tests | Unit tests. Also compared once with Ultralytics on its two sample photos (person and bus classes, confidence 0.25 and 0.01): same number of boxes, worst corner difference 0.001 pixels. One annotated image checked by eye by Claude |
