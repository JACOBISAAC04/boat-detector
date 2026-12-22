# AI use

Each entry: what AI wrote, and how it was checked.

| Date | What AI (Claude Code) wrote | How it was checked |
|---|---|---|
| 2026-12-22 | `.gitignore`, `.gitattributes`, the first entries in `docs/` | `git check-ignore` on sample paths |
| 2026-12-22 | Signature and tests for `iou` in `detector/boxes.py`; Jacob writes the function body | Expected values worked out by hand; tests seen failing before the function existed |
