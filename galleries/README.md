# Archived Gallery Versions

These are three separate snapshots of the ASCII gallery interfaces created on
June 13, 2026.

| Version | Purpose | Default URL |
| --- | --- | --- |
| `01-atlas` | Full corpus atlas and legacy 32x32 crop browser | <http://127.0.0.1:8051> |
| `02-crop-lab` | Hand crop labeling and 12-up crop review | <http://127.0.0.1:8052> |
| `03-minimal` | Minimal 12-up complete-artwork gallery | <http://127.0.0.1:8053> |

Start all three:

```bash
python3 galleries/run_all.py
```

Or start one version:

```bash
python3 galleries/01-atlas/scripts/serve_gallery.py
python3 galleries/02-crop-lab/scripts/serve_gallery.py
python3 galleries/03-minimal/scripts/serve_gallery.py
```

The artwork database and legacy crop arrays remain in their canonical external
locations. Crop Lab writes labels to
`galleries/02-crop-lab/manifests/crop_labels.db`.
