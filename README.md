# ASCII Tribe Lab

Controlled experiments applying TRIBE v2's visual, audio, and language fusion
pipeline to ASCII art.

Start with [AGENTS.md](AGENTS.md). It contains the recovered architecture,
canonical TPU artifacts, ASCII corpus findings, control variables, experiment
matrix, and immediate implementation target.

## Minimal gallery

Browse 12 complete, native-dimension artworks at a time:

```bash
python3 scripts/serve_gallery.py
```

Then open <http://127.0.0.1:8050>. The gallery preserves source whitespace and
line breaks. Oversized artworks scroll inside their cards; they are not cropped
or resized.

All three historical gallery interfaces are preserved separately in
[`galleries/`](galleries/README.md).
