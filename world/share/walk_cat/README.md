# Walk Cat share exports

Derived from `world/walk_cat.html` through the same `world.walk.render_walk`
function. The original page, source avatar, measured perception values, and
renderer are unchanged.

- `walk_cat_share.mp4`: broadly shareable H.264 video
- `walk_cat_share.gif`: looping animated image
- `walk_cat_contact_sheet.png`: six-frame visual summary

The animation walks forward, holds at the recognition horizon, and reverses for
a clean loop. Its measurements are unchanged: 52 source frames are `uncanny`
and the final four are `alive`.

Regenerate:

```bash
python3 world/share/walk_cat/export_walk_cat.py
```
