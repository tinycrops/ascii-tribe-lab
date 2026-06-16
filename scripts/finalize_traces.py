#!/usr/bin/env python3
"""After the capture batch, re-index the manifest so every tribe record reflects
its actual contents (pred / fused / feat_*). Run from lab root."""
import glob, json
import numpy as np
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import trace_store as ts

for f in sorted(glob.glob(str(ts.ROOT / "tribe" / "*" / "*.npz"))):
    p = Path(f); subject, artifact = p.parent.name, p.stem
    z = np.load(f, allow_pickle=True)
    shapes = {k: list(z[k].shape) for k in z.files if k != "meta"}
    ts.register(subject, artifact, tribe=str(p.relative_to(ts.ROOT)), tribe_shapes=shapes)
print("re-indexed manifest from captured npzs\n")
ts.summary()
