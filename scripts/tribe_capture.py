#!/usr/bin/env python3
"""Instrumented TRIBE run: save final predictions AND the intermediate
representations (per-modality V-JEPA2/audio/text features + the fused state)
to a single npz, so they can be experimented on without re-running.

Runs on ath-ms-7a72 in ~/tribe-local/.venv. Usage:
  python3 tribe_capture.py <media.mp4> <out.npz>
"""
import sys, json
import numpy as np, torch
from tribev2 import TribeModel
from tribev2.vjepa_cuda import install_vjepa2_cuda_offload

LOCAL_PROFILE = {
    "data.text_feature.device": "cpu", "data.text_feature.batch_size": 1,
    "data.image_feature.image.device": "cuda", "data.image_feature.image.batch_size": 1,
    "data.video_feature.image.device": "cuda", "data.video_feature.image.batch_size": 1,
    "data.audio_feature.device": "cuda",
}
media, out = sys.argv[1], sys.argv[2]
install_vjepa2_cuda_offload()
model = TribeModel.from_pretrained("facebook/tribev2", cache_folder="./cache",
                                   device="cpu", config_update=LOCAL_PROFILE)
events = model.get_events_dataframe(video_path=media)
if torch.cuda.is_available():
    torch.cuda.empty_cache(); model._model.to("cuda")

# wrap the fusion step to capture per-modality features + fused output
inner = model._model
orig = inner.aggregate_features
cap = {"feats": {}, "fused": []}
def wrapped(batch):
    fused = orig(batch)
    for mod in list(batch.data.keys()):
        if mod in inner.feature_dims:
            cap["feats"].setdefault(mod, []).append(
                batch.data[mod].detach().cpu().to(torch.float32).numpy())
    cap["fused"].append(fused.detach().cpu().to(torch.float32).numpy())
    return fused
inner.aggregate_features = wrapped

preds, segments = model.predict(events)

arrays = {"pred": preds.astype("float32")}
# concatenate captured tensors along the batch/time axis where possible
for mod, lst in cap["feats"].items():
    try:
        arrays[f"feat_{mod}"] = np.concatenate(lst, axis=0) if len(lst) > 1 else lst[0]
    except Exception:
        arrays[f"feat_{mod}"] = lst[0]
if cap["fused"]:
    try:
        arrays["fused"] = np.concatenate(cap["fused"], axis=0) if len(cap["fused"]) > 1 else cap["fused"][0]
    except Exception:
        arrays["fused"] = cap["fused"][0]
meta = {"media": media, "modalities": list(cap["feats"].keys()),
        "n_segments": len(segments), "shapes": {k: list(v.shape) for k, v in arrays.items()}}
arrays["meta"] = np.array(json.dumps(meta))
np.savez_compressed(out, **arrays)
print("SHAPES", json.dumps(meta["shapes"]))
