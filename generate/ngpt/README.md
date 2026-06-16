# nGPT CharLM

An architecture-matched replacement for `generate/charlm.py` using
[lucidrains/nGPT-pytorch](https://github.com/lucidrains/nGPT-pytorch).

It deliberately imports the existing data loader and preserves the exact
`<SOL>label<SEP>art<EOA>` training stream. Outputs live under `artifacts/`; the
baseline `generate/ckpt.pt` is never modified.

The first run is trained remotely on `ath-ms-7a72` in an isolated directory and
virtual environment. Its artifacts are copied back here after completion.

Instrumented runs preserve fixed-prompt, fixed-seed samples every 250 steps.
`render_progress.py` turns those honest milestones into an annotated GIF, MP4,
and contact sheet. Every frame includes the architecture, parameter count,
dataset, optimizer, context, GPU, elapsed time, and training step.

```bash
python train_ngpt.py train --steps 2500 --max-minutes 30
python train_ngpt.py sample --label "a cat"
python render_progress.py --artifacts artifacts-progress
```
