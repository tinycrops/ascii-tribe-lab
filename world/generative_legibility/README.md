# Generative Legibility Contact Assay

This isolated experiment turns ASCII generation quality into embodied behavior.
It does not alter `world/touch_cat/`.

The cat target is replaced by one of:

- the untouched Apehex benchmark cat
- the same cat passed through a controlled grid-resolution bottleneck
- a fixed-seed sample from a recorded generator checkpoint

A frozen bank of projected templates from the pristine Apehex cat receives only
the first-person ASCII frame and controls the same turn/forward actions as Touch
Cat. The first reported arm keeps Touch Cat's calibrated `0.999` glyph-tensor
identity threshold. The authoritative first-contact predicate provides the
outcome.

This establishes the measurement loop:

`generator checkpoint -> target canvas -> visual policy -> contact success`

It is currently a strict identity-preservation smoke test, not an open-category
cat judge and not a claim that the controller itself is reinforcement-learned.
A later learned semantic detector can broaden the reward while retaining this
exact-template arm as a calibrated control.

Run:

```bash
python3 -m world.generative_legibility.tests
python3 -m world.generative_legibility.assay
python3 -m world.generative_legibility.render
ffmpeg -y -framerate 8 -i world/generative_legibility/artifacts/frames/%04d.png \
  -c:v libx264 -pix_fmt yuv420p world/generative_legibility/artifacts/legibility_contact_assay.mp4
```
