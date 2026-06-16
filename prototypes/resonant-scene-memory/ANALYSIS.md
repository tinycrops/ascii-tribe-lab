# RFSM V1 Analysis

## Result

The retained conservative RFSM arm improved exact `touch the cat` success on
the held-out seeds:

| Policy | Development 0-39 | Held out 40-79 | Held-out wrong contacts |
|---|---:|---:|---:|
| exact ASCII template | 80.0% | 77.5% | 0 |
| explicit filter | 82.5% | 80.0% | 0 |
| resonant factorized memory | 92.5% | 82.5% | 1 |

Successful held-out RFSM episodes averaged 23.3 steps versus 22.1 for the exact
template. RFSM therefore traded a small increase in success for slightly longer
paths and one incorrect contact.

## What Changed Behavior

The original exact detector rejects many distant cats whose best projected
template score is between `0.959` and `0.994`, below its `0.999` gate.

The retained policy is conservative:

1. Preserve exact-template actions and its ten-step visual lock.
2. If no exact detection occurs after one 24-turn scan, enable relaxed evidence.
3. Bind goal identity, bearing, and projected width in complex phasor codes.
4. Reject one-step scale collapses that contradict the previous near-target
   projection.
5. Continue briefly from path-integrated bearing when the target disappears.

This recovers development seed 2 in 48 steps. The exact policy times out at 90.

## Negative Result Preserved

The first unconstrained implementation activated relaxed resonant evidence from
the first frame. It overfit development and degraded held-out behavior:

| Policy | Development | Held out |
|---|---:|---:|
| exact ASCII template | 80.0% | 77.5% |
| unconstrained explicit filter | 0.0% | 0.0% |
| unconstrained RFSM | 85.0% | 65.0% |

Tiny projected templates generated high accidental matches. The useful lesson
was not that resonance fixed perception, but that top-down evidence needs a
conservative activation contract and temporal consistency checks.

## Interpretation

This experiment supports a narrow claim:

> Factorized recurrent recovery can add value after a strong exact recognizer
> fails, while leaving its reliable operating region untouched.

It does not yet establish that phasor binding is better than a conventional
filter. The held-out difference is one episode out of 40, and the showcased
seed is recovered by both memory policies.

The next decisive test should replace the hand-coded scale-transition check
with matched implementations:

- Bayesian categorical filter
- discrete resonator
- FOAM continuous-time dynamics
- GRU belief state

All should share the same candidate evidence, controller, restart budget, and
wall-clock allowance. Add explicit blank-frame and action-noise interventions
so path-integration accuracy can be measured rather than inferred from task
success alone.

## Reproduction

```bash
python3 prototypes/resonant-scene-memory/tests.py
python3 prototypes/resonant-scene-memory/evaluate.py
python3 prototypes/resonant-scene-memory/render.py
```

See `artifacts/index.html` for the report and animation.

