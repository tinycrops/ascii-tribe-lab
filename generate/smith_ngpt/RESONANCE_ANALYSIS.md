# Harmonic and factorized resolution experiment

## Hypothesis

ASCII art contains repeated spatial cadence from columns, rows, newlines, and
art boundaries. A positional encoding whose frequencies align with common row
strides might represent that structure better than standard logarithmic RoPE.

"Factorial resolution" was tested in two concrete ways:

1. nGPT normalization split into 1, 4, or 8 hyperspheres.
2. RoPE frequencies defined as harmonics and subharmonics of candidate row
   periods 24, 30, 32, 36, and 40.

No claim about physical resonance or cymatics was assumed by the experiment.

## Measurement alignment

The original aggregate next-character loss mixed labels, artwork, newlines, and
end markers. This experiment separately measured:

- label loss
- complete art-region loss
- visible glyph loss
- newline loss
- end-of-art marker loss
- visible glyph loss at every canvas column

The first 90% of complete framed examples trained the models. The next 5%
formed the tuning partition and the final 5% formed a confirmation partition.
Each evaluation used 400 complete examples rather than arbitrary stream crops.

All compared models had 3,180,253 parameters and used identical initialization,
training minibatches, optimizer, schedule, and 350 updates within a seed.

## Factorization result

More hyperspheres were harmful in the broad sweep:

| Configuration | Tune art loss |
|---|---:|
| one hypersphere | 1.1140 |
| four hyperspheres | 1.1557 |
| eight hyperspheres | 1.1769 |

The grouped models learned quickly at the beginning but plateaued higher. There
is no improvement from this interpretation of factorial resolution.

## Frequency sweep

On the tuning seed, every tested harmonic profile beat standard RoPE. Period 30
was selected:

| Profile | Tune art loss |
|---|---:|
| period 30 | 1.0909 |
| period 32 | 1.0992 |
| period 36 | 1.1022 |
| period 24 | 1.1043 |
| period 40 | 1.1092 |
| standard RoPE | 1.1140 |

On that seed's untouched confirmation set, period 30 improved:

- art loss by `0.02665`
- glyph loss by `0.01545`
- newline loss by `0.25266`
- end-of-art loss by `0.29160`

## Replication

Period 30 and standard RoPE were then retrained with two fresh seeds.

Negative deltas favor period 30:

| Run | Art delta | Glyph delta | Newline delta | End-of-art delta |
|---|---:|---:|---:|---:|
| selection seed | -0.02665 | -0.01545 | -0.25266 | -0.29160 |
| fresh seed 1 | +0.00040 | -0.00113 | +0.06718 | -0.29247 |
| fresh seed 2 | +0.01114 | +0.00990 | +0.05975 | -0.17497 |

The broad art improvement did not replicate:

- art loss improved in 1 of 3 runs
- glyph loss improved in 2 of 3 runs
- newline loss improved in 1 of 3 runs

End-of-art timing improved in all 3 runs, with a mean delta of `-0.2530`.

## Interpretation

There is evidence for a narrow positional-boundary effect, not a general
cymatic improvement.

Harmonic RoPE appears better at recognizing when the artwork's global extent is
complete. It does not reliably improve local glyph prediction, row termination,
semantic conditioning, or visual recognizability at this training scale.

The corpus has no single row resonance. Widths and line strides are broadly
distributed across approximately 20 to 40 columns. A fixed period therefore
helps some layouts and conflicts with others.

The next architecture should use explicit two-dimensional positions:

- reset column phase after every newline
- advance row phase at every newline
- encode row and column with separate rotary channels
- optionally condition frequencies on declared or inferred canvas width

That tests spatial alignment directly. It is more defensible than searching for
one universal resonant frequency in a variable-width corpus.
