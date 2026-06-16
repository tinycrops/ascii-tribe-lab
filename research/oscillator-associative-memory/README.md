# Oscillator Associative Memory Research Archive

This archive reviews the literature behind Bruno Olshausen and Christopher
Kymn's talk, *Oscillator associative memories for high-capacity,
compositional inference*, and maps it onto ASCII Tribe Lab.

Files:

- `LITERATURE_REVIEW.md`: paper-by-paper findings, limits, and project relevance.
- `APPLICATION.md`: a concrete, ablatable application to `touch the cat`.
- `sources.json`: machine-readable publication metadata and source URLs.

The proposed application is **Resonant Factorized Scene Memory (RFSM)**:

```text
noisy ASCII observation
    -> candidate entity / pose / bearing / depth factors
    -> bound complex scene code
    -> iterative resonator or FOAM inference
    -> persistent object-centric belief
    -> ordinary navigation policy
```

RFSM is not authoritative world state and does not receive privileged entity
coordinates. It is an agent-side hypothesis about what is visible and where.
Task success remains determined by the exact environment predicate.

