# recurrent-circuits

When does recurrence become an algorithm? Convergence dynamics vs. step-indexed
computation in weight-tied looped transformers. ICLR 2027 project.

## Core question

A weight-tied looped transformer applies the same block T times. Three
mechanistic regimes are possible a priori:

1. **Shortcut / refiner** — the answer is computed in O(1) loops (or refined
   toward a fixed point); extra loops are slack.
2. **Scan** — loop k performs level-k of a parallel (associative-scan style)
   composition; convergence time grows like log n.
3. **Serial** — loop t performs algorithm step t; convergence time grows like n.

Free end-to-end training appears to *select* the convergence/refiner regime
whenever the task admits a shortcut (TC0). The selection-boundary hypothesis:
step-indexed computation appears only when task hardness (NC1-complete S5 word
problem), the input schedule (streaming release), or supervision imposes it.

## Primary instrument: tau(n, i)

`tau(n, i)` = first loop at which the decoded label at position i stabilizes to
its final value. Class signatures: flat in n = shortcut; ~log2 n = scan; ~n =
serial. Measures the *head* of the loop trajectory — single-step skip
retention and cross-step similarity metrics provably saturate at the tail
(fixed points are idempotent), which is why the pilot's KG2 metrics could not
discriminate.

## Layout

- `code/` — task generators (parity/carry, S5/S4/Z60 prefix product,
  streaming variants), weight-tied looped transformer, curriculum trainer,
  intervention battery (tau, frontier-resolved skip curves, Jacobian
  alignment), population-level analysis.
- `results/pilot/` — 64-model pilot (parity + carry x inject x pos x
  T-schedule x 4 seeds): KG1 PASS (generalization variance incl. seed-only),
  KG2 saturated (all cross-step similarity metrics blind to generalization).
- `results/stage2/` — S5/S4/Z60 x scale {s,m,l} x seeds + streaming positive
  controls; tau scaling and frontier interventions.

Experiments run on 8x RTX 3090. Paper source lives in Overleaf (tongLab
`arxiv/papers/` submodule).
