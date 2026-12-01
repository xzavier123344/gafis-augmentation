# Method alignment

| Manuscript mechanism | Implementation |
|---|---|
| Complete weight grid in a frozen priority order, with optional precomputed override | `pilot_weight_order.json`, `costsearch/search.py` |
| Three-term global J with original n-2 | `costsearch/weights.py` |
| Fixed stratified native operation counts | `finalopt/native.cpp`, `finalopt/sampling.py`, `finalopt/cost.py` |
| Original-index positive calibration and held-out calibration blocks | `finalopt/calibration.py` |
| Weight-wise nominations over unexpanded states and priority-ordered, distinct parent batches | `select_parents` and `adaptive_search` in `costsearch/search.py` |
| Native routing-prefix region boundaries | `finalopt/native.cpp`, `finalopt/prepare_native.py` |
| Left-endpoint gap ownership and bounded allocation | `finalopt/proposals.py` |
| Add, Remove, Reallocate, and Relocate | `proposal_recipes` and `OperationEngine` in `costsearch/search.py` |
| Feasible, uncached candidates receive full native construction | `CaseSearch.trial` in `finalopt/driver.py` |
| All valid evaluated states remain in the pool. Expanded-state set records completed batches. | `CaseSearch.trial` and `adaptive_search` |
| Stop on exhaustion of unexpanded states, rounds, or resources | `adaptive_search` |
| Best evaluated state by J for every weight | `record_policies` |
| Final correctness check and timing after search | `costsearch/measurement.py` |

The bundled order has 45 pairs for each target index. It places
`(0.1, 0.2)` first for ALEX, `(0.025, 0.2)` first for LIPP, and
`(0.025, 0.025)` first for PGM. The remaining pairs retain their prior
relative order. This puts the LIPP and PGM designated pairs ahead of their
measured leaders in Figure 4. The main search reads the order as input.
Use `--weight-order` to supply a compatible precomputed order. The
archived 15-dataset augmentation results reflect the search configuration
used for those experiments.

In the main search, the original and feasible seeds form a shared pool.
GaFiS influences the objective, which controls which evaluated states
are nominated for expansion. A parent's routing and cost profiles guide
construction of its proposals. For Add, regions are mapped to the parent
augmentation and allocation covers the increment. Reallocate uses the
original gaps and weights each region by its eligible gap count. Relocate
preserves the parent's regional counts. Remove retains existing auxiliary
keys at evenly spaced auxiliary ranks. The two placement generators
determine actual auxiliary key values.

Feasibility and the physical-state cache precede index construction.
Valid evaluated children enter the pool even when their objective value
is worse than their parent's. Search makes the next batch from the
unexpanded states, including after a completed batch with no new valid
states. A resource interruption can leave a pending recipe in the
checkpoint. The pool retains successful evaluations in interrupted rounds.

The artifact records all 45 final objective selections per index/dataset.
Main-experiment timing measures the original and the minimum-J endpoint
of the first pair in the loaded order, sharing the measurement if both
are the same physical state. The Google cpp-btree worker provides a
paired timing reference. Gap and SSE remain the two proposal generators.
The main-search pseudocode is in `algorithm.tex`.
