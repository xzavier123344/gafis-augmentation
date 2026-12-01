# GaFiS-guided Adaptive Key Augmentation

This artifact implements shared-weight adaptive augmentation for ALEX, LIPP, and
PGM. Each candidate is constructed using the target index's native builder.
The global objective combines frozen estimates from native lookup-operation
counts, retained index allocation, and the unnormalized GaFiS sum. The main
search uses a frozen weight order to select parents from a shared pool of
evaluated states.

## Build and verify

Use Python with the packages in `requirements.txt` and a C++17 compiler.
The default native compilation flags are `-O3 -DNDEBUG -march=native -pthread`.
Pinned third-party sources are included; building does not download dependencies.

```bash
python3 -m pip install -r requirements.txt
bash build.sh --indices alex,lipp,pgm
python3 -m unittest discover -s tests -t . -v
bash run.sh check
```

Set `CXX` or pass `python3 build.py --compiler /path/to/g++` to choose a compiler.
Native binaries must be rebuilt on the evaluation machine. `verify.py` optionally
checks the complete execution path on a small generated fixture; those checks are
software validation, not real-dataset performance results.

## Datasets and input format

We use all 15 real-world datasets distributed by
[GRE](https://github.com/gre4index/GRE). GRE's data documentation identifies
`wiki`, `books`, `fb`, and `osm` as originating from
[SOSD](https://github.com/learnedsystems/SOSD); the entire collection should not
be described as 15 SOSD datasets.

### Download the real datasets

From this artifact's root directory, run:

```bash
bash download.sh extra
```

The wrapper runs the included GRE download script in `datasets/`. Without
`extra`, the upstream script downloads 10 datasets: `covid`, `libio`, `genome`,
`osm`, `books`, `fb`, `history`, `planet`, `stack`, and `wise`. With `extra`, it
also downloads `wiki`, `eth`, `gnomad`, `planetways`, and `rev`, giving all 15
used by this artifact. The download requires `wget` and network access; dataset
files themselves are not bundled. The included `datasets.csv` already maps all
15 names to these relative paths. For previously downloaded GRE files, edit only
the path column, keeping paths relative to `datasets.csv` or using absolute paths.

`datasets/download.sh` is the unmodified download script from GRE. Its source
and dataset references are documented in `datasets/README.md`. The original
synthetic-data generator is not required for these real-data experiments;
`verify.py` creates its own small software-validation fixture.

### Binary input and preparation

GRE files use an unsigned 64-bit count followed by that many unsigned 64-bit
keys; this artifact reads the fields in little-endian order. All declared keys
are sorted and deduplicated before construction. The complete canonical
population is indexed, without key thinning. Any records beyond the declared
count are excluded from that population and recorded as ignored tail records.
The resulting original-key counts and hashes are recorded with the inputs.
Auxiliary keys are unique integers strictly inside the original domain and
distinct from original keys. When an input contains the reserved sentinel
`UINT64_MAX` and all keys are positive, the artifact subtracts one from every
key in the canonical copy. This is the historical Facebook preprocessing step.
It preserves key order and adjacent gap widths. The input record logs the
translation, and the source file remains unchanged.

## Frozen weight order

The main search loads `pilot_weight_order.json` by default. The file
contains all 45 weight pairs for each target index. The designated first
pair, written as `(space weight, GaFiS weight)`, is `(0.1, 0.2)` for ALEX,
`(0.025, 0.2)` for LIPP, and `(0.025, 0.025)` for PGM. The default moves
the designated pair to the front and keeps the previous relative order of
the other pairs. For LIPP and PGM this places the designated pair ahead
of the measured first pair in Figure 4.

The full order controls parent nomination. The first pair selects the
reported endpoint by minimizing its objective over the evaluated pool.

To use a different precomputed order, pass a compatible JSON file.

```bash
bash run.sh run --out outputs/experiment --datasets-file datasets.csv \
  --weight-order weight_order.json
```

Follow the schema of the bundled file. For each requested index, specify
every configured weight pair exactly once and identify the first pair as
`primary`. `bash run.sh check` validates the bundled order. Pass
`--weight-order` to the check command to validate an external file.

## Search and measurement

```bash
bash run.sh plan --out outputs/experiment --datasets-file datasets.csv
bash run.sh search --out outputs/experiment --datasets-file datasets.csv
bash run.sh measure --out outputs/experiment
bash run.sh report --out outputs/experiment
bash run.sh bundle --out outputs/experiment
```

Alternatively, run search and measurement sequentially:

```bash
bash run.sh run --out outputs/experiment --datasets-file datasets.csv
```

For background execution:

```bash
bash run_background.sh --out outputs/experiment --datasets-file datasets.csv
tail -f experiment.log
```

The `plan`, `search`, and `run` commands must use the same arguments for an output
directory. To resume an interrupted search, repeat the original command. Frozen
settings and source hashes reject accidental changes. `measure` restores the
recorded arguments and verifies sources and native binary hashes.

`--indices alex,lipp,pgm` selects architectures; `--datasets books,covid` selects
CSV entries. All selected cases run sequentially. Use a fresh output for changed
settings. `--cpu auto` pins native work to one available CPU on Linux; an explicit
allowed CPU can be supplied. Search and final lookup measurements are single
threaded.

## Objective and weights

For a candidate V, with n original keys and U the adjacent absolute log-gap sum:

    J(V) = log(C(V)/C0) + gamma_s log(S(V)/S0)
           + gamma_g log((n-2+U(D union V))/(n-2+U(D))).

The denominator n-2 always refers to the original population. `S` is the requested
allocation retained by the native index, including auxiliary records and excluding
input arrays and temporary construction memory.

All three indexes use the same Cartesian grid of 45 pairs. Space weights are
`{0, .025, .05, .1, .5}`, and GaFiS weights are
`{0, .005, .025, .05, .1, .2, .4, 1, 1.5}`.

At the start of each round, each pair in the loaded order nominates its minimum
`J` state from the unexpanded pool. The search processes nominations in priority
order, skips duplicates, and fixes up to `--parents` distinct states before
expanding any of them. Ties in `J` prefer smaller retained space, fewer auxiliary
keys, and finally the deterministic state identifier.

## Native operation-count model

The eight counters are `root_steps`, `other_steps`, `leaf_models`,
`exponential_comparisons`, `binary_comparisons`, `route_comparisons`,
`correction_comparisons`, and `final_comparisons`. Counters not exercised by an
architecture remain zero. Independent operation microbenchmarks initialize
positive costs. Only original-index lookup blocks fit effective prices, with a
fixed penalty of .01 toward the independently measured costs and block-based
held-out validation. PGM ties correlated counters into three price groups while
retaining the eight-counter representation. With fewer than five calibration
blocks, the measured operation priors are retained and the fallback is recorded.

The same original-rank stratified query sample is reused for every candidate:
2,097,152 queries for ALEX and 1,048,576 for LIPP/PGM, capped by the population.
Each stratum's mean is weighted by its population share. Coefficients freeze before
seed candidates are evaluated. Candidate lookup timings never refit them. Regional
sample means provide allocation profiles; empty sampled regions use global C.

## Candidates and feedback

Native routing prefixes partition original-key ranks into consecutive regions of
at most 1,000,000 original keys. The anchor is the last allowed key. At each level,
the right prefix boundary is eligible only when it equals the anchor; otherwise
the left boundary must leave at least max(1, floor(M/4)) keys. The anchor is the
fallback. LIPP terminal routing slots and all PGM recursive routing levels are
included. Each gap belongs to its left endpoint's region. For Add, the parent
boundaries are mapped onto the currently augmented keys before allocating the
increment.

Regional marginal allocation uses weights `s_r * (.1 + mean_cost_r)`, the bounded
continuous solution of `sum(weight_r * s_r/(s_r+z_r))`, bisection, and
capacity-constrained largest-remainder rounding. Reallocate uses `s_r` alone as
its weight, and Relocate directly preserves the parent counts. Gap placement
subdivides large gaps. The SSE alternative adjusts values toward a fitted key-to-rank line
and accepts a local coordinate update only when its SSE decreases. These are
proposal generators, not reproductions of a complete published smoothing system.

Initialization evaluates the original state and feasible Gap/SSE seeds at .01,
.1, and the insertion ceiling (distinct counts only). Default ceiling is .5n.
Each selected parent uses this bounded recipe order:

1. **Relocate:** switch Gap/SSE coordinates while preserving every regional count.
2. **Reallocate:** keep the coordinate generator and use equal per-gap allocation.
3. **Add:** try total counts min(ceiling, k + max(1, floor(.05n))) and
   min(ceiling, max(1, 2k)); preserve existing auxiliary keys.
4. **Remove:** retain floor(k/2) auxiliary keys at evenly spaced auxiliary ranks.

Same-count moves apply only to nonempty states. Unchanged or duplicate recipes
are omitted. Remove-to-zero reuses the original state. Every generated feasible
candidate proceeds in recipe order unless its coordinates have already been
evaluated or resources are exhausted. There is no proposal ranking, shortlist,
GaFiS redistribution, or structural lookup-cost predictor. Physical identity is
checked before a native build. All valid evaluated states remain available,
including candidates that do not improve their parent.

Search stops when no unexpanded state remains or a round or resource limit is
reached. An empty round can be followed by another round if the pool still has
unexpanded states.
Parents are marked completed only after their bounded recipe batches finish;
checkpoints preserve an interrupted parent's next recipe and the frozen round
parent list. Every weight returns its own minimum-J evaluated state.

Default resource settings are 3 rounds, 3 parents per round, 64 attempted native
evaluations per case (including original/seeds), 21,600 active search seconds,
7,200 seconds per native evaluation, and 1,800 seconds per proposal.

## Reported outputs

- `all_weight_selections.csv`: selected state, count, and objective components for
  every weight pair, including choices not timed.
- `lookup_results.csv`: frozen endpoint lookup measurements, independent of search.
- `search_overhead.csv`: search duration, proposal and feasibility costs, and
  successful native construction/profile costs. Failed work is included in total
  search duration and retained in event/failure logs.
- Per-case `state_pool`, candidate records, recipes, profiles, calibration, query
  hashes, parent-selection traces, stop reasons, and physical cache aliases.

Final validation checks all original and auxiliary keys by default. Measurement
rebuilds frozen endpoints independently 3 times with 6 timed repeats per build.
The original-key query pools contain 10 million keys for ALEX and 4 million for
LIPP/PGM, capped by the population. A Google cpp-btree reference is used only for
paired timing normalization; it does not enter J or parent selection. The
minimum-`J` endpoint for the first pair in the loaded priority order and the
original index are timed. If they are identical, they share the measurement. All
45 objective selections are recorded in `all_weight_selections.csv`. The main
entry point fixes `--policy-timing-limit 1`. Gap and SSE are proposal generators
within the search.

The archived 15-dataset augmentation results reflect the search configuration
used for those experiments. Run the main experiment with this artifact to
measure performance under the bundled priorities and current search policy.

## Licenses

See `THIRD_PARTY_NOTICE.md`. Original upstream copyright and license notices are
preserved. The artifact's own source and documentation contain no author identity,
machine-specific absolute path, or experiment-date label.
