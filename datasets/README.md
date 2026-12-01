# GRE dataset provenance

The adjacent `download.sh` is an unmodified copy of GRE's dataset download
script. The root `download.sh` only changes the working directory before
invoking it. Data are served by the GRE-hosted endpoint listed in that script.

- Benchmark: https://github.com/gre4index/GRE
- Upstream script: https://github.com/gre4index/GRE/blob/master/datasets/download.sh
- Upstream data documentation: https://github.com/gre4index/GRE/blob/master/datasets/README.md

Default downloads (10): covid, libio, genome, osm, books, fb, history, planet,
stack, wise. Additional downloads with `extra` (5): wiki, eth, gnomad,
planetways, rev. Run `bash download.sh extra` from the artifact root for all 15.

GRE identifies wiki, books, fb, and osm as datasets taken from SOSD. Other
members of the GRE collection are not attributed to SOSD by this artifact.

## References

Chaichon Wongkham, Baotong Lu, Chris Liu, Zhicong Zhong, Eric Lo, and Tianzheng
Wang. Are Updatable Learned Indexes Ready? PVLDB 15(11), 3004-3017, 2022.

Andreas Kipf et al. SOSD: A Benchmark for Learned Indexes. NeurIPS Workshop on
Machine Learning for Systems, 2019.

Ryan Marcus et al. Benchmarking Learned Indexes. PVLDB 14(1), 1-13, 2020.
https://doi.org/10.14778/3421424.3421425

## Synthetic data

The GRE synthetic generator is documented upstream and adapted from PGM-Index.
It is not used by this artifact's real-dataset augmentation experiments and is
not bundled here. This does not affect the generated validation fixture.
