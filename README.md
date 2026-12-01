
This repository contains the main adaptive augmentation search for ALEX, LIPP, and PGM. It measures lookup throughput and retained index space on GRE datasets.

## Requirements and build

Use Bash, Python 3, and `g++` with C++17 support. The data download requires `wget`.

```bash
python3 -m pip install -r requirements.txt
bash build.sh --indices alex,lipp,pgm
```

## Datasets

Download the 15 real-world datasets distributed by [GRE](https://github.com/gre4index/GRE). See [datasets/README.md](datasets/README.md) for dataset sources and citations.

```bash
bash download.sh extra
```

If you already have the data, update the `path` column in `datasets.csv`.

## Run the main experiment

Run from the repository root.

```bash
bash run.sh run --out outputs/main --datasets-file datasets.csv
```

To run a subset, add `--indices alex --datasets books`. Default settings are in `config.json` and `pilot_weight_order.json`. Run `bash run.sh run --help` for more options.

## Results

- `lookup_results.csv` reports throughput and retained space for the original index and the augmentation selected by the first weight pair.
- `all_weight_selections.csv` records the selected augmentation for every weight pair.
- `search_overhead.csv` reports main search time and its components.

See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for third-party sources and licenses.
