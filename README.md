# MUNERA-GT

MUNERA-GT is a graph-based framework for monthly urban hazard prediction. The study uses census tracts in Montréal and considers drainage-related service requests (H1), sewer overflows (H2) and winter hazards (H3).

This repository contains the scientific source code and examples using synthetic inputs. 

## Getting started

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-validation.txt
bash validate_staged.sh
bash validate_integrated.sh
```

The examples generate their inputs in memory and train on CPU. They check that the model can be initialized and optimized, including the transitions between the five H1 training stages. 

## Code and data

The model code is under `core/`. The `training/` and `controlled/` directories contain only source modules used by the synthetic training examples. `benchmark/` retains the original tabular comparator implementation. The public evaluation demonstration is in `tools/evaluate_h1.py`.

The preprocessing scripts are under `preprocessing/`. Reconstructing the data requires access to the original public data sources, substantial disk space and geospatial processing. See [data reconstruction](docs/RECONSTRUCTION.md) and [upstream sources](docs/UPSTREAM.md). 

The [feature dictionary](docs/FEATURE_DICTIONARY.csv) records the model inputs. There are 445 current-state variables with observation indicators, and 137 historical variables per month over a 12-month window.

## Further documentation

- [Training stages](docs/STAGED_TRAINING.md)
- [Evaluation and execution](docs/EXECUTION.md)
- [Data sources and requirements](docs/DATA_SOURCES.md)
- [Local checkpoint verification](docs/CHECKPOINTS.md)

## Citation and license

The code in this repository is released under the [MIT License](LICENSE). Data obtained from external providers are subject to their own terms and are not redistributed here. Use `CITATION.cff` to cite the software or the associated manuscript. 

## What can be checked locally

The supported entry points are `bash validate_staged.sh`, `bash validate_integrated.sh` and `python -m pytest -q tools/test_local_chain.py`. Run them from the repository root after installation. The validation scripts restore compatible source aliases before executing their checks.
