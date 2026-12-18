# Data reconstruction sequence

The source tree is a reference implementation; source data and generated artifacts are not distributed. Use a separate local data workspace. The original scripts use paths relative to a workspace root, not the location of this documentation. Inspect `--help` before running any stage. Some scripts require additional geospatial dependencies (geopandas, shapely, rasterio, pyarrow) and external service access. No credentials are supplied.

## Base dataset

The recovered scripts in `preprocessing/data/ville_ai_unified_484_v0_ugnnv2/` implement the following sequence:

1. `00_build_claudia_484_cohort.py`: establish the census tract cohort.
2. `01_build_dataset_registry.py`: inventory the source data and features.
3. `01b_curate_authoritative_registry.py`: curate the feature and relation registries.
4. `02_materialize_present_prediction_v0.py`: materialize static, snapshot, history, target, supervision and geometry tables.
5. `03_build_v2_training_inputs.py`: build training-only transformations, observation masks and graph tensors.

The last script is byte-identical to the SHA-256 pinned by the enriched model-input builder. Its inputs include the materialization audit and schema, feature dictionary, tract nodes and geometries, static and snapshot feature tables and masks, monthly history and mask, drainage targets and supervision index.

## Enrichment

Use the source-family scripts described in [UPSTREAM.md](UPSTREAM.md) to prepare external inputs. The `v22_information_enrichment` directory contains the longitudinal and hydrology preparation scripts, enrichment assembly, containment validation, model-input builder and tensor equivalence validation. The enriched builder requires the base model-input release, assembled enrichment, containment validation and existing enriched release. It does not independently download all sources. Preserve the 445 current variables, 445 observation indicators and 137 historical variables in their specified order.

The retained H1 scoring window is May 2025 through May 2026. The base dataset scripts are historical implementations; extending their outputs to the retained window requires verifying temporal coverage and split configuration. 

## Verification boundary

The original scripts were recovered without editing their scientific contents. Two base-stage CLI help checks passed; three require unavailable geospatial/Parquet dependencies in the build environment.
