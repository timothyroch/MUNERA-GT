# Execution guide (private construction candidate)

Use Python 3.10+ in an isolated environment; install requirements-validation.txt. These dependencies are not a locked environment for every historical experiment.

Run `bash validate_portable.sh` from the repository root. It checks the ordered feature dictionary, original model components, original preprocessing self-test, and retained-window scoring using generated synthetic inputs. No original dataset or weights are needed.

## H1 scoring

`python tools/evaluate_h1.py --reference /path/reference.csv --predictions /path/predictions.csv --output /path/new_metrics.json`

Reference columns: graph_index, period_month (YYYY-MM), zone_id, observed. Predictions: graph_index, zone_id, prediction. Graph indices 40–52 correspond to May 2025–May 2026; each month must contain the same 484 tract identities. The scorer uses the recovered monthly macro Spearman and tie-aware NDCG@100, and pooled count errors. Use --kind rank for ranking-only predictions. Output must not already exist. Do not commit generated metrics.

## Training and preprocessing

Historical training drivers are retained as source references, not certified portable entry points. Their checkpoint lineage, frozen manifests and imports must be adapted and tested before an independent training run. The preprocessing compiler accepts explicit --repo-root, --assembled-dir, --containment-dir, --g21-root, --existing-g22-root and --output-dir arguments; its self-test does not reconstruct municipal data. Upstream data acquisition and assembly are not yet verified end to end.

The legacy benchmark CLI contains historical four-month identity checks and must not be used as the final 13-month runner. The new scoring entry point does not train comparators or MUNERA-GT. Rolling-origin revisions are excluded from this construction pass.
