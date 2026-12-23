#!/usr/bin/env bash
# Full weighted TDA-NN pipeline for one patch radius.
#
#   bash scripts/run_full_pipeline.sh [csv_dir] [radius]
#
# Steps: dataset validation, descriptor extraction, training of the seven descriptor
# sets, all-vertex evaluation, collection of the comparison table, paired statistics,
# and the manuscript figures.  Run from the repository root.
set -euo pipefail

CSV_DIR="${1:-data/protein_csvs}"
RADIUS="${2:-9}"
FEATURE_DIR="data/features/alpha_${RADIUS}a"
SETS=(unweighted chemical weighted_elec weighted_hb weighted_hphob weighted_all weighted_all_chem)

python scripts/validate_dataset.py --csv-dir "$CSV_DIR"

python scripts/extract_features.py \
  --csv-dir "$CSV_DIR" \
  --patch-radius "$RADIUS" \
  --feature-dir "$FEATURE_DIR" \
  --skip-existing

for SET in "${SETS[@]}"; do
  OUT="results/${SET}_${RADIUS}a"
  python scripts/train_nn.py \
    --feature-dir "$FEATURE_DIR" \
    --feature-set "$SET" \
    --patch-radius "$RADIUS" \
    --output-dir "$OUT"
  python scripts/evaluate_all_vertices.py \
    --results-dir "$OUT" \
    --csv-dir "$CSV_DIR"
done

python scripts/collect_results.py \
  --results-dirs results/*_"${RADIUS}"a \
  --output "results/comparison_table_${RADIUS}a.csv"

python scripts/paired_statistics.py \
  --reference "results/weighted_all_chem_${RADIUS}a" \
  --compare results/unweighted_"${RADIUS}"a results/chemical_"${RADIUS}"a \
            results/weighted_elec_"${RADIUS}"a results/weighted_hb_"${RADIUS}"a \
            results/weighted_hphob_"${RADIUS}"a results/weighted_all_"${RADIUS}"a \
  --output "results/paired_statistics_${RADIUS}a.csv"

python scripts/make_figures.py \
  --results-dirs results/*_"${RADIUS}"a \
  --output-dir results/figures
