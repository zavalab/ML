# Descriptor-Set Commands

These commands reproduce the seven descriptor sets compared in Table 3 of the
manuscript. Every set uses the same feature files, the same patch centers, and the
same training/validation/test protocol; they differ only in which blocks enter the
descriptor vector, so the comparisons are paired protein by protein.

## 9 Angstrom patch radius

Extract the descriptors once:

```bash
python scripts/extract_features.py \
  --csv-dir data/protein_csvs \
  --patch-radius 9 \
  --feature-dir data/features/alpha_9a \
  --skip-existing
```

Then train and evaluate each descriptor set:

```bash
for SET in unweighted chemical weighted_elec weighted_hb weighted_hphob \
           weighted_all weighted_all_chem; do
  python scripts/train_nn.py \
    --feature-dir data/features/alpha_9a \
    --feature-set "$SET" \
    --patch-radius 9 \
    --output-dir "results/${SET}_9a"
  python scripts/evaluate_all_vertices.py \
    --results-dir "results/${SET}_9a" \
    --csv-dir data/protein_csvs
done
```

## 12 Angstrom patch radius

Identical, with `--patch-radius 12`, `--feature-dir data/features/alpha_12a`, and
output directories ending in `_12a`. At 12 A the number of training centers per class
drops from 200 to 100 (`TRAIN_CENTERS_PER_CLASS` in `src/protein_tda/config.py`).

## Tables and statistics

```bash
python scripts/collect_results.py \
  --results-dirs results/*_9a results/*_12a \
  --output results/comparison_table.csv

python scripts/paired_statistics.py \
  --reference results/weighted_all_chem_9a \
  --compare results/unweighted_9a results/chemical_9a results/weighted_elec_9a \
            results/weighted_hb_9a results/weighted_hphob_9a results/weighted_all_9a \
  --output results/paired_statistics_9a.csv
```

## Exact test-time descriptors

The default evaluation computes the topological descriptors at 6.25% of the surface
vertices and assigns each vertex the descriptor of the nearest evaluated vertex. To
compute them exactly at every vertex (Table S3), rerun the evaluation with

```bash
python scripts/evaluate_all_vertices.py \
  --results-dir results/weighted_all_chem_9a \
  --tda-fraction 1.0
```

This is roughly sixteen times more expensive and changes the mean test AUC by at most
0.01.
