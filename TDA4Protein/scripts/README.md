# Scripts

Run all commands from the repository root.

## Main workflow

```bash
bash scripts/run_full_pipeline.sh data/protein_csvs 9     # 9 A patch radius
bash scripts/run_full_pipeline.sh data/protein_csvs 12    # 12 A patch radius
```

## Script contents

- `validate_dataset.py`: checks the split files against `data/protein_csvs/` and
  writes a dataset manifest.
- `extract_features.py`: computes the unweighted and chemically weighted
  alpha-complex EC functions and the radial chemical descriptors of the patch centers
  of every protein. Patches are uncapped.
- `train_nn.py`: fits the standardizers and PCA projections on the training patches,
  selects the network configuration and the training epoch on the validation
  proteins, and trains the five ensemble members.
- `evaluate_all_vertices.py`: scores all surface vertices of the test proteins with
  the ensemble and reports per-protein AUC, average precision, and preprocessing time.
- `collect_results.py`: assembles the manuscript comparison table (Table 3) from the
  results directories.
- `paired_statistics.py`: paired Wilcoxon tests and bootstrap confidence intervals
  between descriptor sets (Table S4).
- `count_parameters.py`: trainable parameters of the configuration grid, with the
  MaSIF-site and dMaSIF-site counts for reference.
- `make_figures.py`: the ROC, accuracy-versus-cost, per-protein AUC, and validation
  curve figures.
- `run_full_pipeline.sh`: runs all of the above for one patch radius.
- `ablation_commands.md`: commands for the seven descriptor sets of Table 3.

## Descriptor sets

`unweighted`, `chemical`, `weighted_elec`, `weighted_hb`, `weighted_hphob`,
`weighted_all`, `weighted_all_chem`.

## Generated outputs

```text
data/features/      per-protein descriptor files
results/            per-descriptor-set models, metrics, tables, and figures
```

Both folders are reproducible from `data/protein_csvs/` and are ignored by Git.
