# Data Preparation

## Required input

The dataset is defined by the split lists in `data/splits/`:

- `training.txt`: 3,003 protein-chain tags
- `testing.txt`: 359 protein-chain tags

For every tag, the corresponding surface CSV must be available at

```text
data/protein_csvs/<protein_id>.csv
```

with at least the columns

```text
x,y,z,charge,hbond,hphob,iface
```

Additional columns, such as the surface normals `nx,ny,nz`, are allowed and ignored.
`x,y,z` are the coordinates of a vertex of the discretized molecular (dot) surface
generated with MSMS, `charge`, `hbond`, and `hphob` are the Poisson-Boltzmann
electrostatic potential, the hydrogen-bond potential, and the hydropathy at that
vertex, and `iface` is the binary interface label. The generation of the surfaces, the
chemical features, and the labels follows the MaSIF-site protocol and is described in
Section S.2 of the Supporting Information of the manuscript.

`python scripts/validate_dataset.py` checks the lists against the available CSV files
and writes `data/dataset_split_manifest.csv` with the number of surface vertices and
the interface fraction of every protein.

## Generated files

`scripts/extract_features.py` writes one compressed file per protein:

```text
data/features/alpha_9a/<protein_id>.npz
```

containing

| array | shape | content |
|---|---|---|
| `centers` | (k,) | vertex indices of the patch centers |
| `coords` | (k, 3) | coordinates of the centers |
| `labels` | (k,) | interface labels of the centers |
| `ec_unweighted` | (k, 100) | integer EC counts of the unweighted alpha complex |
| `ec_weighted` | (k, 3, 100) | integer EC counts, one per chemical channel |
| `chemical` | (k, 15) | cumulative radial averages (3 features x 5 radii) |
| `patch_sizes` | (k,) | number of surface vertices in each patch |
| `filtration_grid` | (100,) | the fixed filtration grid, in squared Angstrom |

EC counts are stored as integers and divided by `patch_sizes` when the descriptors are
assembled; the chemical block is sliced to the radii that do not exceed the patch
radius (12 values at 9 A, 15 values at 12 A).

`scripts/train_nn.py` writes, per descriptor set,

```text
results/<run>/descriptor_builder.joblib   standardizers + PCA projections (train-fitted)
results/<run>/config_selection.csv        validation AUC of every candidate configuration
results/<run>/seed<k>/model_best_val.pt   checkpoint of the best validation epoch
results/<run>/seed<k>/training_history.csv
results/<run>/summary.json
```

and `scripts/evaluate_all_vertices.py` adds

```text
results/<run>/per_protein_test_auc.csv
results/<run>/roc_curve_test.csv
results/<run>/evaluation.json
```

The `data/features/` and `results/` folders are reproducible from the CSV inputs and
are ignored by Git.

## Disk and runtime

Descriptor extraction takes about 2-7 s per protein per descriptor family on one CPU
core and produces a few hundred kilobytes per protein. The full dataset takes on the
order of a few CPU-hours and is trivially parallelized across proteins, because the
descriptors of different patches and proteins are computed independently.
