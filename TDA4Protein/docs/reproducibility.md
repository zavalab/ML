# Reproducibility

This note documents every choice that affects the numbers reported in the manuscript.

## Data splits

The canonical lists are `data/splits/training.txt` (3,003 chains) and
`data/splits/testing.txt` (359 chains). The test proteins are **never** used for any
modeling choice.

The training list is split further at the **protein level**: a fraction
`VAL_FRACTION = 0.10` of the training proteins (drawn with `SPLIT_SEED = 0`,
`protein_tda.io.split_train_validation`) is held out as a validation set. No patch of a
validation protein is seen during training. After excluding training proteins without
available surface data and applying the MaSIF-site protein filters, 2,620 training,
295 validation, and 354 test proteins remain.

## Patch centers

Patches are **uncapped**: a patch contains every surface vertex within the patch
radius of its center.

Training and validation proteins contribute up to 200 interface and 200 non-interface
centers each at a 9 A patch radius (up to 100 of each at 12 A); test proteins
contribute up to 300 of each for the sampled-patch evaluation. The centers are drawn
with a per-protein seed (`crc32(protein_id)`), so every descriptor set of a protein
uses exactly the same centers and the comparisons between descriptor sets are paired.

## Topological descriptors

For every patch, the finite H0, H1, and H2 persistence intervals of the (weighted)
alpha complex are converted into an Euler characteristic function

```text
EC(l) = beta_0(l) - beta_1(l) + beta_2(l)
```

evaluated on a **fixed** grid of 100 points over `[-1, 8]` squared Angstrom, which
covers about 99% of the death values at both patch radii. Keeping the grid fixed (as
opposed to rescaling each diagram) preserves the physical scale of the filtration
across patches. The integer EC counts are stored on disk and divided by the number of
points in the patch when the descriptors are assembled.

The weighted alpha complexes use GUDHI with `precision="fast"`, which gives EC
functions identical to `precision="safe"` on the patches tested, and vertex weights

```text
w_k = ((1 + clip(f_c(x_k) / s_c, -1, 1)) / 2)^2,   s = (3.4, 1.0, 4.5)
```

for the electrostatic potential, the hydrogen-bond potential, and the hydropathy.

## Chemical descriptors

Cumulative (not shell-wise) averages of charge, hydrogen-bond potential, and
hydropathy over nested radii 0, 3, 6, 9 A (9 A patches) or 0, 3, 6, 9, 12 A (12 A
patches), giving 12 and 15 values per patch center.

## Dimensionality reduction

Every topological block is standardized and projected with a PCA **fitted on the
training patches only**; the number of retained components is the smallest number
reaching 90% of the cumulative variance (89 components for the three concatenated
weighted EC functions at 9 A). The chemical block is standardized on the training
patches and is not projected. Both transformations are stored in
`results/<run>/descriptor_builder.joblib` and applied unchanged to validation and test
proteins.

## Network and training

Candidate configurations (`protein_tda.config.NN_CONFIGS`), all capped at 64 units per
hidden layer so that the model size stays comparable to MaSIF-site:

| | widths | activation | dropout | weight decay | learning rate | schedule |
|---|---|---|---|---|---|---|
| (a) | 40-20-5-4 | ReLU | 0.0 | 1e-4 | 1e-3 | constant |
| (b) | 64-32-16 | SiLU | 0.0 | 1e-4 | 1e-3 | cosine |
| (c) | 64-32-16 | SiLU | 0.3 | 1e-2 | 5e-4 | cosine |

Binary cross-entropy on a single sigmoid output, AdamW, minibatches of 1,024 patches
drawn across proteins, 20 epochs. **Both the configuration and the training epoch are
selected on the mean per-protein validation AUC.** The selected configuration is then
retrained with five random seeds (0-4) and the test predictions are the average of the
five resulting models.

## Test evaluation

Test performance is reported over **all** surface vertices of every test protein.
Because the patches of neighboring vertices overlap almost entirely, the topological
descriptors are computed at a uniform random 6.25% subset of the vertices (seeded per
protein) and every vertex inherits the descriptor of the nearest such vertex, whereas
the chemical descriptors are computed at every vertex. Setting `--tda-fraction 1.0`
computes them exactly at every vertex; this changes the mean test AUC by at most 0.01.

The reported AUC is the mean (and median) of the per-protein ROC AUC values, as in the
MaSIF-site benchmark. Differences between descriptor sets are assessed with paired
Wilcoxon signed-rank tests and protein-level bootstrap confidence intervals
(`scripts/paired_statistics.py`).

## Timing

Preprocessing time is measured per protein in `scripts/evaluate_all_vertices.py` and
covers the computation of the chemical descriptors at all surface vertices, the
topological descriptors at the 6.25% subset, the nearest-center assignment, and the
PCA projection, measured sequentially on a single CPU core. It excludes
molecular-surface generation and the calculation of the chemical surface features.
Training time is the wall-clock time of one model on a single CPU core.

## Randomness

| quantity | seed |
|---|---|
| training/validation protein split | `SPLIT_SEED = 0` |
| patch centers of a protein | `crc32(protein_id)` |
| test-time TDA subset of a protein | `crc32("tda-subset:" + protein_id)` |
| PCA fitting subsample | 0 |
| network initialization and batch order | 0-4 (ensemble members) |
| bootstrap resampling | 0 |
