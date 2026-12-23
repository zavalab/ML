# Data Folder

This folder holds the canonical train/test split files and the protein surface CSV
files used by the pipeline.

```text
data/splits/training.txt      3,003 protein-chain tags
data/splits/testing.txt         359 protein-chain tags
data/protein_csvs/<id>.csv    surface vertices, chemical features, interface labels
```

Each CSV contains `x,y,z,charge,hbond,hphob,iface` (surface normals `nx,ny,nz` may be
present and are ignored). See `docs/data_prep.md` for the column definitions and for
the files that the scripts generate.

The validation proteins are not a separate list: they are a 10% protein-level hold-out
of `training.txt`, drawn reproducibly by `protein_tda.io.split_train_validation`
(see `docs/reproducibility.md`).

The `features/`, `descriptors/`, and `results/` folders are created when the scripts
are run. They are reproducible from the CSV inputs and are not tracked by Git.
