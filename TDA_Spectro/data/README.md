# `data/`

Input data of the three case studies. Place the files exactly as listed below; the notebooks read them from these paths (relative to the repository root).

```
data/
├── XPCS/                                            # not redistributed (third-party data; see below)
│   ├── E031_256.npy                                 # (900, 256, 256) TTCFs, intensities scaled to [0, 1]
│   ├── E031_256_sectors.npy                         # (900,) detector sector (1-18) of each TTCF
│   ├── E031_256_start.npy                           # (900,) measurement start time after shear cessation (s)
│   └── full_dataset_AugmentedTraining_rheo64.npy    # (900, 64) AI-NERD autoencoder latent vectors
├── ECM_MD/                                          # included
│   ├── rect_data_resampled.npy                      # (13, 13, 382, 100) float32 TTCFs of the simulated ECM data
│   ├── time_resampled.npy                           # (100,) delays of the TTCFs (ps)
│   └── rect_data.npy                                # optional, not included: TTCFs on the linear delay grid (Figure 1a only)
└── ECM_Exp/
    ├── rect_data_rs.npy                             # not included (377 MB): (61, 61, 149, 85) TTCFs of the experimental ECM data
    └── t_rs.npy                                     # (85,) delays of the TTCFs (s); included
```

## XPCS (AI-NERD benchmark)

Rheo-XPCS measurements of a colloidal silica suspension after cessation of shear, released with the AI-NERD study: J. P. Horwath *et al.*, "AI-NERD: Elucidation of relaxation dynamics beyond equilibrium through AI-informed X-ray photon correlation spectroscopy", *Nature Communications* 15, 5945 (2024), code at <https://github.com/jhorwath/XPCS_Clustering> (archived at <https://doi.org/10.5281/zenodo.10022423>). The 900 TTCFs ($256\times256$ pixels) comprise 18 detector sectors $\times$ 50 measurement start times (the TTCF index $i$ has sector `E031_256_sectors[i]` and start time `E031_256_start[i]`; the start-time index within a sector is $i \bmod 50$). These files are not redistributed here; obtain them from the AI-NERD authors and place them in `data/XPCS/`. The derived quantities used for the figures (EC curves, cluster labels, one-time correlations and the TTCFs shown in the figures) are provided in `results/XPCS/`.

## Simulated ECM data (CuZr, molecular dynamics)

TTCFs computed from an MD trajectory of a CuZr metallic supercooled liquid at 169 probe positions ($13\times13$ grid). Each TTCF has 382 aging rows (20 ps per row) and 100 logarithmically resampled delays (20-1980 ps). The ensemble relaxation time and stretching exponent of the simulation are $\langle\tau\rangle = 411$ ps and $\langle\beta\rangle = 0.68$. The array is stored in single precision (25.8 MB) to stay below GitHub's recommended file size; the EC curves computed from it differ from those computed from the double-precision original by at most one unit at one threshold in one of the 31,772 patches.

## Experimental ECM data (Pt-based metallic supercooled-liquid nanowire)

ECM TTCFs of a Pt$_{57.5}$Cu$_{14.7}$Ni$_{5.3}$P$_{22.5}$ nanowire at 3,721 probe positions ($61\times61$ grid), each with 149 aging rows and 85 logarithmically resampled delays (6.4-537.6 s). The raw TTCF array (377 MB) exceeds GitHub's file-size limit and is available from the authors upon reasonable request. The EC curves, cluster labels, maps and cluster-mean windows needed for the figures are provided in `results/ECM_Exp/`, so that the figures can be redrawn without the raw data.
