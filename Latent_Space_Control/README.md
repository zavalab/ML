# Koopman-Wiener Latent-Space Optimal Control of Systems Governed by Partial Differential Equations

This repository contains Python code, simulation data, and trained Koopman–Wiener models for three optimal control case studies. A nonlinear encoder maps the physical state into a smaller set of variables with linear dynamics. A nonlinear decoder reconstructs the physical state so that tracking errors can be evaluated in the original variables. The case studies compare the resulting control policies with those computed using the full-order models.

## Publication

Luis R. Barajas-Villarruel, Angan Mukherjee, Jake Buzhardt, Michael D. Graham, Vicente Rico-Ramírez, and Victor M. Zavala, “Koopman-Wiener Latent-Space Optimal Control of Systems Governed by Partial Differential Equations”, Computers \& Chemical Engineering. *(manuscript under review)*

## Repository overview

| Case study | Control task |
| --- | --- |
| [Nonlinear reactor](./01_Reactor%28KW%29/) | Adjust the jacket heat-transfer rate of a non-isothermal continuous stirred-tank reactor to track a target reactant concentration. |
| [Two-dimensional thermal diffusion](./02_Diffusion%28KW%29/) | Use 36 heaters to drive a metal plate toward a target temperature field observed as a 50 × 50 pixel image. |
| [Kuramoto–Sivashinsky equation](./03_KSE_6%28KW%29/) | Use six actuators to drive a chaotic field on 80 spatial nodes toward zero. The closed-loop example updates the latent state from the full-order simulation between control windows. |

In each case folder, `script/` contains numbered scripts for generating trajectories, training and validating the reduced-order model, solving the control problems, and comparing solutions. The model and optimization code is in `src/`. The folders `data/`, `ckpt/`, and `ocp_solutions/` contain simulation data, trained model checkpoints, and saved optimal control solutions, respectively. Figures are in `fig/`.

## Quick installation

Create and activate the Python 3.10 CPU environment.

```bash
conda create -n kw-cpu python=3.10 -y
conda activate kw-cpu
conda install -c conda-forge numpy scikit-learn tqdm h5py pyomo casadi matplotlib cyipopt ipopt jupyterlab -y
python -m pip install --upgrade pip
python -m pip install tensorflow-cpu
```

## Download the datasets

You can download either HDF5 file directly in your browser. Save each file as `data_FOM.h5` in the corresponding case study’s `data/` folder.

- [Thermal diffusion dataset (505.4 MB)](https://media.githubusercontent.com/media/zavalab/ML/master/Latent_Space_Control/02_Diffusion%28KW%29/data/data_FOM.h5)
- [Kuramoto–Sivashinsky dataset (142.4 MB)](https://media.githubusercontent.com/media/zavalab/ML/master/Latent_Space_Control/03_KSE_6%28KW%29/data/data_FOM.h5)

If you cloned the repository and need the datasets, you can also download both with Git LFS from the root of your local `ML` clone.

```bash
git lfs pull --include="Latent_Space_Control/*/data/data_FOM.h5"
```
