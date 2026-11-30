# Quick Installation

Run the following commands to create and activate the `kw-cpu` Conda environment and install the required packages.

```bash
conda create -n kw-cpu python=3.10 -y
conda activate kw-cpu
conda install -c conda-forge numpy scikit-learn tqdm h5py pyomo casadi matplotlib cyipopt ipopt jupyterlab -y
python -m pip install --upgrade pip
python -m pip install tensorflow-cpu
```
