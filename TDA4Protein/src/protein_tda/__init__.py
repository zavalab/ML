"""Weighted TDA-NN framework for protein-protein interface prediction.

Modules
-------
``config``       defaults of the manuscript pipeline
``io``           reading of split files, protein CSVs, and NPZ artifacts
``features``     (weighted) alpha-complex EC functions and chemical descriptors
``descriptors``  assembly, standardization, and PCA projection of descriptor sets
``model``        the neural network used for interface prediction
``training``     training loop with validation-based configuration and epoch selection
``evaluation``   all-vertex test evaluation of a seed ensemble
``statistics``   paired Wilcoxon tests and bootstrap confidence intervals
``plotting``     figure style and plotting helpers
"""

__version__ = "2.0.0"
