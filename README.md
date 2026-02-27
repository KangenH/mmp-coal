
# mmp-coal: Reduced-Order Model for Warm-Rain Microphysics with Monotonic Mass Partition Scheme

`mmp-coal` is a machine-learning–based emulator of warm-rain microphysics implemented in PyTorch.
The current version is trained on Spectral Bin Microphysics (SBM) data and models only the collision–coalescence process.


## Prerequisites

Required Python packages: `numpy`, `torch`, `xarray`, `matplotlib`


## Project structure

```
mmp-coal/
├── dataset/     # Dataset files available on Zenodo
│   ├── dataset_test.nc
│   ├── dataset_test_coal_30s.nc
│   ├── dataset_training.nc
│   └── dataset_training_coal_30s.nc
├── models/      # Pre-trained models
│   ├── ae_{dim}{embedding}.pth                 # Autoencoders
│   └── emul_{dim}{embedding}_{processor}.pth   # Full ROMs
├── mmpcoal/     # Source code
│   └── *.py
├── scratch/     # Directory for user-trained models
├── demo.ipynb   # Simple demonstration (Jupyter notebook)
├── LICENSE
└── README.md
```

The dataset files can be downloaded from: [Dataset for monotonic mass partition Scheme (collision-coalescence only)](https://doi.org/10.5281/zenodo.17816059)


## References
- Huang, K.-E., Wang, M., Stier, P., Biscoff, T., Reichelt, T., Zhu, Y. & Rosenfeld, D. (2026) Physics-Constrained Reduced-Order Modeling of Collision-Coalescence with Advectable Embeddings: Monotonic Mass Partition Scheme. ESS Open Archive. doi:[10.22541/essoar.177046617.70989390/v1](https://doi.org/10.22541/essoar.177046617.70989390/v1)
- Huang, K.-E., Wang, M., Rosenfeld, D., & Zhu, Y. (2025). Exploring advectable latent representations for droplet size distributions with physics‐informed autoencoders. *Journal of Advances in Modeling Earth Systems, 17*(9), 1-24. doi: [10.1029/2024MS004821](https://doi.org/10.1029/2024MS004821)


## Licence

This project is licensed under the MIT License.
