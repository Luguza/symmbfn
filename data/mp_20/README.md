# MP-20

MP-20 contains 45231 general inorganic materials that differ in both structure and composition. There are 89 elements and the materials have 1 - 20 atoms in the unit cells. MP-20 includes most experimentally known materials with no more than 20 atoms in unit cell.

## What is in the dataset

MP-20 includes almost all experimentally stable materials from the Materials Project (Jain et al., 2013) with unit cells including at most 20 atoms. We only include materials that are originally from ICSD (Belsky et al., 2002) to ensure the experimental stability, and these materials represent the majority of experimentally known materials with at most 20 atoms in unit cells.

## Stability of curated materials

All 45231 are experimentally synthesizable. All materials are at local energy minimum after DFT relaxation. In addition, we only select materials with energy above the hull smaller than 0.08 eV/atom and formation energy smaller than 2 eV/atom.

## Predicted formation energy

The column `formation_energy_m3gnet` in `train_bg.csv`, `val_bg.csv` and `test_bg.csv` is the formation energy in eV/atom predicted by M3GNet (`materialyze/M3GNet-Eform-MP-2019.4.1`, matgl 4.2.0). Created with `symmbfn/scripts/predict_formation_energy.py` in the `m3gnet` environment.

These labels follow the Materials Project energy corrections of 2019, while `formation_energy_per_atom` follows the MP2020 corrections, so the two columns differ systematically for compounds with Br, I, Se, Te, Sb or S (for example by +0.53 eV per Br atom).

## Visualization of structures

<p align="center">
  <img src="../../assets/mp_20.png" />
</p>

## Citation

Please consider citing the following paper:

```
@article{jain2013commentary,
  title={Commentary: The Materials Project: A materials genome approach to accelerating materials innovation},
  author={Jain, Anubhav and Ong, Shyue Ping and Hautier, Geoffroy and Chen, Wei and Richards, William Davidson and Dacek, Stephen and Cholia, Shreyas and Gunter, Dan and Skinner, David and Ceder, Gerbrand and others},
  journal={APL materials},
  volume={1},
  number={1},
  pages={011002},
  year={2013},
  publisher={American Institute of PhysicsAIP}
}
```
