from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pymatgen.core import Lattice, Structure

from symmbfn.common.data_utils import (
    build_crystal,
    get_symmetry_info,
    lattice_from_ks,
    lattice_to_ks,
    mask_ks,
    sg_to_ks_mask,
)

MP20_TRAIN_CSV = Path(__file__).parents[1] / "data" / "mp_20" / "train.csv"
NUM_CRYSTALS = 50
PARAMETER_TOLERANCE = 1e-6
MASK_TOLERANCE = 1e-4

crystals_table = pd.read_csv(MP20_TRAIN_CSV, nrows=NUM_CRYSTALS)
CIFS: list[str] = crystals_table["cif"].tolist()
MATERIAL_IDS: list[str] = crystals_table["material_id"].tolist()


def symmetrized_crystal(cif: str) -> tuple[Structure, int]:
    """Return the refined crystal and its space-group number, as preprocessing does."""
    crystal, info = get_symmetry_info(build_crystal(cif))
    return crystal, info["spacegroup"]


@pytest.mark.parametrize("cif", CIFS, ids=MATERIAL_IDS)
def test_ks_round_trip_keeps_lattice_parameters(cif: str):
    crystal, _ = symmetrized_crystal(cif)
    ks = lattice_to_ks(crystal.lattice.matrix)
    rebuilt = Lattice(lattice_from_ks(torch.tensor(ks)).numpy())
    assert np.allclose(
        rebuilt.parameters, crystal.lattice.parameters, atol=PARAMETER_TOLERANCE
    )


@pytest.mark.parametrize("cif", CIFS, ids=MATERIAL_IDS)
def test_ks_satisfy_own_space_group_mask(cif: str):
    crystal, spacegroup = symmetrized_crystal(cif)
    ks = torch.tensor(lattice_to_ks(crystal.lattice.matrix))[None]
    ks_mask, ks_add = sg_to_ks_mask(torch.tensor([spacegroup]))
    masked = mask_ks(ks, ks_mask.double(), ks_add.double())
    assert torch.allclose(masked, ks, atol=MASK_TOLERANCE)
