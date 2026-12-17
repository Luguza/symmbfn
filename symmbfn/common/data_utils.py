# Adapted from github.com/txie-93/cdvae, cdvae/common/data_utils.py,
#   except where a definition names another source.

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy
import torch
from pymatgen.analysis import local_env
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

warnings.filterwarnings("ignore")

import faulthandler

from p_tqdm import p_umap
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# from pyxtal.symmetry import Group
from pyxtal import pyxtal

# from multiprocessing import Pool

faulthandler.enable()


# Tensor of unit cells. Assumes 27 cells in -1, 0, 1 offsets in the x and y dimensions
# Note that differing from OCP, we have 27 offsets here because we are in 3D

EPSILON = 1e-5

# fmt: off
chemical_symbols = [
    # 0
    'X',
    # 1
    'H', 'He',
    # 2
    'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    # 3
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    # 4
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    # 5
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    # 6
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
    'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi',
    'Po', 'At', 'Rn',
    # 7
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk',
    'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr',
    'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn', 'Nh', 'Fl', 'Mc',
    'Lv', 'Ts', 'Og',
]
# fmt: on

B_MATRICES = np.zeros((6, 3, 3))
B_MATRICES[0, 0, 1] = B_MATRICES[0, 1, 0] = 1
B_MATRICES[1, 0, 2] = B_MATRICES[1, 2, 0] = 1
B_MATRICES[2, 1, 2] = B_MATRICES[2, 2, 1] = 1
B_MATRICES[3, 0, 0] = 1
B_MATRICES[3, 1, 1] = -1
B_MATRICES[4, 0, 0] = B_MATRICES[4, 1, 1] = 1
B_MATRICES[4, 2, 2] = -2
B_MATRICES[5, 0, 0] = B_MATRICES[5, 1, 1] = B_MATRICES[5, 2, 2] = 1

CrystalNN = local_env.CrystalNN(
    distance_cutoffs=None, x_diff_weight=-1, porous_adjustment=False
)


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def frobenius_prod(A: npt.NDArray[np.float64], B: npt.NDArray[np.float64]):
    return np.trace(A.T @ B)


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def lattice_to_ks(L: npt.NDArray[np.float64]):
    ks = np.zeros(6)
    # Lattice vectors are the rows of L, so the paper's L = Q exp(S) reads L = exp(S) Q here,
    # with Q a rotation (Q Q^T = I). Q cancels in L L^T = exp(S) Q Q^T exp(S) = exp(2S).
    S = scipy.linalg.logm(L @ L.T) / 2
    for i in range(6):
        ks[i] = frobenius_prod(S, B_MATRICES[i]) / frobenius_prod(
            B_MATRICES[i], B_MATRICES[i]
        )
    return ks


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def lattice_from_ks(ks: torch.Tensor):
    ks = ks.reshape(6, 1, 1)
    S = np.multiply(ks, B_MATRICES).sum(0)
    L = scipy.linalg.expm(S)
    return torch.tensor(L)


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def sg_to_ks_mask(sg: torch.Tensor):
    n_lattices = sg.shape[0]
    ks_mask = torch.ones((n_lattices, 6)).to(sg.device)
    ks_add = torch.zeros((n_lattices, 6)).to(sg.device)
    triclinic_mask = (sg > 0) & (sg <= 2)

    monoclinic_mask = (sg >= 3) & (sg <= 15)
    ks_mask[monoclinic_mask, 0] = ks_mask[monoclinic_mask, 2] = 0

    orthorhombic_mask = (sg >= 16) & (sg <= 74)
    ks_mask[orthorhombic_mask, 0:3] = 0

    tetragonal_mask = (sg >= 75) & (sg <= 142)
    ks_mask[tetragonal_mask, 0:4] = 0

    hexagonal_mask = (sg >= 143) & (sg <= 194)
    ks_mask[hexagonal_mask, 0:4] = 0
    ks_add[hexagonal_mask, 0] = -np.log(3) / 4

    cubic_mask = (sg >= 195) & (sg <= 230)
    ks_mask[cubic_mask, 0:5] = 0

    return ks_mask, ks_add


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def mask_ks(ks: torch.Tensor, ks_mask: torch.Tensor, ks_add: torch.Tensor):
    return ks * ks_mask + ks_add


def build_crystal(crystal_str: str, niggli: bool = True, primitive: bool = False):
    """Build crystal from cif string."""
    crystal = Structure.from_str(crystal_str, fmt="cif")
    if primitive:
        crystal = crystal.get_primitive_structure()

    if niggli:
        crystal = crystal.get_reduced_structure()

    canonical_crystal = Structure(
        lattice=Lattice.from_parameters(*crystal.lattice.parameters),
        species=crystal.species,
        coords=crystal.frac_coords,
        coords_are_cartesian=False,
    )
    # match is gaurantteed because cif only uses lattice params & frac_coords
    # assert canonical_crystal.matches(crystal)
    return canonical_crystal


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/common/data_utils.py.
def get_symmetry_info(crystal: Structure, tol: float = 0.01):
    spga = SpacegroupAnalyzer(crystal, symprec=tol)
    crystal = spga.get_refined_structure()
    ori_crystal = Structure(
        lattice=Lattice.from_parameters(*crystal.lattice.parameters),
        species=crystal.species,
        coords=crystal.frac_coords,
        coords_are_cartesian=False,
    )
    c = pyxtal()
    try:
        c.from_seed(crystal, tol=0.01)
    except:
        c.from_seed(crystal, tol=0.0001)
    space_group = c.group.number
    species = []
    anchors = []
    matrices = []
    coords = []
    site_syms = []
    for site in c.atom_sites:
        specie = site.specie
        anchor = len(matrices)
        coord = site.position
        sym = site.wp.get_site_symmetry_object().to_one_hot()
        species.append(chemical_symbols.index(specie))
        coords.append(coord)
        site_syms.append(sym)
        for syms in site.wp:
            # species.append(specie)
            matrices.append(syms.affine_matrix)
            # coords.append(syms.operate(coord))
            anchors.append(anchor)
    species = np.array(species)
    num_atoms = species.shape[0]
    anchors = np.array(anchors)
    matrices = np.array(matrices)
    coords = np.array(coords) % 1.0
    site_syms = np.array(site_syms)
    sym_info = {
        "anchors": anchors,
        "wyckoff_ops": matrices,
        "spacegroup": space_group,
        "asym_species": species,
        "asym_coords": coords,
        "asym_num_atoms": num_atoms,
        "site_syms": site_syms,
    }
    return ori_crystal, sym_info


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/common/data_utils.py.
def build_crystal_graph(crystal: Structure, graph_method: str = "crystalnn"):
    """ """

    if graph_method == "crystalnn":
        try:
            crystal_graph = StructureGraph.with_local_env_strategy(crystal, CrystalNN)
        except:
            crystalNN_tmp = local_env.CrystalNN(
                distance_cutoffs=None,
                x_diff_weight=-1,
                porous_adjustment=False,
                search_cutoff=10,
            )  # 10 for carbon and perov
            crystal_graph = StructureGraph.with_local_env_strategy(
                crystal, crystalNN_tmp
            )
    elif graph_method == "none":
        pass
    else:
        raise NotImplementedError

    frac_coords = crystal.frac_coords
    atom_types = crystal.atomic_numbers
    lattice_parameters = crystal.lattice.parameters
    lengths = lattice_parameters[:3]
    angles = lattice_parameters[3:]
    ks = lattice_to_ks(crystal.lattice.matrix)
    assert np.allclose(
        crystal.lattice.matrix, lattice_params_to_matrix(*lengths, *angles)
    )

    edge_indices, to_jimages = [], []
    if graph_method != "none":
        for i, j, to_jimage in crystal_graph.graph.edges(data="to_jimage"):
            edge_indices.append([j, i])
            to_jimages.append(to_jimage)
            edge_indices.append([i, j])
            to_jimages.append(tuple(-tj for tj in to_jimage))

    atom_types = np.array(atom_types)
    lengths, angles = np.array(lengths), np.array(angles)
    edge_indices = np.array(edge_indices)
    to_jimages = np.array(to_jimages)
    num_atoms = atom_types.shape[0]

    return (
        frac_coords,
        atom_types,
        lengths,
        angles,
        ks,
        edge_indices,
        to_jimages,
        num_atoms,
    )


def abs_cap(val: float, max_abs_val: float = 1):
    """
    Returns the value with its absolute value capped at max_abs_val.
    Particularly useful in passing values to trignometric functions where
    numerical errors may result in an argument > 1 being passed in.
    https://github.com/materialsproject/pymatgen/blob/b789d74639aa851d7e5ee427a765d9fd5a8d1079/pymatgen/util/num.py#L15
    Args:
        val (float): Input value.
        max_abs_val (float): The maximum absolute value for val. Defaults to 1.
    Returns:
        val if abs(val) < 1 else sign of val * max_abs_val.
    """
    return max(min(val, max_abs_val), -max_abs_val)


def lattice_params_to_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
):
    """Converts lattice from abc, angles to matrix.
    https://github.com/materialsproject/pymatgen/blob/b789d74639aa851d7e5ee427a765d9fd5a8d1079/pymatgen/core/lattice.py#L311
    """
    angles_r = np.radians([alpha, beta, gamma])
    cos_alpha, cos_beta, cos_gamma = np.cos(angles_r)
    sin_alpha, sin_beta, sin_gamma = np.sin(angles_r)

    val = (cos_alpha * cos_beta - cos_gamma) / (sin_alpha * sin_beta)
    # Sometimes rounding errors result in values slightly > 1.
    val = abs_cap(val)
    gamma_star = np.arccos(val)

    vector_a = [a * sin_beta, 0.0, a * cos_beta]
    vector_b = [
        -b * sin_alpha * np.cos(gamma_star),
        b * sin_alpha * np.sin(gamma_star),
        b * cos_alpha,
    ]
    vector_c = [0.0, 0.0, float(c)]
    return np.array([vector_a, vector_b, vector_c])


# Adapted from github.com/sibasmarak/SymmCD, symmcd/common/data_utils.py.
def lattices_to_params_shape(lattices: torch.Tensor):

    lengths = torch.sqrt(torch.sum(lattices**2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[..., i] = torch.clamp(
            torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1)
            / (lengths[..., j] * lengths[..., k]),
            -1.0,
            1.0,
        )
    angles = torch.arccos(angles) * 180.0 / np.pi

    return lengths, angles


class StandardScalerTorch:
    """Normalizes the targets of a dataset."""

    def __init__(
        self, means: torch.Tensor | None = None, stds: torch.Tensor | None = None
    ):
        self.means = means
        self.stds = stds

    def fit(self, X: torch.Tensor):
        X = torch.tensor(X, dtype=torch.float)
        self.means = torch.mean(X, dim=0)
        # https://github.com/pytorch/pytorch/issues/29372
        self.stds = torch.std(X, dim=0, unbiased=False) + EPSILON

    def transform(self, X: torch.Tensor):
        X = torch.tensor(X, dtype=torch.float)
        return (X - self.means) / self.stds

    def inverse_transform(self, X: torch.Tensor):
        X = torch.tensor(X, dtype=torch.float)
        return X * self.stds + self.means

    def match_device(self, tensor: torch.Tensor):
        if self.means.device != tensor.device:
            self.means = self.means.to(tensor.device)
            self.stds = self.stds.to(tensor.device)

    def copy(self):
        return StandardScalerTorch(
            means=self.means.clone().detach(), stds=self.stds.clone().detach()
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"means: {self.means.tolist()}, "
            f"stds: {self.stds.tolist()})"
        )


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/common/data_utils.py.
def process_one(
    row: pd.Series,
    niggli: bool,
    primitive: bool,
    graph_method: str,
    prop_list: list[str],
    use_space_group: bool = False,
    tol: float = 0.01,
):
    crystal_str = row["cif"]
    crystal = build_crystal(crystal_str, niggli=niggli, primitive=primitive)
    result_dict = {}
    if use_space_group:
        crystal, sym_info = get_symmetry_info(crystal, tol=tol)
        result_dict.update(sym_info)
    else:
        result_dict["spacegroup"] = 1
    graph_arrays = build_crystal_graph(crystal, graph_method)
    properties = {k: row[k] for k in prop_list if k in row.keys()}
    result_dict.update(
        {"mp_id": row["material_id"], "cif": crystal_str, "graph_arrays": graph_arrays}
    )
    result_dict.update(properties)
    return result_dict


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/common/data_utils.py.
def preprocess(
    input_file: str,
    num_workers: int,
    niggli: bool,
    primitive: bool,
    graph_method: str,
    prop_list: list[str],
    use_space_group: bool = False,
    tol: float = 0.01,
):
    df = pd.read_csv(input_file)

    unordered_results = p_umap(
        process_one,
        [df.iloc[idx] for idx in range(len(df))],
        [niggli] * len(df),
        [primitive] * len(df),
        [graph_method] * len(df),
        [prop_list] * len(df),
        [use_space_group] * len(df),
        [tol] * len(df),
        num_cpus=num_workers,
    )

    mpid_to_results = {result["mp_id"]: result for result in unordered_results}
    ordered_results = [
        mpid_to_results[df.iloc[idx]["material_id"]] for idx in range(len(df))
    ]

    return ordered_results


class StandardScaler:
    """A :class:`StandardScaler` normalizes the features of a dataset.
    When it is fit on a dataset, the :class:`StandardScaler` learns the
        mean and standard deviation across the 0th axis.
    When transforming a dataset, the :class:`StandardScaler` subtracts the
        means and divides by the standard deviations.
    """

    def __init__(
        self,
        means: npt.NDArray[np.float64] | None = None,
        stds: npt.NDArray[np.float64] | None = None,
        replace_nan_token: float | None = None,
    ):
        """
        :param means: An optional 1D numpy array of precomputed means.
        :param stds: An optional 1D numpy array of precomputed standard deviations.
        :param replace_nan_token: A token to use to replace NaN entries in the features.
        """
        self.means = means
        self.stds = stds
        self.replace_nan_token = replace_nan_token

    def fit(self, X: npt.ArrayLike):
        """
        Learns means and standard deviations across the 0th axis of the data :code:`X`.
        :param X: A list of lists of floats (or None).
        :return: The fitted :class:`StandardScaler` (self).
        """
        X = np.array(X).astype(float)
        self.means = np.nanmean(X, axis=0)
        self.stds = np.nanstd(X, axis=0)
        self.means = np.where(
            np.isnan(self.means), np.zeros(self.means.shape), self.means
        )
        self.stds = np.where(np.isnan(self.stds), np.ones(self.stds.shape), self.stds)
        self.stds = np.where(self.stds == 0, np.ones(self.stds.shape), self.stds)

        return self

    def transform(self, X: npt.ArrayLike):
        """
        Transforms the data by subtracting the means and dividing by the standard deviations.
        :param X: A list of lists of floats (or None).
        :return: The transformed data with NaNs replaced by :code:`self.replace_nan_token`.
        """
        X = np.array(X).astype(float)
        transformed_with_nan = (X - self.means) / self.stds
        transformed_with_none = np.where(
            np.isnan(transformed_with_nan), self.replace_nan_token, transformed_with_nan
        )

        return transformed_with_none

    def inverse_transform(self, X: npt.ArrayLike):
        """
        Performs the inverse transformation by multiplying by the standard deviations and adding the means.
        :param X: A list of lists of floats.
        :return: The inverse transformed data with NaNs replaced by :code:`self.replace_nan_token`.
        """
        X = np.array(X).astype(float)
        transformed_with_nan = X * self.stds + self.means
        transformed_with_none = np.where(
            np.isnan(transformed_with_nan), self.replace_nan_token, transformed_with_nan
        )

        return transformed_with_none
