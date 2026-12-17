from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse
from torch_scatter import scatter

# from einops import rearrange, repeat

MAX_ATOMIC_NUM = 100


# Adapted from github.com/sibasmarak/SymmCD, symmcd/pl_modules/diffusion_w_site_symm.py.
class SinusoidalTimeEmbeddings(nn.Module):
    """Sinusoidal embedding of a scalar time, as in "Attention is all you need"."""

    def __init__(self, dim: int):
        """Embed a time t with K angular frequencies ω_k = 10000^(−k / (K − 1)),
        k = 0, …, K − 1, spaced geometrically from ω_0 = 1 down to ω_{K−1} = 1/10000:

            emb(t) = [sin(ω_k t) for all k;  cos(ω_k t) for all k] ∈ ℝ^dim,  dim = 2K

        Args:
            dim: output size 2K; even, so it splits into K sines and K cosines.
        """
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Embed each time.

        Args:
            time: [num_times, 1] times.

        Returns:
            [num_times, dim] embeddings emb(t).
        """
        frequency_count = self.dim // 2  # number of frequencies K
        log_frequency_step = math.log(10000) / (frequency_count - 1)
        frequencies = torch.exp(
            -log_frequency_step * torch.arange(frequency_count, device=time.device)
        )
        angles = time[:, None] * frequencies[None, :]  # [num_times, 1, K]: ω_k t
        embeddings = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return embeddings.squeeze(1)


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class SinusoidsEmbedding(nn.Module):
    """Periodic Fourier embedding of fractional vectors."""

    def __init__(self, n_frequencies: int = 10, n_space: int = 3):
        """Embed a fractional vector x with D components and K angular frequencies
        ω_k = 2πk, k = 0, …, K − 1. Integer k makes ψ(x + n) = ψ(x) for every n ∈ ℤ^D:

            ψ(x) = [sin(ω_k x_d) for all d, k;  cos(ω_k x_d) for all d, k] ∈ ℝ^dim,
            dim = 2DK

        Args:
            n_frequencies: number of frequencies K.
            n_space: number of components D of x.
        """
        super().__init__()
        self.n_frequencies = n_frequencies
        self.n_space = n_space
        self.frequencies = 2 * math.pi * torch.arange(self.n_frequencies)
        self.dim = self.n_frequencies * 2 * self.n_space

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed each vector.

        Args:
            x: [num_vectors, D] fractional vectors.

        Returns:
            [num_vectors, dim] embeddings ψ(x).
        """
        # [num_vectors, D, K]: ω_k x_d
        angles = x.unsqueeze(-1) * self.frequencies[None, None, :].to(x.device)
        angles = angles.reshape(-1, self.n_frequencies * self.n_space)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class CSPLayer(nn.Module):
    """Message passing layer for cspnet."""

    def __init__(
        self,
        hidden_dim: int = 128,
        act_fn: nn.Module = nn.SiLU(),
        dis_emb: SinusoidsEmbedding | None = None,
        ln: bool = False,
        ip: bool = False,
        latent_dim: int = 256,
    ):
        super().__init__()

        self.dis_dim = 3
        self.dis_emb = dis_emb
        self.ip = ip
        if dis_emb is not None:
            self.dis_dim = dis_emb.dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + latent_dim + self.dis_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )
        self.ln = ln
        if self.ln:
            self.layer_norm = nn.LayerNorm(hidden_dim)

    def edge_model(
        self,
        node_features: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices: torch.Tensor,
        edge_index: torch.Tensor,
        edge2graph: torch.Tensor,
        frac_diff: torch.Tensor | None = None,
    ):

        hi, hj = node_features[edge_index[0]], node_features[edge_index[1]]
        if frac_diff is None:
            xi, xj = frac_coords[edge_index[0]], frac_coords[edge_index[1]]
            frac_diff = xj - xi  # % 1.
        if self.dis_emb is not None:
            frac_diff = self.dis_emb(frac_diff)
        lattice_ips_flatten = lattices
        lattice_ips_flatten_edges = lattice_ips_flatten[edge2graph]
        edges_input = torch.cat([hi, hj, lattice_ips_flatten_edges, frac_diff], dim=1)

        edge_features = self.edge_mlp(edges_input)
        return edge_features

    def node_model(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
    ):

        agg = scatter(
            edge_features,
            edge_index[0],
            dim=0,
            reduce="mean",
            dim_size=node_features.shape[0],
        )
        agg = torch.cat([node_features, agg], dim=1)
        out = self.node_mlp(agg)
        return out

    def forward(
        self,
        node_features: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices: torch.Tensor,
        edge_index: torch.Tensor,
        edge2graph: torch.Tensor,
        frac_diff: torch.Tensor | None = None,
    ):

        node_input = node_features
        if self.ln:
            node_features = self.layer_norm(node_input)
        edge_features = self.edge_model(
            node_features, frac_coords, lattices, edge_index, edge2graph, frac_diff
        )
        node_output = self.node_model(node_features, edge_features, edge_index)
        return node_input + node_output


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class CSPNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        num_layers: int = 6,
        max_atoms: int = 1,
        act_fn: str = "silu",
        dis_emb: str = "sin",
        num_freqs: int = 10,
        max_spacegroup: int = 231,
        max_syms: int = 13,
        ln: bool = True,
        ip: bool = True,
        smooth: bool = True,
        pred_type: bool = True,
        pred_scalar: bool = False,
    ):
        super().__init__()

        self.ip = ip
        self.smooth = smooth
        if self.smooth:
            self.node_embedding = nn.Linear(max_atoms, latent_dim)
        else:
            self.node_embedding = nn.Embedding(max_atoms, latent_dim)
        self.spacegroup_embedding = nn.Embedding(max_spacegroup, latent_dim)
        self.coord_embedding = nn.Linear(3, latent_dim)
        self.sym_axis_embedding = nn.Linear(max_syms, latent_dim)
        self.sym_embedding = nn.Linear(latent_dim, latent_dim)
        self.atom_latent_emb = nn.Linear(5 * latent_dim, hidden_dim)
        self.lattice_embedding = nn.Linear(6, latent_dim)
        if act_fn == "silu":
            self.act_fn = nn.SiLU()
        if dis_emb == "sin":
            self.dis_emb = SinusoidsEmbedding(n_frequencies=num_freqs)
        elif dis_emb == "none":
            self.dis_emb = None
        for i in range(0, num_layers):
            self.add_module(
                "csp_layer_%d" % i,
                CSPLayer(
                    hidden_dim,
                    self.act_fn,
                    self.dis_emb,
                    ln=ln,
                    ip=ip,
                    latent_dim=latent_dim,
                ),
            )
        self.num_layers = num_layers
        self.coord_out = nn.Linear(hidden_dim, 3)
        self.lattice_out = nn.Linear(hidden_dim, 6, bias=False)
        self.pred_type = pred_type
        self.ln = ln
        if self.ln:
            self.final_layer_norm = nn.LayerNorm(hidden_dim)
        if self.pred_type:
            self.type_out = nn.Sequential(
                nn.Linear(hidden_dim, MAX_ATOMIC_NUM), nn.Softmax(dim=1)
            )
        self.pred_scalar = pred_scalar
        if self.pred_scalar:
            self.scalar_out = nn.Linear(hidden_dim, 1)
        self.symm_out = nn.Linear(hidden_dim, 15 * 13)
        self.time_embedding = SinusoidalTimeEmbeddings(latent_dim)

    def gen_edges(self, num_atoms: torch.Tensor, frac_coords: torch.Tensor):
        """Fully connect the atoms of each crystal; return the edges and their
        fractional-coordinate differences."""
        per_crystal = [torch.ones(n, n, device=num_atoms.device) for n in num_atoms]
        fc_edges, _ = dense_to_sparse(torch.block_diag(*per_crystal))
        return fc_edges, frac_coords[fc_edges[1]] - frac_coords[fc_edges[0]]

    def forward(
        self,
        t: torch.Tensor,
        atom_types: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices: torch.Tensor,
        num_atoms: torch.Tensor,
        node2graph: torch.Tensor,
        site_syms: torch.Tensor,
        spacegroup: torch.Tensor,
        prop: torch.Tensor | None,
    ):
        t = self.time_embedding(t)
        spacegroup = self.spacegroup_embedding(spacegroup)
        sym_axis_emb = self.sym_axis_embedding(site_syms)
        sym_axis_emb = sym_axis_emb.view((atom_types.shape[0], 15, -1))
        sym_axis_emb = torch.sum(sym_axis_emb, dim=1)
        coord_emb = self.coord_embedding(frac_coords)
        edges, frac_diff = self.gen_edges(num_atoms, frac_coords)

        edge2graph = node2graph[edges[0]]
        if self.smooth:
            node_features = self.node_embedding(atom_types)
        else:
            node_features = self.node_embedding(atom_types - 1)

        t_per_atom = t.repeat_interleave(num_atoms, dim=0)
        spacegroup_per_atom = spacegroup.repeat_interleave(num_atoms, dim=0)
        node_features = torch.cat(
            [node_features, t_per_atom, spacegroup_per_atom, sym_axis_emb, coord_emb],
            dim=1,
        )
        node_features = self.atom_latent_emb(node_features)
        lattices = self.lattice_embedding(lattices)

        for i in range(0, self.num_layers):
            node_features = self._modules["csp_layer_%d" % i](
                node_features,
                frac_coords,
                lattices,
                edges,
                edge2graph,
                frac_diff=frac_diff,
            )

        if self.ln:
            node_features = self.final_layer_norm(node_features)

        coord_out = self.coord_out(node_features)
        sym_out = self.symm_out(node_features)
        sym_out = sym_out.view(-1, 15, 13)
        sym_out = F.softmax(sym_out, dim=-1)
        graph_features = scatter(node_features, node2graph, dim=0, reduce="mean")

        if self.pred_scalar:
            return self.scalar_out(graph_features)

        lattice_out = self.lattice_out(graph_features)
        if self.ip:
            lattice_out = torch.einsum("bij,bjk->bik", lattice_out, lattices)
        if self.pred_type:
            type_out = self.type_out(node_features)
            return lattice_out, coord_out, type_out, sym_out

        return lattice_out, coord_out, sym_out
