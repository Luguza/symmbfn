from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse
from torch_scatter import scatter

from symmbfn.common.constants import (
    NUM_AXIS_SYMMETRIES,
    NUM_SPACEGROUPS,
    NUM_SYMMETRY_AXES,
)

# from einops import rearrange, repeat


# Adapted from github.com/sibasmarak/SymmCD, symmcd/pl_modules/diffusion_w_site_symm.py.
class SinusoidalTimeEmbeddings(nn.Module):
    """Sinusoidal embedding of a scalar time, as in "Attention is all you need"."""

    def __init__(self, dim: int):
        """Embed a time t with K angular frequencies
        omega_k = 10000^(-k / (K - 1)), k = 0, ..., K - 1, spaced geometrically from
        omega_0 = 1 down to omega_{K-1} = 1/10000::

            emb(t) = [sin(omega_k t) for all k;  cos(omega_k t) for all k] in R^dim,
            dim = 2K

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
        angles = time[:, None] * frequencies[None, :]  # [num_times, 1, K]: omega_k t
        embeddings = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return embeddings.squeeze(1)


class PropertyEmbedding(nn.Module):
    """Embedding of a scalar crystal property for classifier-free guidance."""

    def __init__(self, dim: int, drop_probability: float):
        """Embed a property c, or its absence, with a two-layer MLP phi_c and a
        learned vector e_null::

            E_c(c) = phi_c(c),  E_c(no property) = e_null

        Args:
            dim: output size.
            drop_probability: probability per crystal of replacing phi_c(c) by
                e_null in training mode.
        """
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null_embedding = nn.Parameter(torch.randn(dim))  # learned null embedding
        self.drop_probability = drop_probability

    def forward(self, prop: torch.Tensor | None, num_crystals: int) -> torch.Tensor:
        """Embed the property of each crystal.

        Args:
            prop: [num_crystals] property values c, or None for no property.
            num_crystals: number of crystals in the batch.

        Returns:
            [num_crystals, dim] embeddings E_c.
        """
        null_embeddings = self.null_embedding.expand(num_crystals, -1)
        if prop is None:
            return null_embeddings
        embeddings = self.mlp(prop.unsqueeze(-1))
        if not self.training:
            return embeddings
        is_dropped = (
            torch.rand(num_crystals, 1, device=prop.device) < self.drop_probability
        )
        return torch.where(is_dropped, null_embeddings, embeddings)


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class SinusoidsEmbedding(nn.Module):
    """Periodic Fourier embedding of fractional vectors."""

    def __init__(self, n_frequencies: int = 10, n_space: int = 3):
        """Embed a fractional vector x with D components and K angular frequencies
        omega_k = 2 pi k, k = 0, ..., K - 1. Integer k makes psi(x + n) = psi(x) for
        every n in Z^D::

            psi(x) = [sin(omega_k x_d) for all d, k;  cos(omega_k x_d) for all d, k]
                     in R^dim,  dim = 2DK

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
            [num_vectors, dim] embeddings psi(x).
        """
        # [num_vectors, D, K]: omega_k x_d
        angles = x.unsqueeze(-1) * self.frequencies[None, None, :].to(x.device)
        angles = angles.reshape(-1, self.n_frequencies * self.n_space)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class CSPLayer(nn.Module):
    """Residual message passing layer on the fully connected graph of each crystal."""

    def __init__(
        self,
        hidden_dim: int = 128,
        act_fn: nn.Module = nn.SiLU(),
        dis_emb: SinusoidsEmbedding | None = None,
        ln: bool = False,
        latent_dim: int = 256,
    ):
        """Update the node features h of every node i from messages over its edges::

            h_norm_i = LN(h_i)
            m_ij = phi_m(h_norm_i, h_norm_j, lattice_emb, psi(x_j - x_i))
            m_i = mean over the edges (i, j) of m_ij
            h_i <- h_i + phi_h(h_norm_i, m_i)

        phi_m and phi_h are two-layer MLPs with act_fn after each layer, lattice_emb
        is the lattice embedding of the node's crystal and psi the distance
        embedding.

        Args:
            hidden_dim: size of the node features h.
            act_fn: activation after each MLP layer.
            dis_emb: distance embedding psi; None feeds the raw differences x_j - x_i.
            ln: apply the LayerNorm LN; without it, h_norm = h.
            latent_dim: size of the lattice embedding lattice_emb.
        """
        super().__init__()

        self.dis_dim = 3
        self.dis_emb = dis_emb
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
        """Compute the message m_ij of every edge.

        Args:
            node_features: [num_nodes, hidden_dim] features h_norm.
            frac_coords: [num_nodes, 3] fractional coordinates x; used only when
                frac_diff is None.
            lattices: [num_crystals, latent_dim] lattice embeddings lattice_emb.
            edge_index: [2, num_edges] receiving node i and sending node j of each
                edge.
            edge2graph: [num_edges] index of the crystal in the batch that each
                edge belongs to.
            frac_diff: [num_edges, 3] differences x_j - x_i, or None to compute them.

        Returns:
            [num_edges, hidden_dim] messages m_ij.
        """
        hi, hj = node_features[edge_index[0]], node_features[edge_index[1]]
        if frac_diff is None:
            xi, xj = frac_coords[edge_index[0]], frac_coords[edge_index[1]]
            frac_diff = xj - xi  # % 1.
        if self.dis_emb is not None:
            frac_diff = self.dis_emb(frac_diff)
        lattice_per_edge = lattices[edge2graph]
        edges_input = torch.cat([hi, hj, lattice_per_edge, frac_diff], dim=1)

        messages = self.edge_mlp(edges_input)
        return messages

    def node_model(
        self,
        node_features: torch.Tensor,
        messages: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        """Average the messages at each receiving node and apply phi_h.

        Args:
            node_features: [num_nodes, hidden_dim] features h_norm.
            messages: [num_edges, hidden_dim] messages m_ij.
            edge_index: [2, num_edges] receiving node i and sending node j of each
                edge.

        Returns:
            [num_nodes, hidden_dim] updates phi_h(h_norm_i, m_i).
        """
        agg = scatter(
            messages,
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
        """Apply the layer.

        Args:
            node_features: [num_nodes, hidden_dim] features h.
            frac_coords: [num_nodes, 3] fractional coordinates x; used only when
                frac_diff is None.
            lattices: [num_crystals, latent_dim] lattice embeddings lattice_emb.
            edge_index: [2, num_edges] receiving node i and sending node j of each
                edge.
            edge2graph: [num_edges] index of the crystal in the batch that each
                edge belongs to.
            frac_diff: [num_edges, 3] differences x_j - x_i, or None to compute them.

        Returns:
            [num_nodes, hidden_dim] updated features h_i + phi_h(h_norm_i, m_i).
        """
        node_input = node_features
        if self.ln:
            node_features = self.layer_norm(node_input)
        messages = self.edge_model(
            node_features, frac_coords, lattices, edge_index, edge2graph, frac_diff
        )
        node_output = self.node_model(node_features, messages, edge_index)
        return node_input + node_output


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/cspnet.py.
class CSPNet(nn.Module):
    """Message passing network that predicts the asymmetric unit, site symmetries and
    lattice of a crystal."""

    def __init__(
        self,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        num_layers: int = 6,
        num_atom_types: int = 1,
        act_fn: str = "silu",
        dis_emb: str = "sin",
        num_freqs: int = 10,
        ln: bool = True,
        smooth: bool = True,
        pred_atom_type: bool = True,
        pred_scalar: bool = False,
        property_conditioning: bool = False,
        property_drop_probability: float = 0.1,
    ):
        """Embed each node (atom) i, apply num_layers CSPLayers, then read out::

            h_i = W_in concat(E_a(a_i), tau(t), E_G(G), sum_k W_s s_ik, W_x x_i)
            lattice_emb = W_L L
            h <- CSPLayer(h, x, lattice_emb), num_layers times
            h_norm_i = LN(h_i)
            x_pred_i = W_x' h_norm_i
            a_pred_i = softmax(W_a h_norm_i)
            s_pred_ik = softmax((W_s' h_norm_i)_k)
            L_pred = W_L' g,  g = mean over the nodes of the crystal of h_norm_i

        a_i is the atom type (a probability vector if smooth, else an integer), t
        the time, G the space group, s_ik in R^13 the probabilities of the 13
        symmetries on axis k = 1, ..., 15, x_i the fractional coordinates and L the
        lattice; tau is the sinusoidal time embedding. With property_conditioning,
        the property embedding E_c(c) is appended to the concatenation in h_i.

        Args:
            hidden_dim: size of the node features h.
            latent_dim: size of each input embedding and of lattice_emb.
            num_layers: number of CSPLayers.
            num_atom_types: number of atom types, i.e. the largest atomic number.
            act_fn: activation of the CSPLayers; only "silu" is supported.
            dis_emb: "sin" for the periodic distance embedding, "none" for the raw
                differences x_j - x_i.
            num_freqs: number of frequencies K of the distance embedding.
            ln: apply LayerNorm in each CSPLayer and before the heads.
            smooth: embed atom types as probabilities with a linear layer; else
                look up integer atom types 1, ..., num_atom_types.
            pred_atom_type: add the atom-type head a_pred.
            pred_scalar: return one scalar per crystal from g instead of the heads.
            property_conditioning: condition on a scalar property c of each crystal.
            property_drop_probability: probability per crystal of hiding c in
                training mode.
        """
        super().__init__()

        self.smooth = smooth
        if self.smooth:
            self.atom_type_embedding = nn.Linear(num_atom_types, latent_dim)
        else:
            self.atom_type_embedding = nn.Embedding(num_atom_types, latent_dim)
        self.spacegroup_embedding = nn.Embedding(NUM_SPACEGROUPS + 1, latent_dim)
        self.coord_embedding = nn.Linear(3, latent_dim)
        self.sym_axis_embedding = nn.Linear(NUM_AXIS_SYMMETRIES, latent_dim)
        self.sym_embedding = nn.Linear(latent_dim, latent_dim)
        self.property_conditioning = property_conditioning
        num_node_inputs = 5
        if self.property_conditioning:
            self.property_embedding = PropertyEmbedding(
                latent_dim, property_drop_probability
            )
            num_node_inputs += 1
        self.node_embedding = nn.Linear(num_node_inputs * latent_dim, hidden_dim)
        self.lattice_embedding = nn.Linear(6, latent_dim)
        if act_fn == "silu":
            self.act_fn = nn.SiLU()
        if dis_emb == "sin":
            self.dis_emb = SinusoidsEmbedding(n_frequencies=num_freqs)
        elif dis_emb == "none":
            self.dis_emb = None
        for i in range(0, num_layers):
            self.add_module(
                f"csp_layer_{i}",
                CSPLayer(
                    hidden_dim,
                    self.act_fn,
                    self.dis_emb,
                    ln=ln,
                    latent_dim=latent_dim,
                ),
            )
        self.num_layers = num_layers
        self.coord_out = nn.Linear(hidden_dim, 3)
        self.lattice_out = nn.Linear(hidden_dim, 6, bias=False)
        self.pred_atom_type = pred_atom_type
        self.ln = ln
        if self.ln:
            self.final_layer_norm = nn.LayerNorm(hidden_dim)
        if self.pred_atom_type:
            self.atom_type_out = nn.Sequential(
                nn.Linear(hidden_dim, num_atom_types), nn.Softmax(dim=1)
            )
        self.pred_scalar = pred_scalar
        if self.pred_scalar:
            self.scalar_out = nn.Linear(hidden_dim, 1)
        self.symm_out = nn.Linear(hidden_dim, NUM_SYMMETRY_AXES * NUM_AXIS_SYMMETRIES)
        self.time_embedding = SinusoidalTimeEmbeddings(latent_dim)

    def gen_edges(self, num_atoms: torch.Tensor, frac_coords: torch.Tensor):
        """Fully connect the nodes of each crystal, self-loops included.

        Args:
            num_atoms: [num_crystals] nodes per crystal.
            frac_coords: [num_nodes, 3] fractional coordinates x.

        Returns:
            edges: [2, num_edges] node pairs (i, j), num_edges = sum of num_atoms^2.
            frac_diff: [num_edges, 3] differences x_j - x_i.
        """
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
        """Predict the crystal variables.

        Args:
            t: [num_crystals, 1] times.
            atom_types: [num_nodes, num_atom_types] type probabilities if smooth, else
                [num_nodes] integer atom types.
            frac_coords: [num_nodes, 3] fractional coordinates x.
            lattices: [num_crystals, 6] lattice parameters L.
            num_atoms: [num_crystals] nodes per crystal.
            node2graph: [num_nodes] index of the crystal in the batch that each
                node belongs to.
            site_syms: [num_nodes * 15, 13] site-symmetry probabilities s, one
                row per node and axis.
            spacegroup: [num_crystals] space-group numbers G.
            prop: [num_crystals] property values c, or None for no property; used
                only with property_conditioning.

        Returns:
            If pred_scalar, [num_crystals, 1] scalars. Else the tuple
            lattice_out [num_crystals, 6] L_pred, coord_out [num_nodes, 3] x_pred,
            atom_type_probs [num_nodes, num_atom_types] a_pred (only if
            pred_atom_type) and sym_out [num_nodes, 15, 13] s_pred.
        """
        t = self.time_embedding(t)
        spacegroup = self.spacegroup_embedding(spacegroup)
        sym_axis_emb = self.sym_axis_embedding(site_syms)
        sym_axis_emb = sym_axis_emb.view((atom_types.shape[0], NUM_SYMMETRY_AXES, -1))
        sym_axis_emb = torch.sum(sym_axis_emb, dim=1)
        coord_emb = self.coord_embedding(frac_coords)
        edges, frac_diff = self.gen_edges(num_atoms, frac_coords)

        edge2graph = node2graph[edges[0]]
        if self.smooth:
            atom_type_emb = self.atom_type_embedding(atom_types)
        else:
            atom_type_emb = self.atom_type_embedding(atom_types - 1)

        t_per_atom = t.repeat_interleave(num_atoms, dim=0)
        spacegroup_per_atom = spacegroup.repeat_interleave(num_atoms, dim=0)
        node_inputs = [
            atom_type_emb,
            t_per_atom,
            spacegroup_per_atom,
            sym_axis_emb,
            coord_emb,
        ]
        if self.property_conditioning:
            property_emb = self.property_embedding(prop, num_crystals=len(num_atoms))
            node_inputs.append(property_emb.repeat_interleave(num_atoms, dim=0))
        node_features = self.node_embedding(torch.cat(node_inputs, dim=1))
        lattices = self.lattice_embedding(lattices)

        for i in range(0, self.num_layers):
            node_features = self._modules[f"csp_layer_{i}"](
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
        sym_out = sym_out.view(-1, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
        sym_out = F.softmax(sym_out, dim=-1)
        graph_features = scatter(node_features, node2graph, dim=0, reduce="mean")

        if self.pred_scalar:
            return self.scalar_out(graph_features)

        lattice_out = self.lattice_out(graph_features)
        if self.pred_atom_type:
            atom_type_probs = self.atom_type_out(node_features)
            return lattice_out, coord_out, atom_type_probs, sym_out

        return lattice_out, coord_out, sym_out
