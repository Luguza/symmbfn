from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# from absl import logging
from symmbfn.common.data_utils import mask_ks, sg_to_ks_mask
from symmbfn.model.bfn.bfn_base import bfnBase
from symmbfn.model.cspnet.cspnet import CSPNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PI = math.pi
SYM_GROUPS = 13


class bfn4DNG(bfnBase):
    """Bayesian flow network for de novo generation (DNG) of symmetric crystals.

    Generates atom types, Wyckoff site symmetries, fractional coordinates of the
    asymmetric unit and the lattice ks, given a space group and atom count.

    Args:
        dynamics: Network that predicts all variables from the current inputs.
        beta1: Final accuracy beta(1) of the atom-type flow.
        beta1_sym: Final accuracy beta(1) of the site-symmetry flow.
        smooth: Unused.
        pred_type: Unused.
        max_atoms: Number of atom-type classes K.
        max_axes: Number of site-symmetry axes per atom.
        max_syms: Number of symmetry classes K per axis.
        device: Device for the schedule constants.
        sigma1_coord: Final standard deviation sigma1 of the coordinate flow.
        sigma1_lattice: Final standard deviation sigma1 of the lattice flow.
        sample_steps: Default number of sampling steps n.
        t_min: Smallest time used, to keep gamma(t) away from 0.
    """

    def __init__(
        self,
        dynamics: CSPNet,
        beta1: float,
        beta1_sym: float,
        smooth: bool = True,
        pred_type: bool = True,
        max_atoms: int = 100,
        max_axes: int = 15,
        max_syms: int = 13,
        device: torch.device = DEVICE,
        sigma1_coord: float = 0.02,
        sigma1_lattice: float = 0.02,
        sample_steps: int = 500,
        t_min: float = 0.0001,
    ):
        super().__init__()
        self.max_atoms = max_atoms
        self.max_axes = max_axes
        self.max_syms = max_syms
        self.cspnet = dynamics

        self.device = device
        self.sigma1_coord = torch.tensor(
            sigma1_coord, dtype=torch.float32, device=self.device
        )
        self.sigma1_lattice = torch.tensor(
            sigma1_lattice, dtype=torch.float32, device=self.device
        )
        self.beta1 = torch.tensor(beta1, dtype=torch.float32, device=self.device)
        self.beta1_sym = torch.tensor(
            beta1_sym, dtype=torch.float32, device=self.device
        )
        self.sample_steps = sample_steps
        self.t_min = t_min

    def interdependency_modeling(
        self,
        time: torch.Tensor,
        mu_pos_t: torch.Tensor,
        gamma_coord: torch.Tensor,
        theta_type: torch.Tensor,
        mu_lattice_t: torch.Tensor,
        gamma_lattice: torch.Tensor,
        num_atoms: torch.Tensor,
        theta_sym: torch.Tensor,
        spacegroup: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        prop: torch.Tensor | None = None,
        inference: bool = False,
    ):
        """Predict the clean data from the current input distributions.

        The network predicts the noise eps of the continuous variables. The data
        prediction follows from the Bayesian flow mean mu = gamma x + sqrt(gamma
        (1 - gamma)) eps:

            x_pred = mu / gamma - sqrt((1 - gamma) / gamma) * eps_pred

        Coordinates are then wrapped into [0, 1), and the lattice ks are projected
        onto the subspace allowed by the space group.

        Args:
            time: [B, 1] time per crystal.
            mu_pos_t: [N, 3] coordinate means of the N asymmetric atoms.
            gamma_coord: [N, 1] gamma(t) of the coordinate flow.
            theta_type: [N, max_atoms] atom-type probabilities.
            mu_lattice_t: [B, 6] lattice ks means of the B crystals.
            gamma_lattice: [B, 1] gamma(t) of the lattice flow.
            num_atoms: [B] asymmetric atoms per crystal.
            theta_sym: [N * max_axes, max_syms] site-symmetry probabilities.
            spacegroup: [B] space-group numbers.
            segment_ids: [N] crystal index of each atom.
            prop: [B] conditioning property, or None.
            inference: Unused.

        Returns:
            coord_pred: [N, 3] predicted fractional coordinates in [0, 1).
            k_hat: [N, max_atoms] predicted atom-type probabilities.
            lattice_pred: [B, 6] predicted ks, masked by the space group.
            sym_out: [N * max_axes, max_syms] predicted site-symmetry probabilities.
        """

        lattice_final, coord_final, k_hat, sym_out = self.cspnet(
            time,
            theta_type,
            mu_pos_t,
            mu_lattice_t,
            num_atoms,
            segment_ids,
            theta_sym,
            spacegroup,
            prop,
        )

        eps_lattice_pred = lattice_final  # + mu_lattice_t
        eps_lattice_pred = torch.clamp(eps_lattice_pred, min=-10, max=10)
        lattice_pred = (
            mu_lattice_t / gamma_lattice
            - torch.sqrt((1 - gamma_lattice) / gamma_lattice) * eps_lattice_pred
        )
        ks_mask, ks_add = sg_to_ks_mask(spacegroup)
        lattice_pred = mask_ks(lattice_pred, ks_mask, ks_add)

        eps_coord_pred = coord_final + mu_pos_t

        eps_coord_pred = torch.clamp(eps_coord_pred, min=-10, max=10)

        coord_pred = (
            mu_pos_t / gamma_coord
            - torch.sqrt((1 - gamma_coord) / gamma_coord) * eps_coord_pred
        )
        coord_pred = coord_pred % 1.0
        # coord_pred = torch.clamp(coord_pred, 0, 1)
        sym_out = sym_out.view((-1, self.max_syms))
        return coord_pred, k_hat, lattice_pred, sym_out

    def continuous_time_losses(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        pos: torch.Tensor,
        ks: torch.Tensor,
        num_atoms: torch.Tensor,
        spacegroup: torch.Tensor,
        site_syms: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        prop: torch.Tensor | None = None,
    ):
        """Continuous-time training losses at one time t per crystal.

        Samples the Bayesian flow of every variable at t, predicts the clean data
        once, and returns the L_inf loss of each variable separately.

        Args:
            t: [B, 1] time per crystal, drawn from U(0, 1).
            x: [N] atom-type indices of the N asymmetric atoms.
            pos: [N, 3] fractional coordinates of the asymmetric atoms.
            ks: [B, 6] lattice ks.
            num_atoms: [B] asymmetric atoms per crystal.
            spacegroup: [B] space-group numbers.
            site_syms: One-hot site symmetries, max_axes rows of max_syms per atom.
            segment_ids: [N] crystal index of each atom.
            prop: [B] conditioning property, or None.

        Returns:
            posloss: [N] coordinate loss per atom.
            type_loss: [N] atom-type loss per atom.
            latticeloss: [B] lattice loss per crystal.
            sym_loss: [N * max_axes] site-symmetry loss per axis.
            assets: (mu_coord, k_hat, coord_pred, gamma_coord) for inspection.
        """
        ks = ks.view(-1, 6)
        types = torch.nn.functional.one_hot(x, num_classes=self.max_atoms)
        site_syms = site_syms.view((-1, site_syms.size()[-1]))
        # type = torch.unsqueeze(x, dim=-1)
        mask = t > self.t_min
        # bayesian update
        atom_time = t.index_select(0, segment_ids)
        atom_mask = atom_time > self.t_min
        t = torch.clamp(t, min=self.t_min)
        atom_time = torch.clamp(atom_time, min=self.t_min)

        theta_type = self.discrete_bayesian_flow(x=types, t=atom_time, beta1=self.beta1)
        theta_sym = self.discrete_bayesian_flow(
            x=site_syms,
            t=atom_time.repeat_interleave(self.max_axes).unsqueeze(-1),
            beta1=self.beta1_sym,
        )
        # sigma1_coord = self.sigma1_coord / (num_atoms.index_select(0, segment_ids).view(-1, 1).float()**(1/3))

        # mu_coord, gamma_coord = self.continuous_cyclic_var_bayesian_update(
        #    atom_time, sigma1=self.sigma1_coord, x=pos
        # ) #new
        mu_coord, gamma_coord = self.continuous_bayesian_flow(
            x=pos, t=atom_time, sigma1=self.sigma1_coord
        )
        mu_coord = mu_coord % 1.0
        mu_lattice, gamma_lattice = self.continuous_bayesian_flow(
            x=ks, t=t, sigma1=self.sigma1_lattice
        )

        ks_mask, ks_add = sg_to_ks_mask(spacegroup)
        mu_lattice = mask_ks(mu_lattice, ks_mask, ks_add)

        mu_coord = torch.where(atom_mask, mu_coord, torch.zeros_like(mu_coord))
        mu_lattice = torch.where(mask, mu_lattice, torch.zeros_like(mu_lattice))

        coord_pred, k_hat, lattice_pred, sym_out = self.interdependency_modeling(
            t,
            mu_pos_t=mu_coord,
            gamma_coord=gamma_coord,
            theta_type=theta_type,
            mu_lattice_t=mu_lattice,
            gamma_lattice=gamma_lattice,
            num_atoms=num_atoms,
            segment_ids=segment_ids,
            theta_sym=theta_sym,
            spacegroup=spacegroup,
            prop=prop,
        )

        posloss = self.continuous_time_loss_for_cyclic_continuous_data(
            x=pos, x_pred=coord_pred, t=atom_time, sigma1=self.sigma1_coord
        )
        latticeloss = self.continuous_time_loss_for_continuous_data(
            x=ks, x_pred=lattice_pred, t=t, sigma1=self.sigma1_lattice
        )
        type_loss = self.continuous_time_loss_for_discrete_data(
            x=types, x_pred=k_hat, t=atom_time, beta1=self.beta1
        )

        sym_loss = self.continuous_time_loss_for_discrete_data(
            x=site_syms,
            x_pred=sym_out,
            t=atom_time.repeat_interleave(self.max_axes),
            beta1=self.beta1_sym,
        )

        return (
            posloss,
            type_loss,
            latticeloss,
            sym_loss,
            (mu_coord, k_hat, coord_pred, gamma_coord),
        )

    def forward(
        self,
        n_nodes: int,
        num_atoms: torch.Tensor,
        num_crystals: int,
        spacegroup: torch.Tensor,
        prop: torch.Tensor | None,
        sample_steps: int | None = None,
        segment_ids: torch.Tensor | None = None,
    ):
        """Sample crystals with n Bayesian update steps from the priors.

        Starts from mu = 0 for coordinates and ks, and uniform probabilities for
        atom types and site symmetries. At step i = 1..n, with t = (i - 1) / n, it
        predicts the data, draws a sender sample from the prediction and updates:

            continuous: alpha_i = sigma1^(-2i/n) * (1 - sigma1^(2/n))
                        y ~ N(x_pred, 1 / alpha_i)
                        mu <- (rho * mu + alpha_i * y) / (rho + alpha_i),
                        rho <- rho + alpha_i
            discrete:   alpha_i = beta1 * (2i - 1) / n^2
                        e_k ~ Categorical(predicted probabilities)
                        y ~ N(alpha_i * (K e_k - 1), alpha_i * K * I)
                        theta <- normalise(exp(y) * theta)

        A final prediction at t = 1 gives the sample.

        Args:
            n_nodes: Total number of asymmetric atoms N in the batch.
            num_atoms: [B] asymmetric atoms per crystal.
            num_crystals: Number of crystals B.
            spacegroup: [B] space-group numbers.
            prop: [B] conditioning property, or None.
            sample_steps: Number of steps n, or None for self.sample_steps.
            segment_ids: [N] crystal index of each atom.

        Returns:
            A one-element list with the tuple (coords [N, 3], atom types one-hot
            [N, max_atoms], ks [B, 6], site symmetries one-hot [N, 15, 13]).
        """
        mu_pos_t = torch.zeros((n_nodes, 3)).to(self.device)  # [N, 4] coordinates prior
        mu_lattice_t = torch.zeros((num_crystals, 6)).to(self.device)

        ro_coord = torch.tensor(1, dtype=torch.float32).to(self.device)
        ro_lattice = torch.tensor(1, dtype=torch.float32).to(self.device)

        theta_type = torch.ones((n_nodes, self.max_atoms)).to(self.device) * (
            1 / self.max_atoms
        )
        theta_sym = torch.ones((n_nodes * self.max_axes, self.max_syms)).to(
            self.device
        ) * (1 / self.max_syms)

        if sample_steps is None:
            sample_steps = self.sample_steps
        theta_traj = []
        for i in range(1, sample_steps + 1):
            t = torch.ones((num_crystals, 1)).to(self.device) * (i - 1) / sample_steps
            t = torch.clamp(t, min=self.t_min)
            atom_time = t.index_select(0, segment_ids)
            gamma_coord = 1 - torch.pow(self.sigma1_coord, 2 * atom_time)
            gamma_lattice = 1 - torch.pow(self.sigma1_lattice, 2 * t)

            coord_pred, k_hat, lattice_pred, sym_out = self.interdependency_modeling(
                time=t,
                mu_pos_t=mu_pos_t,
                gamma_coord=gamma_coord,
                theta_type=theta_type,
                mu_lattice_t=mu_lattice_t,
                gamma_lattice=gamma_lattice,
                num_atoms=num_atoms,
                theta_sym=theta_sym,
                spacegroup=spacegroup,
                segment_ids=segment_ids,
                prop=prop,
                inference=True,
            )
            # -------coords
            alpha_coord = torch.pow(self.sigma1_coord, -2 * i / sample_steps) * (
                1 - torch.pow(self.sigma1_coord, 2 / sample_steps)
            )
            y_coord = coord_pred + torch.randn_like(coord_pred) * torch.sqrt(
                1 / alpha_coord
            )
            # y_coord = y_coord % 1.0
            mu_pos_t = (ro_coord * mu_pos_t + alpha_coord * y_coord) / (
                ro_coord + alpha_coord
            )
            mu_pos_t = mu_pos_t % 1.0
            ro_coord = ro_coord + alpha_coord
            # ----------------lattice
            alpha_lattice = torch.pow(self.sigma1_lattice, -2 * i / sample_steps) * (
                1 - torch.pow(self.sigma1_lattice, 2 / sample_steps)
            )
            y_lattice = lattice_pred + torch.randn_like(lattice_pred) * torch.sqrt(
                1 / alpha_lattice
            )
            mu_lattice_t = (ro_lattice * mu_lattice_t + alpha_lattice * y_lattice) / (
                ro_lattice + alpha_lattice
            )

            ks_mask, ks_add = sg_to_ks_mask(spacegroup)
            mu_lattice_t = mask_ks(mu_lattice_t, ks_mask, ks_add)
            ro_lattice = ro_lattice + alpha_lattice

            # ------------types
            alpha_type = self.beta1 * ((2 * i - 1) / sample_steps**2)
            e_k = F.one_hot(
                torch.multinomial(k_hat, num_samples=1), self.max_atoms
            ).squeeze()
            mu = alpha_type * (self.max_atoms * e_k - 1)
            y_type = mu + torch.randn_like(k_hat) * torch.sqrt(
                alpha_type * self.max_atoms
            )
            theta_type_dash = torch.exp(y_type) * theta_type

            theta_type = theta_type_dash / theta_type_dash.sum(dim=1).unsqueeze(1)

            # ----------syms
            alpha_sym = self.beta1_sym * ((2 * i - 1) / sample_steps**2)
            es_k = F.one_hot(
                torch.multinomial(sym_out, num_samples=1), self.max_syms
            ).squeeze()
            mu_syms = alpha_sym * (self.max_syms * es_k - 1)
            y_syms = mu_syms + torch.randn_like(sym_out) * torch.sqrt(
                alpha_sym * self.max_syms
            )
            theta_sym_dash = torch.exp(y_syms) * theta_sym

            theta_sym = theta_sym_dash / theta_sym_dash.sum(dim=1).unsqueeze(1)

        mu_pos_final, k_hat_final, mu_lattice_final, sym_final_out = (
            self.interdependency_modeling(
                time=torch.ones((num_crystals, 1)).to(self.device),
                mu_pos_t=mu_pos_t,
                gamma_coord=1 - self.sigma1_coord**2,
                theta_type=theta_type,
                mu_lattice_t=mu_lattice_t,
                gamma_lattice=1 - self.sigma1_lattice**2,
                num_atoms=num_atoms,
                theta_sym=theta_sym,
                spacegroup=spacegroup,
                segment_ids=segment_ids,
                prop=prop,
                inference=True,
            )
        )

        type_final = F.one_hot(
            torch.multinomial(k_hat_final, num_samples=1), self.max_atoms
        ).squeeze()
        sym_final = F.one_hot(
            torch.multinomial(sym_final_out, num_samples=1), self.max_syms
        ).squeeze()
        sym_final = sym_final.view(-1, 15, 13)
        theta_traj.append((mu_pos_final, type_final, mu_lattice_final, sym_final))
        return theta_traj
