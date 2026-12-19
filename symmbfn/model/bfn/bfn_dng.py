# Structure follows bfn4MolEGNN in github.com/GenSI-THUAIR/GeoBFN,
#   core/model/bfn/bfn_base.py.

from __future__ import annotations

import torch
import torch.nn.functional as F

# from absl import logging
from symmbfn.common.constants import NUM_AXIS_SYMMETRIES, NUM_SYMMETRY_AXES
from symmbfn.common.data_utils import mask_ks, sg_to_ks_mask
from symmbfn.model.bfn.bfn_base import DEVICE, bfnBase
from symmbfn.model.cspnet.cspnet import CSPNet


class bfn4DNG(bfnBase):
    """Bayesian flow network for de novo generation (DNG) of crystals.

    Generates atom types, Wyckoff site symmetries, fractional coordinates of the
    asymmetric unit and the lattice ks, given a space group and atom count.

    Shapes: B is the number of crystals in the batch, N the number of asymmetric
    atoms over all crystals.

    Args:
        cspnet: Network that predicts all variables from the current inputs.
        beta1: Final accuracy beta(1) of the atom-type flow.
        beta1_sym: Final accuracy beta(1) of the site-symmetry flow.
        num_atom_types: Number of atom-type classes K.
        device: Device for the schedule constants.
        sigma1_coord: Final standard deviation sigma1 of the coordinate flow.
        sigma1_lattice: Final standard deviation sigma1 of the lattice flow.
        sample_steps: Default number of sampling steps n.
        t_min: Smallest time used, to keep gamma(t) away from 0.
    """

    def __init__(
        self,
        cspnet: CSPNet,
        beta1: float,
        beta1_sym: float,
        num_atom_types: int = 100,
        device: torch.device = DEVICE,
        sigma1_coord: float = 0.02,
        sigma1_lattice: float = 0.02,
        sample_steps: int = 500,
        t_min: float = 0.0001,
    ):
        super().__init__(
            cspnet=cspnet,
            beta1_sym=beta1_sym,
            num_atom_types=num_atom_types,
            device=device,
            sigma1_coord=sigma1_coord,
            sigma1_lattice=sigma1_lattice,
            sample_steps=sample_steps,
            t_min=t_min,
        )
        self.beta1 = torch.tensor(beta1, dtype=torch.float32, device=self.device)

    @staticmethod
    def guide_probabilities(
        conditional: torch.Tensor, unconditional: torch.Tensor, guidance_weight: float
    ) -> torch.Tensor:
        """Classifier-free guidance of class probabilities (Ho & Salimans, 2022).

            p = softmax(ln p_uncond + w * (ln p_cond - ln p_uncond))

        Args:
            conditional: [..., K] probabilities p_cond predicted with the property.
            unconditional: [..., K] probabilities p_uncond predicted without it.
            guidance_weight: Guidance weight w; the paper's weight is w - 1.

        Returns:
            [..., K] guided probabilities p.
        """
        smallest = torch.finfo(conditional.dtype).tiny  # keeps ln(0) finite
        guided_logits = torch.lerp(
            unconditional.clamp(min=smallest).log(),
            conditional.clamp(min=smallest).log(),
            guidance_weight,
        )
        return F.softmax(guided_logits, dim=-1)

    def interdependency_modeling(
        self,
        time: torch.Tensor,
        mu_pos_t: torch.Tensor,
        gamma_coord: torch.Tensor,
        theta_atom_type: torch.Tensor,
        mu_lattice_t: torch.Tensor,
        gamma_lattice: torch.Tensor,
        num_atoms: torch.Tensor,
        theta_sym: torch.Tensor,
        spacegroup: torch.Tensor,
        segment_ids: torch.Tensor,
        prop: torch.Tensor | None = None,
        inference: bool = False,
        guidance_weight: float = 1.0,
    ):
        """Predict the clean data from the current input distributions.

        The network predicts the noise eps of the continuous variables. The data
        prediction follows from the Bayesian flow mean mu = gamma x + sqrt(gamma
        (1 - gamma)) eps:

            x_pred = mu / gamma - sqrt((1 - gamma) / gamma) * eps_pred

        Coordinates are then wrapped into [0, 1), and the lattice ks are projected
        onto the subspace allowed by the space group.

        If the guidance weight w is not 1, a second network call without the
        property gives the classifier-free guidance

            eps_pred = eps_uncond + w * (eps_cond - eps_uncond)

        and the same combination of the log-probabilities of the discrete variables.

        Args:
            time: [B, 1] time per crystal.
            mu_pos_t: [N, 3] coordinate means of the N asymmetric atoms.
            gamma_coord: [N, 1] gamma(t) of the coordinate flow.
            theta_atom_type: [N, num_atom_types] atom-type probabilities.
            mu_lattice_t: [B, 6] lattice ks means of the B crystals.
            gamma_lattice: [B, 1] gamma(t) of the lattice flow.
            num_atoms: [B] asymmetric atoms per crystal.
            theta_sym: [N * 15, 13] site-symmetry probabilities.
            spacegroup: [B] space-group numbers.
            segment_ids: [N] crystal index of each atom.
            prop: [B] conditioning property, or None.
            inference: Unused.
            guidance_weight: Guidance weight w; 0 ignores the property, 1 is plain
                conditioning, larger values follow the property more strongly.

        Returns:
            coord_pred: [N, 3] predicted fractional coordinates in [0, 1).
            k_hat: [N, num_atom_types] predicted atom-type probabilities.
            lattice_pred: [B, 6] predicted ks, masked by the space group.
            sym_out: [N * 15, 13] predicted site-symmetry probabilities.
        """

        network_inputs = (
            time,
            theta_atom_type,
            mu_pos_t,
            mu_lattice_t,
            num_atoms,
            segment_ids,
            theta_sym,
            spacegroup,
        )
        lattice_final, coord_final, k_hat, sym_out = self.cspnet(
            *network_inputs, prop=prop
        )
        if guidance_weight != 1.0:
            lattice_uncond, coord_uncond, k_hat_uncond, sym_uncond = self.cspnet(
                *network_inputs, prop=None
            )
            lattice_final = torch.lerp(lattice_uncond, lattice_final, guidance_weight)
            coord_final = torch.lerp(coord_uncond, coord_final, guidance_weight)
            k_hat = self.guide_probabilities(k_hat, k_hat_uncond, guidance_weight)
            sym_out = self.guide_probabilities(sym_out, sym_uncond, guidance_weight)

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
        sym_out = sym_out.view((-1, NUM_AXIS_SYMMETRIES))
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
        segment_ids: torch.Tensor,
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
            site_syms: One-hot site symmetries, 15 axes of 13 classes per atom.
            segment_ids: [N] crystal index of each atom.
            prop: [B] conditioning property, or None.

        Returns:
            posloss: [N] coordinate loss per atom.
            atom_type_loss: [N] atom-type loss per atom.
            latticeloss: [B] lattice loss per crystal.
            sym_loss: [N * 15] site-symmetry loss per axis.
            assets: (mu_coord, k_hat, coord_pred, gamma_coord) for inspection.
        """
        ks = ks.view(-1, 6)
        atom_types = F.one_hot(x, num_classes=self.num_atom_types)
        site_syms = site_syms.view((-1, site_syms.size()[-1]))
        # atom_type = torch.unsqueeze(x, dim=-1)
        mask = t > self.t_min
        # bayesian update
        atom_time = t.index_select(0, segment_ids)
        atom_mask = atom_time > self.t_min
        t = torch.clamp(t, min=self.t_min)
        atom_time = torch.clamp(atom_time, min=self.t_min)

        theta_atom_type = self.discrete_bayesian_flow(
            x=atom_types, t=atom_time, beta1=self.beta1
        )
        theta_sym = self.discrete_bayesian_flow(
            x=site_syms,
            t=atom_time.repeat_interleave(NUM_SYMMETRY_AXES).unsqueeze(-1),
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
            theta_atom_type=theta_atom_type,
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
        atom_type_loss = self.continuous_time_loss_for_discrete_data(
            x=atom_types, x_pred=k_hat, t=atom_time, beta1=self.beta1
        )

        sym_loss = self.continuous_time_loss_for_discrete_data(
            x=site_syms,
            x_pred=sym_out,
            t=atom_time.repeat_interleave(NUM_SYMMETRY_AXES),
            beta1=self.beta1_sym,
        )

        return (
            posloss,
            atom_type_loss,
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
        segment_ids: torch.Tensor,
        sample_steps: int | None = None,
        guidance_weight: float = 1.0,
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
            segment_ids: [N] crystal index of each atom.
            sample_steps: Number of steps n, or None for self.sample_steps.
            guidance_weight: Classifier-free guidance weight w; 1 is plain
                conditioning.

        Returns:
            A one-element list with the tuple (coords [N, 3], atom types one-hot
            [N, num_atom_types], ks [B, 6], site symmetries one-hot [N, 15, 13]).
        """
        mu_pos_t = torch.zeros((n_nodes, 3)).to(self.device)  # [N, 3] coordinates prior
        mu_lattice_t = torch.zeros((num_crystals, 6)).to(self.device)

        ro_coord = torch.tensor(1, dtype=torch.float32).to(self.device)
        ro_lattice = torch.tensor(1, dtype=torch.float32).to(self.device)

        theta_atom_type = torch.ones((n_nodes, self.num_atom_types)).to(self.device) * (
            1 / self.num_atom_types
        )
        theta_sym = torch.ones((n_nodes * NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)).to(
            self.device
        ) * (1 / NUM_AXIS_SYMMETRIES)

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
                theta_atom_type=theta_atom_type,
                mu_lattice_t=mu_lattice_t,
                gamma_lattice=gamma_lattice,
                num_atoms=num_atoms,
                theta_sym=theta_sym,
                spacegroup=spacegroup,
                segment_ids=segment_ids,
                prop=prop,
                inference=True,
                guidance_weight=guidance_weight,
            )
            # -------coords
            mu_pos_t, ro_coord = self.bayesian_update_continuous_var(
                mu_pos_t, ro_coord, coord_pred, self.sigma1_coord, i, sample_steps
            )
            mu_pos_t = mu_pos_t % 1.0
            # ----------------lattice
            mu_lattice_t, ro_lattice = self.bayesian_update_continuous_var(
                mu_lattice_t,
                ro_lattice,
                lattice_pred,
                self.sigma1_lattice,
                i,
                sample_steps,
            )

            ks_mask, ks_add = sg_to_ks_mask(spacegroup)
            mu_lattice_t = mask_ks(mu_lattice_t, ks_mask, ks_add)

            # ------------atom types
            theta_atom_type = self.bayesian_update_discrete_var(
                theta_atom_type, k_hat, self.beta1, i, sample_steps
            )

            # ----------syms
            theta_sym = self.bayesian_update_discrete_var(
                theta_sym, sym_out, self.beta1_sym, i, sample_steps
            )

        mu_pos_final, k_hat_final, mu_lattice_final, sym_final_out = (
            self.interdependency_modeling(
                time=torch.ones((num_crystals, 1)).to(self.device),
                mu_pos_t=mu_pos_t,
                gamma_coord=1 - self.sigma1_coord**2,
                theta_atom_type=theta_atom_type,
                mu_lattice_t=mu_lattice_t,
                gamma_lattice=1 - self.sigma1_lattice**2,
                num_atoms=num_atoms,
                theta_sym=theta_sym,
                spacegroup=spacegroup,
                segment_ids=segment_ids,
                prop=prop,
                inference=True,
                guidance_weight=guidance_weight,
            )
        )

        atom_type_final = F.one_hot(
            torch.multinomial(k_hat_final, num_samples=1), self.num_atom_types
        ).squeeze()
        sym_final = F.one_hot(
            torch.multinomial(sym_final_out, num_samples=1), NUM_AXIS_SYMMETRIES
        ).squeeze()
        sym_final = sym_final.view(-1, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
        theta_traj.append((mu_pos_final, atom_type_final, mu_lattice_final, sym_final))
        return theta_traj
