from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from symmbfn.model.cspnet.cspnet import CSPNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class bfnBase(nn.Module):
    """Bayesian flow network for symmetric crystals.

    Holds the schedules and the BFN operations of Graves et al.: the Bayesian flow
    distributions, the continuous-time losses and the Bayesian updates.

    Args:
        cspnet: Network that predicts all variables from the current inputs.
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
        cspnet: CSPNet,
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
        self.cspnet = cspnet
        self.max_atoms = max_atoms
        self.max_axes = max_axes
        self.max_syms = max_syms
        self.device = device
        self.sigma1_coord = torch.tensor(
            sigma1_coord, dtype=torch.float32, device=self.device
        )
        self.sigma1_lattice = torch.tensor(
            sigma1_lattice, dtype=torch.float32, device=self.device
        )
        self.beta1_sym = torch.tensor(
            beta1_sym, dtype=torch.float32, device=self.device
        )
        self.sample_steps = sample_steps
        self.t_min = t_min

    def continuous_bayesian_flow(
        self, x: torch.Tensor, t: torch.Tensor, sigma1: torch.Tensor
    ):
        """Sample the Bayesian flow distribution for continuous data.

        Draws the input-distribution mean at time t directly, without stepping through
        the Bayesian updates from the prior N(0, I):

            mu ~ N(gamma * x, gamma * (1 - gamma) * I),  gamma = 1 - sigma1^(2t)

        Args:
            x: [N, D] data. For fractional coordinates, N is the number of
                asymmetric atoms in the batch and D = 3. For the lattice, N is the
                number of crystals in the batch and D = 6 (the ks).
            t: [N, 1] time in [0, 1] per row.
            sigma1: Scalar, the noise standard deviation reached at t = 1.

        Returns:
            mu: [N, D] sampled mean.
            gamma: [N, 1] weight of the data in the mean, gamma(t).
        """
        gamma = 1 - torch.pow(sigma1, 2 * t)  # [N, 1]
        mu = gamma * x + torch.randn_like(x) * torch.sqrt(gamma * (1 - gamma))
        return mu, gamma

    # Unused, kept for reference.
    # def continuous_cyclic_var_bayesian_update(
    #     self, t: torch.Tensor, sigma1: torch.Tensor, x: torch.Tensor
    # ):
    #     """
    #     x: [N, D]
    #     """
    #     """
    #     TODO: rename this function to bayesian flow
    #     """
    #     gamma = 1 - torch.pow(sigma1, 2 * t)  # [B]
    #     noise = torch.randn_like(x) * torch.sqrt(gamma * (1 - gamma))
    #     mu = gamma * x + (noise % 1.0)
    #     # mu = mu % 1.0
    #     return mu, gamma

    def discrete_bayesian_flow(
        self, x: torch.Tensor, t: torch.Tensor, beta1: torch.Tensor
    ):
        """Sample the Bayesian flow distribution for discrete data.

        Draws the class probabilities at time t directly:

            y ~ N(beta * (K * x - 1), beta * K * I),  beta = beta1 * t^2
            theta = softmax(y)

        Args:
            x: [N, K] one-hot data over K classes. For atom types, N is the number
                of asymmetric atoms and K = 100 elements. For site symmetry, N is
                atoms x 15 axes and K = 13 symmetry classes per axis.
            t: [N, 1] time in [0, 1] per row.
            beta1: Scalar, the accuracy reached at t = 1.

        Returns:
            theta: [N, K] class probabilities per row.
        """
        K = x.shape[-1]
        beta = beta1 * (t**2)  # [N, 1]
        mean = beta * (K * x - 1)
        std = (beta * K).sqrt()
        eps = torch.randn_like(mean)
        y = mean + std * eps
        theta = F.softmax(y, dim=-1)
        return theta

    def continuous_time_loss_for_continuous_data(
        self,
        x: torch.Tensor,
        x_pred: torch.Tensor,
        t: torch.Tensor,
        sigma1: torch.Tensor,
    ):
        """Continuous-time BFN loss for continuous data, per row.

            L_inf = -ln(sigma1) * sigma1^(-2t) * ||x - x_pred||^2

        Args:
            x: [N, D] true data.
            x_pred: [N, D] predicted data.
            t: [N, 1] time per row.
            sigma1: Scalar, the noise standard deviation reached at t = 1.

        Returns:
            [N] loss per row.
        """
        loss = (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)
        return (
            -torch.log(sigma1).view(-1)
            * loss.view(-1)
            * torch.pow(sigma1, -2 * t).view(-1)
        )

    def continuous_time_loss_for_cyclic_continuous_data(
        self,
        x: torch.Tensor,
        x_pred: torch.Tensor,
        t: torch.Tensor,
        sigma1: torch.Tensor,
    ):
        """Continuous-time BFN loss for periodic data in [0, 1), per row.

            L_inf = -ln(sigma1) * sigma1^(-2t) * ||d||^2
            d_j = min(delta_j mod 1, -delta_j mod 1),  delta = x_pred - x

        d is the wrapped difference: fractional coordinates wrap around, so 0.95 and
        0.05 are 0.1 apart, not 0.9, and d_j takes the shorter way around.

        Args:
            x: [N, D] true data.
            x_pred: [N, D] predicted data.
            t: [N, 1] time per row.
            sigma1: Scalar, the noise standard deviation reached at t = 1.

        Returns:
            [N] loss per row.
        """
        fst_diff = (x_pred - x) % 1.0
        alt_diff = (x - x_pred) % 1.0
        diff = torch.where(fst_diff < alt_diff, fst_diff, alt_diff)
        loss = diff.view(x.shape[0], -1).abs().pow(2).sum(dim=1)
        return (
            -torch.log(sigma1).view(-1)
            * loss.view(-1)
            * torch.pow(sigma1, -2 * t).view(-1)
        )

    # Unused, kept for reference.
    # def discrete_time_loss_for_continuous_data(
    #     self,
    #     i: int,
    #     N: int,
    #     sigma1: torch.Tensor,
    #     x_pred: torch.Tensor,
    #     x: torch.Tensor,
    # ):
    #     # TODO not debuged yet
    #     weight = (
    #         N * (1 - torch.pow(sigma1, 2 / N)) / (2 * torch.pow(sigma1, 2 * i / N))
    #     )
    #     return weight * (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)

    def continuous_time_loss_for_discrete_data(
        self,
        x: torch.Tensor,
        x_pred: torch.Tensor,
        t: torch.Tensor,
        beta1: torch.Tensor,
    ):
        """Continuous-time BFN loss for discrete data, per row.

            L_inf = K * beta1 * t * ||x - x_pred||^2

        Args:
            x: [N, K] true classes as one-hot vectors over K classes.
            x_pred: [N, K] predicted class probabilities.
            t: [N] or [N, 1] time per row.
            beta1: Scalar, the accuracy reached at t = 1.

        Returns:
            [N] loss per row.
        """
        K = x.shape[-1]
        return K * beta1 * t.view(-1) * ((x - x_pred) ** 2).sum(dim=-1)

    # Unused, kept for reference.
    # def continuous_time_loss_for_discretised_data(
    #     self,
    #     t: torch.Tensor,
    #     sigma1: torch.Tensor,
    #     x_pred: torch.Tensor,
    #     x: torch.Tensor,
    # ):
    #     loss = (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)
    #     return -torch.log(sigma1) * loss * torch.pow(sigma1, -2 * t.view(-1))

    # Unused, kept for reference.
    # def discrete_time_loss_for_discrete_data(self):
    #     pass

    @staticmethod
    def bayesian_update_continuous_var(
        mu: torch.Tensor,
        rho: torch.Tensor,
        x_pred: torch.Tensor,
        sigma1: torch.Tensor,
        step: int,
        sample_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One Bayesian update of a continuous variable with a sender sample.

            alpha_i = sigma1^(-2i/n) * (1 - sigma1^(2/n))
            y ~ N(x_pred, 1 / alpha_i)
            mu <- (rho * mu + alpha_i * y) / (rho + alpha_i),  rho <- rho + alpha_i

        Args:
            mu: [N, D] current mean.
            rho: Scalar, current precision.
            x_pred: [N, D] predicted data.
            sigma1: Scalar, the noise standard deviation reached at t = 1.
            step: Sampling step i.
            sample_steps: Number of sampling steps n.

        Returns:
            The updated mean [N, D] and precision.
        """
        alpha = torch.pow(sigma1, -2 * step / sample_steps) * (
            1 - torch.pow(sigma1, 2 / sample_steps)
        )
        y = x_pred + torch.randn_like(x_pred) * torch.sqrt(1 / alpha)
        return (rho * mu + alpha * y) / (rho + alpha), rho + alpha

    def bayesian_update_discrete_var(
        self,
        theta: torch.Tensor,
        probs: torch.Tensor,
        beta1: torch.Tensor,
        step: int,
        sample_steps: int,
    ) -> torch.Tensor:
        """One Bayesian update of a discrete variable with a sender sample.

            alpha_i = beta1 * (2i - 1) / n^2
            e_k ~ Categorical(probs)
            y ~ N(alpha_i * (K e_k - 1), alpha_i * K * I)
            theta <- normalise(exp(y) * theta)

        Args:
            theta: [N, K] current class probabilities.
            probs: [N, K] predicted class probabilities.
            beta1: Scalar, the accuracy reached at t = 1.
            step: Sampling step i.
            sample_steps: Number of sampling steps n.

        Returns:
            [N, K] updated class probabilities.
        """
        num_classes = probs.shape[-1]
        alpha = beta1 * ((2 * step - 1) / sample_steps**2)
        e_k = F.one_hot(torch.multinomial(probs, num_samples=1), num_classes).squeeze()
        y = alpha * (num_classes * e_k - 1) + torch.randn_like(probs) * torch.sqrt(
            alpha * num_classes
        )
        theta_dash = torch.exp(y) * theta
        return theta_dash / theta_dash.sum(dim=1).unsqueeze(1)
