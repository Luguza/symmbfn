from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class bfnBase(nn.Module):
    # this is a general method which could be used for implement vector field in CNF or
    def __init__(self, *args: object, **kwargs: object):
        super().__init__(*args, **kwargs)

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

    def interdependency_modeling(self):
        raise NotImplementedError

    def forward(self):
        raise NotImplementedError

    def continuous_time_losses(self):
        raise NotImplementedError

    def sample(self):
        raise NotImplementedError
