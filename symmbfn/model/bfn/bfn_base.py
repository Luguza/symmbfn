from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class bfnBase(nn.Module):
    # this is a general method which could be used for implement vector field in CNF or
    def __init__(self, *args: object, **kwargs: object):
        super().__init__(*args, **kwargs)

    def continuous_var_bayesian_update(
        self, t: torch.Tensor, sigma1: torch.Tensor, x: torch.Tensor
    ):
        """
        x: [N, D]
        """
        """
        TODO: rename this function to bayesian flow
        """
        gamma = 1 - torch.pow(sigma1, 2 * t)  # [B]
        mu = gamma * x + torch.randn_like(x) * torch.sqrt(gamma * (1 - gamma))
        return mu, gamma

    def continuous_cyclic_var_bayesian_update(
        self, t: torch.Tensor, sigma1: torch.Tensor, x: torch.Tensor
    ):
        """
        x: [N, D]
        """
        """
        TODO: rename this function to bayesian flow
        """
        gamma = 1 - torch.pow(sigma1, 2 * t)  # [B]
        mu = gamma * x + ((torch.randn_like(x) * torch.sqrt(gamma * (1 - gamma))) % 1.0)
        # mu = mu % 1.0
        return mu, gamma

    def discrete_var_bayesian_update(
        self, t: torch.Tensor, beta1: torch.Tensor, x: torch.Tensor, K: int
    ):
        """
        x: [N, K]
        """
        beta = beta1 * (t**2)  # (B,)
        one_hot_x = x  # (N, K)
        mean = beta * (K * one_hot_x - 1)
        std = (beta * K).sqrt()
        eps = torch.randn_like(mean)
        y = mean + std * eps
        theta = F.softmax(y, dim=-1)
        return theta

    def continuous_time_loss_for_continuous_data(
        self,
        t: torch.Tensor,
        sigma1: torch.Tensor,
        x_pred: torch.Tensor,
        x: torch.Tensor,
    ):
        loss = (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)
        return (
            -torch.log(sigma1).view(-1)
            * loss.view(-1)
            * torch.pow(sigma1, -2 * t).view(-1)
        )

    def continuous_time_cyclic_loss_for_continuous_data(
        self,
        t: torch.Tensor,
        sigma1: torch.Tensor,
        x_pred: torch.Tensor,
        x: torch.Tensor,
    ):
        fst_diff = (x_pred - x) % 1.0
        alt_diff = (x - x_pred) % 1.0
        diff = torch.where(fst_diff < alt_diff, fst_diff, alt_diff)
        loss = diff.view(x.shape[0], -1).abs().pow(2).sum(dim=1)
        return (
            -torch.log(sigma1).view(-1)
            * loss.view(-1)
            * torch.pow(sigma1, -2 * t).view(-1)
        )

    def discrete_time_loss_for_continuous_data(
        self,
        i: int,
        N: int,
        sigma1: torch.Tensor,
        x_pred: torch.Tensor,
        x: torch.Tensor,
    ):
        # TODO not debuged yet
        weight = N * (1 - torch.pow(sigma1, 2 / N)) / (2 * torch.pow(sigma1, 2 * i / N))
        return weight * (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)

    def continuous_time_loss_for_discrete_data(
        self,
        t: torch.Tensor,
        beta1: torch.Tensor,
        one_hot_x: torch.Tensor,
        p_0: torch.Tensor,
        K: int,
    ):
        e_x = one_hot_x  # [N, K]
        e_hat = p_0  # (N, K)
        L_infinity = K * beta1 * t.view(-1) * ((e_x - e_hat) ** 2).sum(dim=-1)
        return L_infinity

    def continuous_time_loss_for_discretised_data(
        self,
        t: torch.Tensor,
        sigma1: torch.Tensor,
        x_pred: torch.Tensor,
        x: torch.Tensor,
    ):
        loss = (x_pred - x).view(x.shape[0], -1).abs().pow(2).sum(dim=1)
        return -torch.log(sigma1) * loss * torch.pow(sigma1, -2 * t.view(-1))

    def discrete_time_loss_for_discrete_data(self):
        pass

    def interdependency_modeling(self):
        raise NotImplementedError

    def forward(self):
        raise NotImplementedError

    def loss_one_step(self):
        raise NotImplementedError

    def sample(self):
        raise NotImplementedError
