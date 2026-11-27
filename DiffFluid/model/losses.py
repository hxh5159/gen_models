import torch
import torch.nn.functional as F


def noise_loss(noise_pred, noise, l2_weight=1.0, l1_weight=0.5):
    """Multi-loss strategy (paper Section 3.3, Table 6): MSE + L1 on noise."""
    mse = F.mse_loss(noise_pred, noise)
    l1 = F.l1_loss(noise_pred, noise)
    return l2_weight * mse + l1_weight * l1, mse, l1
