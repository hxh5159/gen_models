import torch


def relative_l2(pred, target):
    """Relative L2 error: ||pred - target||_2 / ||target||_2

    Args:
        pred: (B, ...) predicted field
        target: (B, ...) ground truth field
    Returns:
        scalar float (mean over batch)
    """
    pred = pred.double()
    target = target.double()
    num = torch.norm((pred - target).reshape(pred.shape[0], -1), dim=1)
    den = torch.norm(target.reshape(target.shape[0], -1), dim=1)
    den = torch.clamp(den, min=1e-12)
    return (num / den).mean().item()
