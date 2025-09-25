# jersey_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class JerseyMultiHeadLoss(nn.Module):
    """
    Simple length + digits loss:
      - length head: CE over {0,1,2}
      - d1 head: CE over digit classes
      - d2 head: CE over digit classes
    No masking, no blank penalties, no consistency between heads.

    Args:
        w_len, w_d1, w_d2: scalar weights for each head's loss.
        label_smoothing: passed to CE for all heads.
        len_class_weights: Optional 1D tensor of shape [3] for length head class weighting.
        d_class_weights: Optional 1D tensor for both digit heads (shared).
        reduction: 'mean' or 'sum' over the *combined* loss.
#     """

# delete length
    def __init__(
        self,
        w_d1: float = 1.0,
        w_d2: float = 1.0,
        label_smoothing: float = 0.0,
        d_class_weights: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.w_d1 = w_d1
        self.w_d2 = w_d2
        self.label_smoothing = label_smoothing

        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.reduction = reduction

        # Store optional class weights as buffers so they move with .to(device)
        self.register_buffer("d_class_weights", None, persistent=False)
        if d_class_weights is not None:
            self.register_buffer(
                "d_class_weights", d_class_weights.float(), persistent=False)

    def forward(
        self,
        d1_logits: torch.Tensor,
        d2_logits: torch.Tensor,
        d1_targets: torch.Tensor,
        d2_targets: torch.Tensor,
    ):
        """
        Returns:
            total_loss: scalar tensor
            components: dict of per-head losses {'d1', 'd2'}
        """
        device = d1_logits.device

        # Build CE on the right device
        d_ce = nn.CrossEntropyLoss(
            weight=self.d_class_weights.to(
                device) if self.d_class_weights is not None else None,
            label_smoothing=self.label_smoothing,
            reduction="mean",
        )

        d1_loss = d_ce(d1_logits, d1_targets)
        d2_loss = d_ce(d2_logits, d2_targets)

        total = self.w_d1 * d1_loss + self.w_d2 * d2_loss


        if self.reduction == "sum":
            batch_size = d1_targets.shape[0]
            total = total * batch_size

        components = {
            "d1": d1_loss.detach(),
            "d2": d2_loss.detach(),
        }
        return total, components
