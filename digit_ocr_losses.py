# jersey_loss.py
import torch
import torch.nn as nn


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
    """

    # def __init__(
    #     self,
    #     w_len: float = 1.0,
    #     w_d1: float = 1.0,
    #     w_d2: float = 1.0,
    #     label_smoothing: float = 0.0,
    #     len_class_weights: torch.Tensor | None = None,
    #     d_class_weights: torch.Tensor | None = None,
    #     reduction: str = "mean",
    # ):
    #     super().__init__()
    #     self.w_len = w_len
    #     self.w_d1 = w_d1
    #     self.w_d2 = w_d2
    #     self.label_smoothing = label_smoothing

    #     if reduction not in ("mean", "sum"):
    #         raise ValueError("reduction must be 'mean' or 'sum'")
    #     self.reduction = reduction

    #     # Store optional class weights as buffers so they move with .to(device)
    #     self.register_buffer("len_class_weights", None, persistent=False)
    #     self.register_buffer("d_class_weights", None, persistent=False)
    #     if len_class_weights is not None:
    #         self.register_buffer("len_class_weights",
    #                              len_class_weights.float(), persistent=False)
    #     if d_class_weights is not None:
    #         self.register_buffer(
    #             "d_class_weights", d_class_weights.float(), persistent=False)

    # def forward(
    #     self,
    #     len_logits: torch.Tensor,
    #     d1_logits: torch.Tensor,
    #     d2_logits: torch.Tensor,
    #     len_targets: torch.Tensor,
    #     d1_targets: torch.Tensor,
    #     d2_targets: torch.Tensor,
    # ):
    #     """
    #     Returns:
    #         total_loss: scalar tensor
    #         components: dict of per-head losses {'len', 'd1', 'd2'}
    #     """
    #     device = len_logits.device

    #     # Build CEs on the right device
    #     len_ce = nn.CrossEntropyLoss(
    #         weight=self.len_class_weights.to(
    #             device) if self.len_class_weights is not None else None,
    #         label_smoothing=self.label_smoothing,
    #         reduction="mean",
    #     )
    #     d_ce = nn.CrossEntropyLoss(
    #         weight=self.d_class_weights.to(
    #             device) if self.d_class_weights is not None else None,
    #         label_smoothing=self.label_smoothing,
    #         reduction="mean",
    #     )

    #     len_loss = len_ce(len_logits, len_targets)
    #     d1_loss = d_ce(d1_logits, d1_targets)
    #     d2_loss = d_ce(d2_logits, d2_targets)

    #     total = self.w_len * len_loss + self.w_d1 * d1_loss + self.w_d2 * d2_loss

    #     # # --- Consistency penalty ---
    #     # len_pred = len_logits.argmax(1)
    #     # d1_pred = d1_logits.argmax(1)
    #     # d2_pred = d2_logits.argmax(1)

    #     # penalty = torch.zeros(len_pred.size(0), device=device)

    #     # # len=0 → d1/d2 must be -1 (ignored)
    #     # mask0 = len_pred == 0
    #     # penalty[mask0] += ((d1_pred[mask0] != -1) |
    #     #                    (d2_pred[mask0] != -1)).float()

    #     # # len=1 → only one digit present
    #     # mask1 = len_pred == 1
    #     # both_present = (d1_pred[mask1] != -1) & (d2_pred[mask1] != -1)
    #     # both_missing = (d1_pred[mask1] == -1) & (d2_pred[mask1] == -1)
    #     # penalty[mask1] += (both_present | both_missing).float()

    #     # # len=2 → both digits must be present
    #     # mask2 = len_pred == 2
    #     # penalty[mask2] += ((d1_pred[mask2] == -1) |
    #     #                    (d2_pred[mask2] == -1)).float()

    #     # total += self.lambda_consistency * penalty.mean()

    #     if self.reduction == "sum":
    #         batch = len_targets.shape[0]
    #         total = total * batch  # convert means back to sums over the batch

    #     components = {
    #         "len": len_loss.detach(),
    #         "d1": d1_loss.detach(),
    #         "d2": d2_loss.detach(),
    #     }
    #     return total, components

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

        # --- Consistency penalty ---
        len_pred = len_logits.argmax(1)
        d1_pred = d1_logits.argmax(1)
        d2_pred = d2_logits.argmax(1)

        penalty = torch.zeros(len_pred.size(0), device=device)

        # len=0 → d1/d2 must be -1 (ignored)
        mask0 = len_pred == 0
        penalty[mask0] += ((d1_pred[mask0] != -1) |
                           (d2_pred[mask0] != -1)).float()

        # len=1 → only one digit present
        mask1 = len_pred == 1
        both_present = (d1_pred[mask1] != -1) & (d2_pred[mask1] != -1)
        both_missing = (d1_pred[mask1] == -1) & (d2_pred[mask1] == -1)
        penalty[mask1] += (both_present | both_missing).float()

        # len=2 → both digits must be present
        mask2 = len_pred == 2
        penalty[mask2] += ((d1_pred[mask2] == -1) |
                           (d2_pred[mask2] == -1)).float()

        total += self.lambda_consistency * penalty.mean()

        if self.reduction == "sum":
            batch_size = d1_targets.shape[0]
            total = total * batch_size

        components = {
            "d1": d1_loss.detach(),
            "d2": d2_loss.detach(),
        }
        return total, components
