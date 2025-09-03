# jersey_loss.py
import torch
import torch.nn as nn

class JerseyMultiHeadLoss(nn.Module):
    """
    Loss for (len, d1, d2) heads with masking + blank penalties:
      Active heads:
        - d1 active when len in {1,2}
        - d2 active when len == 2
      Inactive penalties (push to blank_index):
        - if len == 1: penalize d2 != blank_index
        - if len == 0: penalize d1 != blank_index and d2 != blank_index

    Args:
        w_len, w_d1, w_d2: scalar weights for each head's active loss.
        w_d1_inactive, w_d2_inactive: weights for the inactive "blank" penalties.
        blank_index: class index representing "blank" (e.g., 10).
        label_smoothing: passed to CE.
        len_class_weights: Optional 1D tensor of shape [3] for length head class weighting.
        normalize_active: if True, divides d1/d2 (active & inactive) sums by #selected samples.
        reduction: 'mean' or 'sum' (applies to the *combined* loss after per-head reductions).
    """
    def __init__(self, 
                 w_len: float = 1.0,
                 w_d1: float = 1.0,
                 w_d2: float = 1.0,
                 w_d1_inactive: float = 1.0,
                 w_d2_inactive: float = 1.0,
                 blank_index: int = 10,
                 label_smoothing: float = 0.0,
                 len_class_weights: torch.Tensor | None = None,
                 normalize_active: bool = True,
                 reduction: str = "mean",
    ):
        super().__init__()
        self.w_len = w_len
        self.w_d1 = w_d1
        self.w_d2 = w_d2
        self.w_d1_inactive = w_d1_inactive
        self.w_d2_inactive = w_d2_inactive
        self.blank_index = int(blank_index)

        self.label_smoothing = label_smoothing
        self.normalize_active = normalize_active
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.reduction = reduction

        # We'll build loss functions in forward to place them on the right device,
        # but store class weights (if any) for the length head here.
        self.register_buffer("len_class_weights", None, persistent=False)
        if len_class_weights is not None:
            # store as buffer so it moves with .to(device)
            self.register_buffer("len_class_weights", len_class_weights.float(), persistent=False)

    def forward(self, len_logits, d1_logits,
                d2_logits, len_targets,
                d1_targets, d2_targets,
    ):
        """
        Returns:
            total_loss: scalar tensor
            components: dict with floats for logging: {'len', 'd1', 'd2', 'd1_blank', 'd2_blank'}
        """
        device = len_logits.device

        # Sanity checks for blank_index
        num_d1_classes = d1_logits.shape[-1]
        num_d2_classes = d2_logits.shape[-1]
        if not (0 <= self.blank_index < num_d1_classes and 0 <= self.blank_index < num_d2_classes):
            raise ValueError(
                f"blank_index={self.blank_index} must be within [0, {num_d1_classes-1}] for d1 "
                f"and [0, {num_d2_classes-1}] for d2."
            )

        # CrossEntropy
        len_ce = nn.CrossEntropyLoss(
            weight=self.len_class_weights.to(device) if self.len_class_weights is not None else None,
            label_smoothing=self.label_smoothing,
            reduction="mean",  # length head is always active; do standard mean
        )
        per_sample_ce = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

        # Length loss (always active)
        len_loss = len_ce(len_logits, len_targets)

        # Active masks
        m1_active = (len_targets >= 1)   # d1 active when len in {1,2}
        m2_active = (len_targets == 2)   # d2 active when len == 2

        # Inactive masks for blank penalties
        m1_inactive = (len_targets == 0)     # when len==0, d1 should be blank
        m2_inactive = (len_targets <= 1)     # when len in {0,1}, d2 should be blank

        # d1 active loss
        if m1_active.any():
            d1_loss_vec = per_sample_ce(d1_logits[m1_active], d1_targets[m1_active])
            if self.normalize_active:
                d1_loss = d1_loss_vec.mean()
            else:
                d1_loss = d1_loss_vec.sum() / d1_logits.shape[0]
        else:
            d1_loss = torch.zeros((), device=device)

        # d2 active loss
        if m2_active.any():
            d2_loss_vec = per_sample_ce(d2_logits[m2_active], d2_targets[m2_active])
            if self.normalize_active:
                d2_loss = d2_loss_vec.mean()
            else:
                d2_loss = d2_loss_vec.sum() / d2_logits.shape[0]
        else:
            d2_loss = torch.zeros((), device=device)

        # d1 inactive -> push to blank_index when len == 0
        if m1_inactive.any():
            d1_blank_targets = torch.full(
                (int(m1_inactive.sum().item()),), self.blank_index, device=device, dtype=torch.long
            )
            d1_blank_vec = per_sample_ce(d1_logits[m1_inactive], d1_blank_targets)
            if self.normalize_active:
                d1_blank = d1_blank_vec.mean()
            else:
                d1_blank = d1_blank_vec.sum() / d1_logits.shape[0]
        else:
            d1_blank = torch.zeros((), device=device)

        # d2 inactive -> push to blank_index when len in {0,1}
        if m2_inactive.any():
            d2_blank_targets = torch.full(
                (int(m2_inactive.sum().item()),), self.blank_index, device=device, dtype=torch.long
            )
            d2_blank_vec = per_sample_ce(d2_logits[m2_inactive], d2_blank_targets)
            if self.normalize_active:
                d2_blank = d2_blank_vec.mean()
            else:
                d2_blank = d2_blank_vec.sum() / d2_logits.shape[0]
        else:
            d2_blank = torch.zeros((), device=device)

        # Weighted sum
        total = (
            self.w_len * len_loss
            + self.w_d1 * d1_loss
            + self.w_d2 * d2_loss
            + self.w_d1_inactive * d1_blank
            + self.w_d2_inactive * d2_blank
        )

        if self.reduction == "sum":
            # convert means back to sums over the batch if desired
            batch = len_targets.shape[0]
            total = total * batch

        components = {
            "len": len_loss.detach(),
            "d1": d1_loss.detach(),
            "d2": d2_loss.detach(),
            "d1_blank": d1_blank.detach(),
            "d2_blank": d2_blank.detach(),
        }
        return total, components
