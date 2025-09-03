import torch

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    n, correct_exact, correct_len = 0, 0, 0
    for imgs, len_id, d1, d2 in loader:
        imgs = imgs.to(device, non_blocking=True)
        len_id = len_id.to(device, non_blocking=True)
        d1 = d1.to(device, non_blocking=True)
        d2 = d2.to(device, non_blocking=True)
        len_logits, d1_logits, d2_logits = model(imgs)
        len_pred = len_logits.argmax(1)
        # Reconstruct final prediction
        d1_pred = d1_logits.argmax(1)
        d2_pred = d2_logits.argmax(1)
        pred_label = torch.where(
            len_pred==0, torch.full_like(d1_pred, -1),
            torch.where(len_pred==1, d1_pred, d1_pred*10 + d2_pred)
        )
        # True labels
        true_label = torch.where(
            len_id==0, torch.full_like(d1, -1),
            torch.where(len_id==1, d1, d1*0 + (d1*10 + d2))
        )
        correct_exact += (pred_label == true_label).sum().item()
        correct_len += (len_pred == len_id).sum().item()
        n += len_id.numel()
    return {
        "acc_exact": correct_exact / n,
        "acc_len": correct_len / n,
    }

