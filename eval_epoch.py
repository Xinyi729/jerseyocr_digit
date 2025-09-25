import torch




# delete length
@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    n, correct_exact = 0, 0
    for imgs, d1, d2, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        d1 = d1.to(device, non_blocking=True)
        d2 = d2.to(device, non_blocking=True)
        d1_logits, d2_logits = model(imgs)
        # Reconstruct final prediction
        d1_pred = d1_logits.argmax(1)
        d2_pred = d2_logits.argmax(1)
        both_blank = (d1_pred == 10) & (d2_pred == 10)
        one_blank = (d1_pred == 10) ^ (d2_pred == 10)
        take_other = torch.where(d1_pred == 10, d2_pred, d1_pred)
        pred_label = torch.where(
           both_blank, torch.full_like(d1_pred, -1),
           torch.where(one_blank, take_other, d1_pred*10 + d2_pred)
)
        # True labels
        both_blank = (d1 == 10) & (d2 == 10)
        one_blank = (d1 == 10) ^ (d2 == 10)
        take_other = torch.where(d1 == 10, d2, d1)
        true_label = torch.where(
            both_blank, torch.full_like(d1, -1),
            torch.where(one_blank, take_other, d1*10 + d2)
        )
        correct_exact += (pred_label == true_label).sum().item()
        n += d1.numel()
        return {"acc_exact": correct_exact / n}


