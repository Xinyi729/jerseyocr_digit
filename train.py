# train.py
import os
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.sjn_dataset import SJNDataset
from jersey_nets import JerseyNetMobileNet
from eval_epoch import eval_epoch

from digit_ocr_losses import JerseyMultiHeadLoss

import psutil

def print_memory_usage(batch_num=None):
    mem = psutil.virtual_memory()
    used_gb = (mem.total - mem.available) / (1024**3)
    total_gb = mem.total / (1024**3)
    prefix = f"[Batch {batch_num}] " if batch_num is not None else ""
    print(f"{prefix}System RAM used: {used_gb:.2f}/{total_gb:.2f} GB")






## delete length
def train(
        train_pos_img_dir, train_neg_img_dir, train_pos_label_txt,
        valid_pos_img_dir, valid_neg_img_dir, valid_pos_label_txt,
        out_dir="runs/jersey_mbv3",
        epochs=40, batch_size=128, workers=6,
        lr=1e-3, weight_decay=1e-4, dropout=0.1,
        class_balance=False, use_small=True,
        pretrained=None, pretrained_path=None,
        no_amp=False, eval_every=1,
        w_d1=1.0, w_d2=1.0,
        grad_clip=5.0,
        # New loss options:
        label_smoothing=0.0,
        normalize_active=True
):
    """
    Full training loop using JerseyMultiHeadLoss.

    Notes:
      - If class_balance=True, uses WeightedRandomSampler based on length distribution.
      - If len_head_class_weights=True, also applies inverse-frequency class weights on length head loss.
        (You can enable either or both, but using both may over-correct on very imbalanced data.)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # --- Datasets ---
    ds_train = SJNDataset(
        pos_img_dir=train_pos_img_dir,
        neg_img_dir=train_neg_img_dir,
        pos_label_txt=train_pos_label_txt,
        target_size=(256, 192),
        return_meta=False
    )
    ds_valid = SJNDataset(
        pos_img_dir=valid_pos_img_dir,
        neg_img_dir=valid_neg_img_dir,
        pos_label_txt=valid_pos_label_txt,
        target_size=(256, 192),
        return_meta=False
    )


    train_loader = DataLoader(
            ds_train, batch_size=batch_size, shuffle=True,
            num_workers=workers, pin_memory=True
        )

    valid_loader = DataLoader(ds_valid, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=True)

    # --- Model ---
    model = JerseyNetMobileNet(
        pretrained=pretrained, dropout=dropout, use_small=use_small).to(device)

    # --- Load checkpoint (optional) ---
    if pretrained_path is not None:
        print(f"[loading pretrained weights from {pretrained_path}]")
        ckpt = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)

   

    loss_fn = JerseyMultiHeadLoss(
        w_d1=w_d1, w_d2=w_d2,
        label_smoothing=label_smoothing,
    ).to(device)

    # --- Optim & sched ---
    optim = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    # Per-epoch cosine (kept identical to your original logic)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and not no_amp))

    # --- Train ---
    best_acc = 0.0
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = {"loss": 0.0,"d1": 0.0, "d2": 0.0}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for imgs, d1, d2, _ in pbar:
            imgs = imgs.to(device, non_blocking=True)
            d1 = d1.to(device, non_blocking=True)
            d2 = d2.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and not no_amp)):
                d1_logits, d2_logits  = model(imgs)
                loss, comps = loss_fn(
                    d1_logits, d2_logits, d1, d2)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optim)
            scaler.update()

            running["loss"] += float(loss.detach())
            running["d1"] += float(comps["d1"])
            running["d2"] += float(comps["d2"])

            pbar.set_postfix({
                "loss": f"{running['loss'] / (pbar.n or 1):.4f}",
                "d1":   f"{running['d1'] / (pbar.n or 1):.4f}",
                "d2":   f"{running['d2'] / (pbar.n or 1):.4f}",
            })

            print_memory_usage(batch_num=pbar.n)
            print(
                f"  GPU memory allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

        sched.step()

        print(
            f"[epoch {epoch}/{epochs}] "
            # f"train_loss={running['loss']/len(train_loader):.4f} "
            # # f"len={running['len']/len(train_loader):.4f} "
            # f"d1={running['d1']/len(train_loader):.4f} "
            # f"d2={running['d2']/len(train_loader):.4f}"
        )

        # --- Eval ---
        if (epoch % eval_every == 0) or (epoch == epochs):
            model.eval()
            metrics = eval_epoch(model, valid_loader, device)
            print(
                f"  val_acc_exact={metrics['acc_exact']:.4f}")

            if metrics["acc_exact"] > best_acc:
                best_acc = metrics["acc_exact"]
                ckpt_path = os.path.join(out_dir, "best.pth")
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics
                }, ckpt_path)
                print(f"  saved best to {ckpt_path}")

    # --- Final save ---
    final_path = os.path.join(out_dir, "last.pth")
    torch.save({"model": model.state_dict(), "epoch": epochs}, final_path)
    print(f"[done] saved final to {final_path}")


if __name__ == "__main__":
    
    torch.cuda.empty_cache()
    print(torch.cuda.memory_summary(device=None, abbreviated=False))
    print("Using device:", device)
    print("Allocated GPU memory:", torch.cuda.memory_allocated() / 1024**2, "MiB")

    # Example CLI-style call; replace with your paths/args or wrap with argparse.
    train(
        train_pos_img_dir="data/train/pos/images",
        train_neg_img_dir="data/train/neg/images",
        train_pos_label_txt="data/train/pos/labels.txt",
        valid_pos_img_dir="data/val/pos/images",
        valid_neg_img_dir="data/val/neg/images",
        valid_pos_label_txt="data/val/pos/labels.txt",
        out_dir="runs/jersey_train",
        epochs=40,
        batch_size=128,
        workers=6,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.1,
        class_balance=False,
        pretrained_backbone=None,
        pretrained_path=None,
        no_amp=False,
        eval_every=1,
        w_d1=1.0, w_d2=1.0,
        grad_clip=5.0,
        label_smoothing=0.0,
        normalize_active=True,
        len_head_class_weights=False,
    )

