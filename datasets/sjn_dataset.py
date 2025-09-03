from pathlib import Path
from typing import List, Optional, Tuple, Dict

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _decode_sjn_digits(a: int, b: int) -> Tuple[Optional[int], Optional[int]]:
    """
    SJN quirk: value 10 means 'digit missing' (not zero).
    Returns (d1, d2) with None for missing positions.
    """

    return a, b, b == 10

# def _decode_sjn_digits(a: int, b: int) -> Tuple[Optional[int], Optional[int]]:
#     """
#     SJN quirk: value 10 means 'digit missing' (not zero).
#     Returns (d1, d2) with None for missing positions.
#     """
#     da = None if a == 10 else a
#     db = None if b == 10 else b
#     return da, db

def _parse_sjn_line(line: str):
    """
    <name> <d1> <d2> [x1 y1 x2 y2 x3 y3 x4 y4]   (the quad is optional)
    Coordinates (if present) are normalized [0,1].
    """
    parts = line.strip().split()
    if len(parts) < 3:
        return None
    name, d1s, d2s = parts[0], parts[1], parts[2]
    try:
        d1, d2 = int(d1s), int(d2s)
    except ValueError:
        return None
    quad = None
    if len(parts) == 11:
        vals = list(map(float, parts[3:11]))
        quad = [(vals[i], vals[i+1]) for i in range(0, 8, 2)]
    return name, d1, d2, quad

def default_transforms(img_h=256, img_w=192, train=True):
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    if train:
        return transforms.Compose([
            transforms.Resize((img_h, img_w)),  # HxW (your target is 256x192)
            transforms.ToTensor(),
            norm,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            norm,
        ])

class SJNDataset(Dataset):
    """
    Mixes SJN-style positives (from a label .txt + positive image folder)
    with negatives (all images in a separate folder). The label file only
    lists positives; negatives have no digits by definition.

    Returns: (image_tensor, len_id, d1, d2, meta_dict)
      - len_id: 0=no-number, 1=1-digit, 2=2-digit
      - d1/d2: 0..9; when not applicable -> -100 (for CE ignore_index)
      - meta: { "path": str, "quad": list|None, "is_pos": bool }

    Usage:
      ds = SJNPosNegDataset(
              pos_img_dir="/path/to/train_pos_images",
              neg_img_dir="/path/to/train_neg_images",
              pos_label_txt="/path/to/train_pos_label.txt",
              transform=default_transforms(256,192,train=True)
           )
    """
    def __init__(self,
                 pos_img_dir: str,
                 neg_img_dir: Optional[str],
                 pos_label_txt: str,
                 transform=None,
                 include_negatives: bool = True,
                 use_quad_crop: bool = False,
                 quad_expand: float = 0.05,
                 target_size: Tuple[int,int] = (256,192),  # H, W
                 return_meta: bool = False):
        self.pos_root = Path(pos_img_dir)
        self.neg_root = Path(neg_img_dir) 
        self.label_txt = Path(pos_label_txt)
        self.transform = transform or default_transforms(*target_size, train=True)
        self.include_negatives = include_negatives and (self.neg_root is not None)
        self.use_quad_crop = use_quad_crop
        self.quad_expand = float(quad_expand)
        self.H, self.W = target_size
        self.return_meta = return_meta

        self.samples: List[Dict] = []
        self._load()

    def _load(self):
        # Positives from label file
        assert self.label_txt.exists(), f"Label file not found: {self.label_txt}"
        with self.label_txt.open() as f:
            for line in f:
                parsed = _parse_sjn_line(line)
                if parsed is None:
                    continue
                name, d1_raw, d2_raw, quad = parsed
                img_path = self.pos_root / name
                if not img_path.exists():
                    # try flat search as fallback
                    alt = list(self.pos_root.rglob(name))
                    if len(alt) == 0:
                        print(f"[SJNPosNegDataset] Warning: image not found for {name}, Negative assumed.")
                        continue
                    img_path = alt[0]

                d1, d2, no_2_digit = _decode_sjn_digits(d1_raw, d2_raw)
                # print(f"[SJNPosNegDataset] {img_path} -> d1={d1}, d2={d2}, quad={quad}")

                # Build targets
                if no_2_digit:
                    len_id, t1, t2 = 1, d1, d2
                else:
                    len_id, t1, t2 = 2, d1, d2

                self.samples.append({
                    "path": img_path, "len_id": len_id, "d1": t1, "d2": t2,
                    "quad": quad, "is_pos": True
                })

        # Negatives: any image file in neg_root
        if self.include_negatives and self.neg_root.exists():
            for p in self.neg_root.rglob("*"):
                if p.suffix.lower() in IMG_EXTS:
                    self.samples.append({
                        "path": p, "len_id": 0, "d1": 10, "d2": 10,
                        "quad": None, "is_pos": False
                    })

        if len(self.samples) == 0:
            raise RuntimeError("No samples found. Check your folders and label file paths.")

        print(f"[SJNPosNegDataset] total={len(self.samples)} | "
              f"pos={sum(s['is_pos'] for s in self.samples)} | "
              f"neg={sum(1 for s in self.samples if not s['is_pos'])}")

    def __len__(self):
        return len(self.samples)

    def _crop_with_quad(self, img: Image.Image, quad) -> Image.Image:
        # Simple bbox around the quad with padding, in normalized coords
        if not quad:
            return img
        xs = [q[0] for q in quad]
        ys = [q[1] for q in quad]
        x1, y1, x2, y2 = max(min(xs), 0.0), max(min(ys), 0.0), min(max(xs), 1.0), min(max(ys), 1.0)

        w_pad = self.quad_expand * (x2 - x1 + 1e-6)
        h_pad = self.quad_expand * (y2 - y1 + 1e-6)
        x1 = max(0.0, x1 - w_pad)
        y1 = max(0.0, y1 - h_pad)
        x2 = min(1.0, x2 + w_pad)
        y2 = min(1.0, y2 + h_pad)
        W, H = img.size  # PIL: (W,H)
        box = (int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H))
        return img.crop(box)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s["path"]).convert("RGB")
        if self.use_quad_crop and s["quad"] is not None:
            img = self._crop_with_quad(img, s["quad"])
        if self.transform:
            img = self.transform(img)

        len_id = torch.tensor(s["len_id"], dtype=torch.long)
        d1 = torch.tensor(s["d1"], dtype=torch.long)
        d2 = torch.tensor(s["d2"], dtype=torch.long)

        if self.return_meta:
            meta = {"path": str(s["path"]), "is_pos": s["is_pos"], "quad": s["quad"]}
            return img, len_id, d1, d2, meta
        else:
            return img, len_id, d1, d2
