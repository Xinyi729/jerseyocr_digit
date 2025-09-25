
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
from jomn_helper import JOMNHelper
from time import time
from tqdm import tqdm

IMG_EXTS = {".jpg",".jpeg",".png",".bmp",".webp"}

class FolderImages(Dataset):
    def __init__(self, root: str, img_h=256, img_w=192):
        self.paths = [p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS]
        if not self.paths:
            raise RuntimeError(f"No images found in {root}")

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        return np.array(img), str(p), p.name

# ============ Inference (PyTorch) ============

valid_pos_img_dir = 'SJN-210k/test/test_pos_image'
valid_neg_img_dir = 'SJN-210k/test/test_neg_image'
valid_pos_label_txt = 'SJN-210k/test/test_pos_label.txt'

# os.system("pip install -U gdown")
# os.system("gdown 16yQDv-n1ApjQUjEQrUV013lZ5Ejkhygj")
weights_pth = "jersey_ocr_best.pth"
out_csv = 'predictions.csv'
batch_size=256
num_workers=4
thr_len=0.0
thr_digit=0.0

ds = FolderImages(valid_pos_img_dir, img_h=256, img_w=192)

helper = JOMNHelper(use_small=False, weights_path='jersey_ocr_large.pth')

now = time()

with torch.no_grad():
    for imgs, fullpaths, names in tqdm(ds):

        num, pot, conf = helper(imgs)

duration = time() - now
print(f"[done] {len(ds)} images in {duration:.1f}s, {len(ds)/duration:.1f} img/s")

# delete length
with torch.no_grad():
    for imgs, fullpaths, names in tqdm(ds):

        num, conf = helper(imgs)

duration = time() - now
print(f"[done] {len(ds)} images in {duration:.1f}s, {len(ds)/duration:.1f} img/s")
