from train import train

train_pos_img_dir = 'SJN-210k/train/train_pos_image'
train_neg_img_dir = 'SJN-210k/train/train_neg_image'
train_pos_label_txt = 'SJN-210k/train/train_pos_label.txt'
valid_pos_img_dir = 'SJN-210k/test/test_pos_image'
valid_neg_img_dir = 'SJN-210k/test/test_neg_image'
valid_pos_label_txt = 'SJN-210k/test/test_pos_label.txt'
out_dir = "runs/jersey_mbv3_small"
epochs = 80
batch_size = 1540
<<<<<<< HEAD
workers = z
=======
workers = 32
>>>>>>> 7fbee29827f7fe840f580eb801c32c60f192c8fd
lr = 1e-3
weight_decay = 1e-4
dropout = 0.1
class_balance = False
pretrained = True
pretrained_path = None  # 'runs/jersey_mbv3/best_v3.pth'
no_amp = False
eval_every = 1
w_len = 10.0
w_d1 = 1.0
w_d2 = 1.0
grad_clip = 5.0
use_small = True



train(
    train_pos_img_dir, train_neg_img_dir, train_pos_label_txt,
    valid_pos_img_dir, valid_neg_img_dir, valid_pos_label_txt,
    out_dir=out_dir, epochs=epochs, batch_size=batch_size,
    workers=workers, lr=lr, weight_decay=weight_decay, dropout=dropout,
    class_balance=class_balance, use_small=use_small,
    pretrained=pretrained, pretrained_path=pretrained_path,
    no_amp=no_amp, eval_every=eval_every, w_len=w_len, w_d1=w_d1, w_d2=w_d2,
    grad_clip=grad_clip
)
