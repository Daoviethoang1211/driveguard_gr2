"""Dataset PyTorch: mỗi mẫu là một CỬA SỔ khung liên tiếp + vài khung mốc của chính video đó."""
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config as C


def load_crop(rel) -> np.ndarray:
    buf = np.frombuffer((C.CROPS / rel).read_bytes(), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Ảnh hỏng: {C.CROPS / rel}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(imgs) -> torch.Tensor:
    """list ảnh RGB uint8 -> tensor [N,3,H,W] đã chuẩn hoá."""
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(C.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(C.STD).view(1, 3, 1, 1)
    return (x - mean) / std


def build_windows(frames: pd.DataFrame, window=C.WINDOW, stride=C.WINDOW // 2) -> list:
    """Tạo cửa sổ sau 3 s hiệu chỉnh. Không bắc cầu qua chỗ mất mặt, không trộn hai video."""
    out = []
    for vid, g in frames.groupby("video_id", sort=True):
        g = g.sort_values("idx")
        ok = g[g["face"] == 1]
        base = ok[ok["t"] < C.CALIB_SEC]
        if len(base) < C.BASE_FRAMES:
            continue                    # không đủ khung mốc: web app cũng không hiệu chỉnh được
        pick = np.linspace(0, len(base) - 1, C.BASE_FRAMES).round().astype(int)
        base_crops = base.iloc[pick]["crop"].tolist()
        info = {k: g.iloc[0][k] for k in ("subject", "split", "glasses", "video_label")}
        rest = ok[ok["t"] >= C.CALIB_SEC]
        idx, crops = rest["idx"].to_numpy(), rest["crop"].tolist()
        i = 0
        while i + window <= len(idx):
            if idx[i + window - 1] - idx[i] == window - 1:      # liên tiếp, không thủng
                out.append({"video_id": vid, "start": int(idx[i]), "crops": crops[i:i + window],
                            "base": base_crops, **info})
                i += stride
            else:
                i += 1                  # nhích từng khung qua chỗ mất mặt để không bỏ phí
    return out


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Đổi sáng/tương phản giống nhau cho cả cửa sổ. KHÔNG lật ngang: sẽ đảo chiều quay đầu."""
    gain = 0.7 + 0.6 * torch.rand(1, generator=g)
    bias = 0.8 * (torch.rand(1, generator=g) - 0.5)
    return x * gain + bias


class WindowDataset(Dataset):
    """Trả về dict: window [T,3,H,W], base [B,3,H,W], index.
    Không chứa nhãn; nhãn cụm (nếu có) truyền qua `pseudo`, cùng thứ tự với `items`."""

    def __init__(self, split: str, frames: pd.DataFrame = None, pseudo=None, train=False, seed=C.SEED):
        if frames is None:
            frames = pd.read_csv(C.FRAMES_CSV)
        self.items = build_windows(frames[frames["split"] == split])
        if pseudo is not None and len(pseudo) != len(self.items):
            raise ValueError(f"Số nhãn cụm {len(pseudo)} khác số cửa sổ {len(self.items)}")
        self.pseudo, self.train, self.seed, self.epoch = pseudo, train, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        i = int(i)                      # sampler có thể đưa vào số nguyên kiểu numpy
        it = self.items[i]
        x = to_tensor([load_crop(c) for c in it["crops"] + it["base"]])
        if self.train:
            g = torch.Generator().manual_seed(self.seed + self.epoch * 1_000_003 + i)
            x = augment(x, g)           # window và base cùng một phép biến đổi
        n = len(it["crops"])
        out = {"window": x[:n], "base": x[n:], "index": i}
        if self.pseudo is not None:
            out["label"] = int(self.pseudo[i])
        return out
