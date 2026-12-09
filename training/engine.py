"""Phần dùng chung cho gom cụm và huấn luyện: nạp ảnh, trích đặc trưng, gom cụm, báo cáo cụm."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

import config as C
from data import build_windows, load_crop
from model import Encoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def check_crop_info():
    """Ảnh đã cắt phải khớp config hiện tại, nếu không sẽ train trên ảnh cắt kiểu cũ mà không biết."""
    p = C.DATA / "crop_info.json"
    want = {"size": C.CROP_SIZE, "scale": C.CROP_SCALE, "fps": C.SAMPLE_FPS}
    have = json.loads(p.read_text()) if p.exists() else None
    if have != want:
        raise SystemExit(f"Ảnh trong data/ được cắt với {have}, config đang là {want}.\n"
                         "Chạy lại: python prepare_dataset.py extract")


# ---------------------------------------------------------------- dữ liệu
class SplitData:
    """Giữ toàn bộ ảnh của một tập trong RAM (train khoảng 2 GB) để không phải đọc đĩa mỗi epoch."""

    def __init__(self, split, frames, limit_subjects=None):
        fr = frames[frames["split"] == split]
        if limit_subjects:
            fr = fr[fr["subject"].isin(sorted(fr["subject"].unique())[:limit_subjects])]
        self.items = build_windows(fr)
        if not self.items:
            raise SystemExit(f"Tập {split} không có mẫu nào")
        self.names = sorted({c for it in self.items for c in it["crops"] + it["base"]})
        pos = {n: i for i, n in enumerate(self.names)}
        with ThreadPoolExecutor(8) as ex:
            imgs = list(ex.map(load_crop, self.names))
        self.images = torch.from_numpy(np.stack(imgs))                       # [M,H,W,3] uint8
        self.win = torch.tensor([[pos[c] for c in it["crops"]] for it in self.items])
        self.base = torch.tensor([[pos[c] for c in it["base"]] for it in self.items])
        self.meta = pd.DataFrame([{k: it[k] for k in ("video_id", "start", "subject", "glasses", "video_label")}
                                  for it in self.items])
        self.signals = fr[fr["face"] == 1].set_index("crop")[["ear", "mar", "blink", "jaw", "yaw", "pitch"]]

    def __len__(self):
        return len(self.items)

    def batch(self, idx, gen=None, device=DEVICE):
        """-> window [n,T,3,H,W], base [n,B,3,H,W]. Có gen thì đổi sáng ngẫu nhiên theo từng mẫu."""
        ids = torch.cat([self.win[idx], self.base[idx]], 1)
        x = normalize(self.images[ids.flatten()].to(device)).unflatten(0, ids.shape)
        if gen is not None:
            shape = (len(ids), 1, 1, 1, 1)
            gain = (0.7 + 0.6 * torch.rand(shape, generator=gen)).to(device)
            bias = (0.8 * (torch.rand(shape, generator=gen) - 0.5)).to(device)
            x = x * gain + bias
        t = self.win.shape[1]
        return x[:, :t], x[:, t:]


def normalize(u8):
    x = u8.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(C.MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(C.STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# Vùng (y0, y1, x0, x1) trong ảnh mặt 160x160 cắt với CROP_SCALE = 1.35, và cỡ ảnh đưa vào mạng
REGIONS = {"mat": ((45, 85, 25, 135), (96, 224)), "mieng": ((88, 142, 45, 115), (128, 160))}


def make_cluster_net():
    """ResNet18 ImageNet dùng để gom cụm; mọi backbone dùng chung nhãn cụm để so sánh công bằng."""
    return Encoder("resnet18").to(DEVICE).eval()


@torch.no_grad()
def cluster_features(encoder, data, batch=128):
    """Đặc trưng gom cụm [N,512]: vùng mắt + miệng qua ResNet18 tới layer3, trung bình cửa sổ trừ mốc,
    rồi chuẩn hoá theo từng người để cụm không dính danh tính. Chỉ dùng offline (cần mọi mẫu của người đó)."""
    if (C.CROP_SIZE, C.CROP_SCALE) != (160, 1.35):
        raise SystemExit("REGIONS được đo cho CROP_SIZE 160, CROP_SCALE 1.35; đổi cách cắt thì phải đo lại REGIONS.")
    if encoder.name != "resnet18":
        raise ValueError("Gom cụm chỉ hỗ trợ encoder resnet18")
    net = encoder.features[:-1]             # bỏ layer4
    was = encoder.training
    encoder.eval()
    parts = []
    for (y0, y1, x0, x1), size in REGIONS.values():
        im = data.images[:, y0:y1, x0:x1]
        z = torch.cat([net(F.interpolate(normalize(im[i:i + batch].to(DEVICE)), size=size, mode="bilinear",
                                         align_corners=False)).mean((2, 3)).float().cpu()
                       for i in range(0, len(im), batch)])
        parts.append(z[data.win].mean(1) - z[data.base].mean(1))
    encoder.train(was)
    return person_norm(torch.cat(parts, 1).numpy(), data.meta["subject"].to_numpy())


def person_norm(x, subject):
    x = x.copy()
    for s in np.unique(subject):
        o = subject == s
        x[o] = (x[o] - x[o].mean(0)) / (x[o].std(0) + 1e-6)
    return x


# ---------------------------------------------------------------- gom cụm
class Space:
    """Chuẩn hoá + PCA, chỉ học từ tập train. Không L2-normalize: độ lớn của độ lệch so với
    mốc là thông tin (gần 0 = đang bình thường)."""

    def __init__(self, feats, dim=64, seed=C.SEED):
        self.scaler = StandardScaler().fit(feats)
        self.pca = PCA(min(dim, *feats.shape), random_state=seed).fit(self.scaler.transform(feats))

    def __call__(self, feats):
        return self.pca.transform(self.scaler.transform(feats))


def kmeans(x, k, seed=C.SEED, n_init=10):
    return KMeans(k, n_init=n_init, random_state=seed).fit(x)


def sweep_k(x, meta, ks=range(2, 11), seeds=5):
    """Bảng số đo cho từng K. on_dinh = ARI trung bình giữa các lần chạy khác hạt giống."""
    rows = []
    for k in ks:
        runs = [kmeans(x, k, s, n_init=4) for s in range(seeds)]
        lab = min(runs, key=lambda r: r.inertia_).labels_
        ari = [adjusted_rand_score(runs[i].labels_, runs[j].labels_) for i in range(seeds) for j in range(i)]
        rows.append({"K": k, "silhouette": silhouette_score(x, lab), "davies_bouldin": davies_bouldin_score(x, lab),
                     "on_dinh": float(np.mean(ari)), "cum_nho_nhat": np.bincount(lab, minlength=k).min() / len(lab),
                     "NMI_nguoi": normalized_mutual_info_score(meta["subject"], lab),
                     "NMI_kinh": normalized_mutual_info_score(meta["glasses"], lab),
                     "NMI_nhan_video": normalized_mutual_info_score(meta["video_label"], lab)})
    return pd.DataFrame(rows)


def suggest_k(table):
    """K có thứ hạng trung bình tốt nhất trong các K ổn định và không có cụm quá nhỏ. None nếu không có."""
    ok = table[(table["on_dinh"] >= 0.7) & (table["cum_nho_nhat"] >= 0.01)]
    if ok.empty:
        return None
    rank = (ok["silhouette"].rank(ascending=False) + ok["davies_bouldin"].rank()
            + ok["on_dinh"].rank(ascending=False))
    return int(ok.loc[rank.idxmin(), "K"])


def align_to(prev, new, k):
    """Đổi số thứ tự cụm mới cho khớp cụm cũ nhất. Trả về perm: cụm mới j -> số perm[j]."""
    m = np.zeros((k, k))
    np.add.at(m, (new, prev), 1)
    r, c = linear_sum_assignment(-m)
    perm = np.empty(k, int)
    perm[r] = c
    return perm


# ---------------------------------------------------------------- báo cáo cụm
def cluster_profile(data, labels):
    """Mỗi cụm: cỡ, số người, chỉ số lệch so với mốc, tỉ lệ nhãn video. CHỈ để diễn giải."""
    rows = []
    for it, lab in zip(data.items, labels):
        w, b = data.signals.loc[it["crops"]], data.signals.loc[it["base"]].median()
        d = (w - b).mean()
        rows.append({"cum": lab, **{f"d_{c}": d[c] for c in d.index}})
    s = pd.DataFrame(rows).groupby("cum").mean().round(3)
    g = data.meta.assign(cum=labels).groupby("cum")
    s.insert(0, "mau", g.size())
    s.insert(1, "ti_le_%", (100 * g.size() / len(labels)).round(1))
    s.insert(2, "nguoi", g["subject"].nunique())
    for col in ("video_label", "glasses"):
        s = s.join(pd.crosstab(np.asarray(labels), data.meta[col], normalize="index").round(2))
    return s


def contact_sheet(data, labels, dist, path, n=12, tile=96, seed=C.SEED):
    """Mỗi cụm 2 hàng: hàng trên gần tâm nhất, hàng dưới ngẫu nhiên; mỗi người tối đa 1 ảnh mỗi hàng."""
    rng = np.random.default_rng(seed)
    rows = []
    mid = data.win.shape[1] // 2
    for k in sorted(set(labels.tolist())):
        ids = np.flatnonzero(labels == k)
        for order, tag in ((ids[np.argsort(dist[ids])], "gan tam"), (rng.permutation(ids), "ngau nhien")):
            seen, pick = set(), []
            for i in order:
                s = data.meta["subject"].iat[i]
                if s not in seen:
                    seen.add(s)
                    pick.append(i)
                if len(pick) == n:
                    break
            cells = [cv2.resize(data.images[data.win[i, mid]].numpy()[..., ::-1], (tile, tile)) for i in pick]
            cells += [np.zeros((tile, tile, 3), np.uint8)] * (n - len(cells))
            head = np.full((tile, 130, 3), 40, np.uint8)
            for j, txt in enumerate((f"Cum {k}", f"n={len(ids)}", tag)):
                cv2.putText(head, txt, (6, 28 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.hstack([head, *cells]))
    cv2.imencode(".jpg", np.vstack(rows))[1].tofile(str(path))


def write_report(data, labels, dist, out, tag):
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels)
    prof = cluster_profile(data, labels)
    prof.to_csv(out / f"cum_{tag}.csv", encoding="utf-8-sig")
    data.meta.assign(cum=labels).to_csv(out / f"nhan_{tag}.csv", index=False, encoding="utf-8-sig")
    contact_sheet(data, labels, np.asarray(dist), out / f"cum_{tag}.jpg")
    return prof
