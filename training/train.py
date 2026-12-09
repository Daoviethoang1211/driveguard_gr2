"""
Huấn luyện theo kiểu DeepCluster: gom cụm -> nhãn giả -> fine-tune -> gom lại, lặp nhiều vòng.

    python train.py --k 4
    python train.py --k 4 --backbone mobilenet_v3_small

Kết quả trong runs/<tên>/: model.pt, history.csv, ảnh và chỉ số từng cụm.
LƯU Ý: 'khop_cum' là mức khớp với NHÃN CỤM, không phải độ chính xác thật. Tập test không được đụng tới ở đây.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, normalized_mutual_info_score

import config as C
from engine import (DEVICE, Space, SplitData, align_to, check_crop_info, cluster_features, kmeans, make_cluster_net,
                    write_report)
from model import BACKBONES, DriverStateNet, save_checkpoint

CUDA = DEVICE == "cuda"


def run_epoch(model, data, labels, opt, scaler, batch, rng, gen):
    """Một epoch. Cụm hiếm được lấy mẫu dày hơn (trọng số 1/căn số lượng)."""
    model.train()
    count = np.bincount(labels, minlength=model.num_clusters)
    p = 1 / np.sqrt(count[labels])
    order = rng.choice(len(labels), len(labels), p=p / p.sum())
    total = n = 0
    for i in range(0, len(order), batch):
        idx = torch.from_numpy(order[i:i + batch])
        if len(idx) < 2:            # BatchNorm cần ít nhất 2 mẫu
            continue
        w, b = data.batch(idx, gen)
        y = torch.from_numpy(labels[idx.numpy()]).long().to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, enabled=CUDA):
            loss = F.cross_entropy(model(w, b), y, label_smoothing=0.1)
        if not torch.isfinite(loss):
            raise RuntimeError("Loss không hữu hạn, thử giảm --lr")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 5.0)
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(idx)
        n += len(idx)
    return total / n


@torch.no_grad()
def predict(model, data, batch):
    model.eval()
    out = []
    for i in range(0, len(data), batch):
        w, b = data.batch(torch.arange(i, min(i + batch, len(data))))
        with torch.autocast(DEVICE, enabled=CUDA):
            out.append(model(w, b).float().cpu())
    return torch.cat(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    ap = argparse.ArgumentParser(description="Huấn luyện mô hình trạng thái người lái")
    ap.add_argument("--k", type=int, required=True, help="số cụm, chọn bằng cluster.py")
    ap.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    ap.add_argument("--rounds", type=int, default=1, help="số vòng gom cụm + fine-tune; > 1 chỉ cho resnet18")
    ap.add_argument("--head-epochs", type=int, default=3, help="epoch chỉ train phần đuôi, mỗi vòng")
    ap.add_argument("--epochs", type=int, default=8, help="epoch train toàn bộ tối đa, mỗi vòng")
    ap.add_argument("--patience", type=int, default=3, help="dừng sớm nếu val không tốt lên")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3, help="cho phần đuôi; encoder dùng lr/10")
    ap.add_argument("--name", help="tên thư mục kết quả")
    ap.add_argument("--limit-subjects", type=int, help="chỉ dùng N người mỗi tập (chạy thử)")
    a = ap.parse_args()
    if a.rounds < 1 or a.batch < 2 or a.head_epochs + a.epochs < 1:
        ap.error("cần rounds >= 1, batch >= 2 và ít nhất 1 epoch mỗi vòng")
    if a.rounds > 1 and a.backbone != "resnet18":
        ap.error("gom cụm lại (rounds > 1) chỉ hỗ trợ resnet18")
    check_crop_info()
    out = C.ROOT / "runs" / (a.name or f"{a.backbone}_k{a.k}")
    if (out / "model.pt").exists():
        raise SystemExit(f"{out} đã có kết quả. Đặt tên khác bằng --name để không ghi đè.")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(C.SEED)
    rng, gen = np.random.default_rng(C.SEED), torch.Generator().manual_seed(C.SEED)
    print(f"Thiết bị: {DEVICE}. Đang nạp ảnh…", flush=True)
    frames = pd.read_csv(C.FRAMES_CSV)
    train, val = (SplitData(s, frames, a.limit_subjects) for s in ("train", "val"))
    print(f"train {len(train)} mẫu / {train.meta.subject.nunique()} người, val {len(val)} / {val.meta.subject.nunique()}")
    model = DriverStateNet(a.backbone).to(DEVICE)
    history, prev = [], None

    for r in range(1, a.rounds + 1):
        # 1. Gom cụm: vòng đầu bằng ResNet18 ImageNet, các vòng sau bằng encoder đang train
        net = make_cluster_net() if r == 1 else model.encoder
        ft, fv = cluster_features(net, train), cluster_features(net, val)
        space = Space(ft)
        xt, xv = space(ft), space(fv)
        km = kmeans(xt, a.k)
        perm = np.arange(a.k) if prev is None else align_to(prev, km.labels_, a.k)
        yt, yv = perm[km.labels_], perm[km.predict(xv)]
        info = {"NMI_vong_truoc": None if prev is None else round(normalized_mutual_info_score(prev, yt), 3),
                "NMI_nguoi": round(normalized_mutual_info_score(train.meta["subject"], yt), 3),
                "NMI_kinh": round(normalized_mutual_info_score(train.meta["glasses"], yt), 3)}
        print(f"\n=== Vòng {r}/{a.rounds}: cỡ cụm {np.bincount(yt, minlength=a.k).tolist()}  {info}", flush=True)
        dist = np.linalg.norm(xt - km.cluster_centers_[km.labels_], axis=1)
        write_report(train, yt, dist, out, f"vong{r}_train")
        prev = yt

        # 2. Lớp phân loại mới, rồi fine-tune
        model.set_num_clusters(a.k)
        best, best_loss, bad = None, float("inf"), 0
        stages = [("đuôi", a.head_epochs, True), ("toàn bộ", a.epochs, False)]
        for stage, n_ep, frozen in stages:
            model.freeze_encoder(frozen)
            groups = [{"params": model.head.parameters(), "lr": a.lr}]
            if not frozen:
                groups.append({"params": model.encoder.parameters(), "lr": a.lr / 10})
                bad = 0
            opt = torch.optim.AdamW(groups, weight_decay=1e-4)
            scaler = torch.amp.GradScaler(DEVICE, enabled=CUDA)
            for ep in range(1, n_ep + 1):
                t0 = time.time()
                loss = run_epoch(model, train, yt, opt, scaler, a.batch, rng, gen)
                logit = predict(model, val, a.batch * 2)
                vloss = F.cross_entropy(logit, torch.from_numpy(yv).long()).item()
                pv = logit.argmax(1).numpy()
                rec = {"vong": r, "giai_doan": stage, "epoch": ep, "loss_train": round(loss, 4), "loss_val": round(vloss, 4),
                       "val_khop_cum": round(float((pv == yv).mean()), 4),
                       "val_F1_theo_cum": round(f1_score(yv, pv, average="macro", labels=sorted(set(yv)), zero_division=0), 4),
                       "giay": round(time.time() - t0, 1), **info}
                history.append(rec)
                pd.DataFrame(history).to_csv(out / "history.csv", index=False, encoding="utf-8-sig")
                print(f"  {stage:8s} epoch {ep}: train {loss:.3f}  val {vloss:.3f}  khớp cụm {rec['val_khop_cum']:.3f}  "
                      f"F1 theo cụm {rec['val_F1_theo_cum']:.3f}  ({rec['giay']} s)", flush=True)
                if vloss < best_loss:
                    best_loss, bad = vloss, 0
                    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if not frozen and bad >= a.patience:
                        print("  dừng sớm")
                        break
        model.load_state_dict(best)
        save_checkpoint(model, out / f"vong{r}.pt", round=r, val_loss=best_loss)

    # 3. Kết quả cuối: cụm do MÔ HÌNH dự đoán (cái sẽ chạy trên điện thoại)
    model.freeze_encoder(False)
    for name, d in (("train", train), ("val", val)):
        prob = predict(model, d, a.batch * 2).softmax(1).numpy()
        lab = prob.argmax(1)
        print(f"\n--- Cụm mô hình dự đoán trên {name} (tin cậy trung bình {prob.max(1).mean():.2f})")
        print(write_report(d, lab, 1 - prob.max(1), out, f"model_{name}").to_string())
    save_checkpoint(model, out / "model.pt", args={k: v for k, v in vars(a).items()}, val_loss=best_loss)
    print(f"\nXong. Kết quả: {out}\nMở cum_model_val.jpg để xem ảnh từng cụm và đặt tên.")


if __name__ == "__main__":
    main()
