"""
Đánh giá cuối cùng trên tập TEST (14 người chưa từng thấy khi train) và Dash.

    python evaluate.py                                   # mọi mô hình trong runs/ có model.pt
    python evaluate.py --runs runs/mobilenet_v3_small_k4 runs/resnet18_k4
    python evaluate.py --skip-cluster                    # bỏ phần khớp cụm (nặng RAM)

Ba phần:
  1. Phát hiện NGÁP mức video (accuracy, precision, recall, F1, ma trận nhầm lẫn).
     Nhãn có sẵn của YawDD: video Yawning/TalkingYawning = có ngáp; Normal/Talking = không.
     Mỗi phương pháp chạy ĐÚNG luật của web app (js/detector.js chạy bằng Node, ngưỡng mặc định "Vừa"),
     không chỉnh ngưỡng trên test. Video báo >= 1 lần ngáp thì tính là "có ngáp".
  2. Báo nhầm: số lần báo buồn ngủ / mất tập trung trên video không có người ngủ gật (YawDD không quay cảnh ngủ).
  3. Khớp cụm trên test: cụm mô hình dự đoán so với cụm K-means (cùng cách làm lúc train).
  4. Kích thước và tốc độ encoder ONNX (CPU, 1 luồng).

Kết quả: runs/eval/ (CSV + tom_tat.md).
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score

import config as C
from data import build_windows, load_crop
from engine import DEVICE, normalize
from export import LABEL, cluster_roles, session, time_encoder
from model import load_checkpoint

OUT = C.ROOT / "runs" / "eval"
POS = {"Yawning", "TalkingYawning"}


# ---------------------------------------------------------------- xác suất CNN cho từng khung
@torch.no_grad()
def cnn_probs(model, frames, batch=256):
    """-> dict (video_id, idx khung cuối cửa sổ) -> vector xác suất K cụm. Cửa sổ trượt từng khung."""
    items = build_windows(frames, stride=1)
    names = sorted({c for it in items for c in it["crops"] + it["base"]})
    pos = {n: i for i, n in enumerate(names)}
    with ThreadPoolExecutor(8) as ex:
        imgs = torch.from_numpy(np.stack(list(ex.map(load_crop, names))))
    model.eval()
    feats = torch.cat([model.encoder(normalize(imgs[i:i + batch].to(DEVICE))).float().cpu()
                       for i in range(0, len(imgs), batch)])
    win = torch.tensor([[pos[c] for c in it["crops"]] for it in items])
    base = torch.tensor([[pos[c] for c in it["base"]] for it in items])
    out = {}
    for i in range(0, len(items), 1024):
        w, b = feats[win[i:i + 1024]].to(DEVICE), feats[base[i:i + 1024]].mean(1).to(DEVICE)
        p = model.head(w, b).softmax(1).cpu().numpy()
        for it, q in zip(items[i:i + 1024], p):
            out[(it["video_id"], it["start"] + C.WINDOW - 1)] = q
    return out


# ---------------------------------------------------------------- chạy luật của web
def run_detector(frames, probs, methods):
    vids = []
    for vid, g in frames.groupby("video_id", sort=True):
        g = g.sort_values("idx")
        rows = []
        for r in g.itertuples():
            fr = {"t": float(r.t), "face": int(r.face)}
            if r.face:
                fr.update(ear=r.ear, mar=r.mar, blink=r.blink, jaw=r.jaw, yaw=r.yaw, pitch=r.pitch)
                cn = {k: float(p[(vid, r.idx)]) for k, p in probs.items() if (vid, r.idx) in p}
                if cn:
                    fr["cnn"] = cn
            rows.append(fr)
        vids.append({"id": vid, "frames": rows})
    OUT.mkdir(parents=True, exist_ok=True)
    inp, outp = OUT / "_detector_in.json", OUT / "_detector_out.json"
    inp.write_text(json.dumps({"methods": methods, "videos": vids}))
    subprocess.run(["node", str(C.ROOT / "eval_detector.mjs"), str(inp), str(outp)], check=True)
    res = json.loads(outp.read_text(encoding="utf-8"))
    inp.unlink(); outp.unlink()
    return res


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0), "F1": f1_score(y, p, zero_division=0),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


# ---------------------------------------------------------------- khớp cụm trên test
def cluster_agreement(runs):
    from engine import SplitData, Space, align_to, cluster_features, kmeans, make_cluster_net
    from train import predict
    fr = pd.read_csv(C.FRAMES_CSV)
    train, test = SplitData("train", fr), SplitData("test", fr)
    net = make_cluster_net()
    ft, fte = cluster_features(net, train), cluster_features(net, test)
    space = Space(ft)
    rows = []
    for run in runs:
        model, _ = load_checkpoint(run / "model.pt", DEVICE)
        k = model.num_clusters
        km = kmeans(space(ft), k)
        saved = pd.read_csv(run / "nhan_vong1_train.csv")["cum"].to_numpy()
        perm = align_to(saved, km.labels_, k)
        y = perm[km.predict(space(fte))]
        pred = predict(model, test, 64).argmax(1).numpy()
        rows.append({"mo_hinh": LABEL.get(model.hparams["backbone"]), "run": run.name, "mau_test": len(y),
                     "khop_cum": (pred == y).mean(), "F1_theo_cum": f1_score(y, pred, average="macro"),
                     "recall_cum_ha_mieng": recall_score(y, pred, labels=[c["id"] for c in cluster_roles(run) if c["role"] == "mouth"], average="macro", zero_division=0)})
        del model
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    ap = argparse.ArgumentParser(description="Đánh giá trên tập test")
    ap.add_argument("--runs", nargs="*", type=Path)
    ap.add_argument("--skip-cluster", action="store_true")
    a = ap.parse_args()
    runs = [r if r.is_absolute() else Path.cwd() / r for r in a.runs] if a.runs else \
        sorted(p.parent for p in (C.ROOT / "runs").glob("*/model.pt"))
    order = {"mobilenet_v3_small": 0, "mobilenet_v3_large": 1, "resnet18": 2}
    models = {}
    for r in runs:
        m, _ = load_checkpoint(r / "model.pt", DEVICE)
        models[r] = m
    runs.sort(key=lambda r: order.get(models[r].hparams["backbone"], 9))
    OUT.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(C.FRAMES_CSV)
    md = ["# Kết quả đánh giá", "", f"Tạo lúc {time.strftime('%Y-%m-%d %H:%M')} bằng `python evaluate.py`.", ""]

    # 1-2. Ngáp mức video + báo nhầm
    for split in ("test", "dash"):
        fr = frames[frames["split"] == split]
        probs, methods = {}, [{"name": "Landmark + ngưỡng", "mode": "landmark"},
                              {"name": "Blendshape + ngưỡng", "mode": "model"},
                              {"name": "Kết hợp (landmark + blendshape)", "mode": "fusion"}]
        for r in runs:
            m = models[r]
            mouth = [c["id"] for c in cluster_roles(r) if c["role"] == "mouth"]
            p = cnn_probs(m, fr)
            key = LABEL.get(m.hparams["backbone"], r.name)
            probs[key] = {k: float(v[mouth].sum()) for k, v in p.items()}
            methods += [{"name": f"CNN {key}", "mode": "cnn", "cnn": key},
                        {"name": f"Kết hợp + CNN {key}", "mode": "fusion", "cnn": key}]
        print(f"[{split}] chạy luật web trên {fr['video_id'].nunique()} video × {len(methods)} phương pháp…", flush=True)
        res = run_detector(fr, probs, methods)
        vinfo = fr.groupby("video_id")[["video_label", "subject"]].first()
        per = []
        for vid, d in res.items():
            for name, r in d.items():
                per.append({"video_id": vid, "nhan": vinfo.loc[vid, "video_label"], "phuong_phap": name, **r})
        per = pd.DataFrame(per)
        per.to_csv(OUT / f"tung_video_{split}.csv", index=False, encoding="utf-8-sig")
        per["co_ngap_that"] = per["nhan"].isin(POS).astype(int) if split == "test" else 1
        per["bao_ngap"] = (per["yawns"] > 0).astype(int)
        names = [m["name"] for m in methods]
        if split == "test":
            tab = pd.DataFrame([{"phuong_phap": n, **metrics(g["co_ngap_that"], g["bao_ngap"]),
                                 "bao_nham_tren_video_noi": int(g[(g["nhan"] == "Talking")]["bao_ngap"].sum())}
                                for n in names for g in [per[per["phuong_phap"] == n]]])
            tab.to_csv(OUT / "ngap_muc_video_test.csv", index=False, encoding="utf-8-sig")
            print(tab.round(3).to_string(index=False))
            md += [f"## 1. Phát hiện ngáp mức video, tập test ({len(vinfo)} video, {vinfo['subject'].nunique()} người, "
                   f"{int(vinfo['video_label'].isin(POS).sum())} video có ngáp)", "",
                   "Ngưỡng mặc định của web (độ nhạy Vừa), không chỉnh trên test. Video có >= 1 lần báo ngáp = dự đoán có ngáp.", "",
                   tab.round(3).to_markdown(index=False), ""]
            fa = per.groupby("phuong_phap", sort=False).agg(video=("video_id", "nunique"), phut=("seconds", lambda s: s.sum() / 60),
                                                         bao_buon_ngu=("drowsy", "sum"), bao_mat_tap_trung=("distracted", "sum"),
                                                         giay_buon_ngu=("drowsySec", "sum"), giay_mat_tap_trung=("distractedSec", "sum")).reset_index()
            fa["buon_ngu_moi_phut"] = fa["bao_buon_ngu"] / fa["phut"]
            fa.to_csv(OUT / "canh_bao_test.csv", index=False, encoding="utf-8-sig")
            md += ["## 2. Cảnh báo buồn ngủ / mất tập trung trên tập test", "",
                   "YawDD không quay cảnh ngủ gật, nên mọi lần báo **buồn ngủ** ở đây coi là báo nhầm. "
                   "Báo **mất tập trung** có thể đúng (người trong video có quay đầu, nhìn gương).", "",
                   fa.round(2).to_markdown(index=False), ""]
        else:
            tab = per.groupby("phuong_phap", sort=False)["bao_ngap"].agg(["sum", "count"]).reset_index()
            tab["recall"] = tab["sum"] / tab["count"]
            tab.to_csv(OUT / "ngap_dash.csv", index=False, encoding="utf-8-sig")
            print(tab.round(3).to_string(index=False))
            md += [f"## 3. Dash: camera trên taplo, góc khác lúc train ({len(vinfo)} video, mỗi video đều có đoạn ngáp)", "",
                   "Chỉ tính được recall (tỉ lệ video phát hiện được ít nhất 1 lần ngáp).", "",
                   tab.rename(columns={"sum": "video_phat_hien", "count": "video"}).round(3).to_markdown(index=False), ""]

    # 3. khớp cụm
    if not a.skip_cluster:
        print("Khớp cụm trên test…", flush=True)
        ca = cluster_agreement(runs)
        ca.to_csv(OUT / "khop_cum_test.csv", index=False, encoding="utf-8-sig")
        print(ca.round(3).to_string(index=False))
        md += ["## 4. Khớp cụm trên tập test", "",
               "So cụm mô hình dự đoán với cụm K-means (đặc trưng ResNet18 ImageNet, cùng cách lúc train). "
               "Đây là mức mô hình học lại được cách gom nhóm, KHÔNG phải độ chính xác so với nhãn người gán.", "",
               ca.round(3).to_markdown(index=False), ""]

    # 4. kích thước, tốc độ
    sp = []
    for r in runs:
        enc = r / "onnx" / "encoder.onnx"
        if not enc.exists():
            continue
        m = models[r]
        sp.append({"mo_hinh": LABEL.get(m.hparams["backbone"]), "tham_so_trieu": sum(p.numel() for p in m.parameters()) / 1e6,
                   "encoder_MB": enc.stat().st_size / 1e6, "ms_moi_anh_CPU_1_luong": time_encoder(enc)})
    sp = pd.DataFrame(sp)
    sp.to_csv(OUT / "toc_do.csv", index=False, encoding="utf-8-sig")
    md += ["## 5. Kích thước và tốc độ encoder ONNX (laptop, CPU 1 luồng, onnxruntime)", "",
           sp.round(2).to_markdown(index=False), "",
           "Tốc độ trên trình duyệt / điện thoại: đo bằng bảng *Hiệu năng* trong web app rồi xuất JSON.", ""]
    (OUT / "tom_tat.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nXong: {OUT / 'tom_tat.md'}")


if __name__ == "__main__":
    main()
