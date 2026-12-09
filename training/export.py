"""
Xuất ONNX từ mô hình đã train, kiểm tra khớp với PyTorch và (tuỳ chọn) đưa vào web.

    python export.py runs/mobilenet_v3_small_k4                 # chỉ xuất + kiểm tra
    python export.py runs/mobilenet_v3_small_k4 --deploy        # xuất + chép vào ../models/cnn/ cho web
    python export.py runs/mobilenet_v3_small_k4 --deploy --default    # và đặt làm mô hình mặc định
    python export.py runs/mobilenet_v3_small_k4 --int8          # thêm bản lượng tử hoá INT8 để so sánh

Web đọc mọi thông số từ model.json (cỡ ảnh, số khung, ý nghĩa từng cụm), nên train lại rồi
--deploy là đủ, không phải sửa code web. Chỉ khi đổi CÁCH CẮT ẢNH (prepare_dataset.crop_matrix)
mới phải sửa js/cnn.js cho giống.
"""
import argparse
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

import config as C
from model import export_onnx, load_checkpoint

WEB_MODELS = C.PROJECT / "models" / "cnn"
SW = C.PROJECT / "sw.js"
LABEL = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3-S", "mobilenet_v3_large": "MobileNetV3-L"}


def session(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def onnx_probs(enc, head, window, base):
    """Chạy đúng như web: encoder từng ảnh, trung bình đặc trưng mốc, rồi head."""
    fw = np.stack([enc.run(None, {"image": w.numpy()})[0] for w in window])          # [N,T,D]
    fb = np.stack([enc.run(None, {"image": b.numpy()})[0].mean(0) for b in base])     # [N,D]
    return head.run(None, {"feats": fw.astype(np.float32), "base": fb.astype(np.float32)})[0]


def check_random(model, enc, head):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(2, C.WINDOW, 3, C.CROP_SIZE, C.CROP_SIZE, generator=g)
    b = torch.randn(2, C.BASE_FRAMES, 3, C.CROP_SIZE, C.CROP_SIZE, generator=g)
    with torch.no_grad():
        ref = model(w, b).softmax(1).numpy()
    return float(np.abs(onnx_probs(enc, head, w, b) - ref).max())


def check_real(model, enc_paths, head, n=300):
    """So khớp trên cửa sổ thật của tập val: lệch xác suất lớn nhất và tỉ lệ cùng cụm."""
    from engine import SplitData
    data = SplitData("val", pd.read_csv(C.FRAMES_CSV))
    idx = torch.from_numpy(np.random.default_rng(0).choice(len(data), min(n, len(data)), replace=False))
    out = {}
    with torch.no_grad():
        ref = torch.cat([model(*data.batch(idx[i:i + 32], device="cpu")).softmax(1) for i in range(0, len(idx), 32)]).numpy()
    for tag, p in enc_paths.items():
        enc = session(p)
        got = np.concatenate([onnx_probs(enc, head, *data.batch(idx[i:i + 32], device="cpu"))
                              for i in range(0, len(idx), 32)])
        out[tag] = {"max_diff": float(np.abs(got - ref).max()),
                    "same_cluster": float((got.argmax(1) == ref.argmax(1)).mean())}
    return out, data


def time_encoder(path, runs=30):
    s = session(path)
    x = np.random.default_rng(0).standard_normal((1, 3, C.CROP_SIZE, C.CROP_SIZE)).astype(np.float32)
    for _ in range(5):
        s.run(None, {"image": x})
    t = time.perf_counter()
    for _ in range(runs):
        s.run(None, {"image": x})
    return (time.perf_counter() - t) / runs * 1000


def quantize_int8(enc_path, out_path, n_calib=200):
    """INT8 tĩnh (QDQ, theo kênh), hiệu chỉnh bằng ảnh mặt thật của tập train."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from data import load_crop, to_tensor
    fr = pd.read_csv(C.FRAMES_CSV)
    crops = fr[(fr["split"] == "train") & (fr["face"] == 1)]["crop"].sample(n_calib, random_state=C.SEED).tolist()

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(crops)

        def get_next(self):
            c = next(self.it, None)
            return None if c is None else {"image": to_tensor([load_crop(c)]).numpy()}

    pre = out_path.with_suffix(".pre.onnx")
    quant_pre_process(str(enc_path), str(pre))
    quantize_static(str(pre), str(out_path), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    pre.unlink()
    return out_path


def cluster_roles(run):
    """Gán ý nghĩa cho từng cụm từ bảng chỉ số do train.py ghi (cụm mô hình dự đoán trên train).
    Chỉ để HIỂN THỊ và để web biết cụm nào là 'há miệng'; không đụng gì tới mô hình."""
    p = run / "cum_model_train.csv"
    if not p.exists():
        raise SystemExit(f"Thiếu {p}: hãy train bằng train.py để có bảng chỉ số cụm")
    t = pd.read_csv(p, encoding="utf-8-sig").set_index("cum")
    roles = {}
    mouth = t["d_mar"].idxmax()
    if t.loc[mouth, "d_mar"] > 0.15:
        roles[mouth] = "mouth"
    rest = t.drop(index=list(roles))
    normal = (rest["d_yaw"].abs() + rest["d_pitch"].abs()).idxmin()
    roles[normal] = "normal"
    out = []
    for k, r in t.iterrows():
        role = roles.get(k, "head")
        label = {"mouth": "Há miệng", "normal": "Bình thường"}.get(role, f"Đầu lệch {r['d_yaw']:+.0f}°")
        yawn = r["Yawning"] if "Yawning" in t.columns else None
        out.append({"id": int(k), "role": role, "label": label, "share": round(float(r["ti_le_%"]) / 100, 3),
                    "d_mar": round(float(r["d_mar"]), 3), "d_yaw": round(float(r["d_yaw"]), 1),
                    "d_pitch": round(float(r["d_pitch"]), 1),
                    "yawning_video_share": None if yawn is None else round(float(yawn), 2)})
    return out


def val_agreement(run):
    p = run / "history.csv"
    if not p.exists():
        return None
    h = pd.read_csv(p, encoding="utf-8-sig")
    best = h.loc[h["loss_val"].idxmin()]
    return {"khop_cum": float(best["val_khop_cum"]), "F1_theo_cum": float(best["val_F1_theo_cum"])}


def bump_sw():
    """Đổi phiên bản cache của service worker để điện thoại tải mô hình mới."""
    s = SW.read_text(encoding="utf-8")
    m = re.search(r"const VERSION = 'dg-v(\d+)';", s)
    if not m:
        print("Không tìm thấy VERSION trong sw.js, bỏ qua")
        return
    n = int(m.group(1)) + 1
    SW.write_text(s.replace(m.group(0), f"const VERSION = 'dg-v{n}';"), encoding="utf-8")
    print(f"sw.js: dg-v{n}")


def deploy(run, onnx_dir, meta, make_default, int8):
    mid = meta["id"]
    dst = WEB_MODELS / mid
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy(onnx_dir / ("encoder.int8.onnx" if int8 else "encoder.onnx"), dst / "encoder.onnx")
    shutil.copy(onnx_dir / "head.onnx", dst / "head.onnx")
    meta = {**meta, "int8": bool(int8), "encoderMB": round((dst / "encoder.onnx").stat().st_size / 1e6, 2)}
    (dst / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    idx_p = WEB_MODELS / "index.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.exists() else {"default": None, "models": []}
    idx["models"] = [m for m in idx["models"] if m["id"] != mid and (WEB_MODELS / m["id"]).exists()]
    idx["models"].append({"id": mid, "label": meta["label"], "backbone": meta["backbone"], "encoderMB": meta["encoderMB"]})
    order = {"mobilenet_v3_small": 0, "mobilenet_v3_large": 1, "resnet18": 2}
    idx["models"].sort(key=lambda m: (order.get(m["backbone"], 9), m["id"]))
    if make_default or not idx["default"] or not any(m["id"] == idx["default"] for m in idx["models"]):
        idx["default"] = mid
    idx_p.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    bump_sw()
    print(f"Đã đưa vào web: {dst}  (mặc định: {idx['default']})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Xuất ONNX và đưa vào web")
    ap.add_argument("run", type=Path, help="thư mục kết quả, ví dụ runs/mobilenet_v3_small_k4")
    ap.add_argument("--int8", action="store_true", help="tạo thêm encoder INT8 (nhỏ hơn ~3-4 lần)")
    ap.add_argument("--deploy", action="store_true", help="chép vào ../models/cnn/ để web dùng")
    ap.add_argument("--default", action="store_true", help="đặt làm mô hình mặc định trên web")
    ap.add_argument("--use-int8", action="store_true", help="khi --deploy: dùng bản INT8 thay bản float")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else (Path.cwd() / a.run)
    model, _ = load_checkpoint(run / "model.pt")
    onnx_dir = run / "onnx"
    enc, head = export_onnx(model, onnx_dir)
    paths = {"float32": enc}
    if a.int8 or a.use_int8:
        paths["int8"] = quantize_int8(enc, onnx_dir / "encoder.int8.onnx")

    hs = session(head)
    diff = check_random(model, session(enc), hs)
    print(f"Ảnh ngẫu nhiên: lệch lớn nhất {diff:.1e}", "OK" if diff < 1e-3 else "KHÔNG KHỚP")
    if diff >= 1e-3:
        raise SystemExit(1)
    real, _ = check_real(model, paths, hs)
    for tag, p in paths.items():
        r = real[tag]
        print(f"{tag:8s} {p.name:22s} {p.stat().st_size / 1e6:6.2f} MB  {time_encoder(p):6.1f} ms/ảnh (CPU 1 luồng)  "
              f"val thật: lệch {r['max_diff']:.1e}, cùng cụm {r['same_cluster']:.1%}")
    if real["float32"]["same_cluster"] < 0.99:
        raise SystemExit("ONNX float32 không khớp PyTorch trên dữ liệu thật")

    hp = model.hparams
    meta = {
        "id": run.name, "label": LABEL.get(hp["backbone"], hp["backbone"]), "backbone": hp["backbone"],
        "k": model.num_clusters, "dim": model.encoder.dim,
        "crop": {"size": C.CROP_SIZE, "scale": C.CROP_SCALE}, "fps": C.SAMPLE_FPS, "window": C.WINDOW,
        "baseFrames": C.BASE_FRAMES, "calibSec": C.CALIB_SEC, "mean": C.MEAN, "std": C.STD,
        "clusters": cluster_roles(run), "val": val_agreement(run), "onnxCheck": real,
        "exported": datetime.now().isoformat(timespec="seconds"),
    }
    (onnx_dir / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Cụm:", ", ".join(f"{c['id']}={c['label']}" for c in meta["clusters"]))
    if a.deploy:
        if a.use_int8 and real["int8"]["same_cluster"] < 0.9:
            raise SystemExit(f"INT8 chỉ cùng cụm {real['int8']['same_cluster']:.1%}, không đưa lên web")
        deploy(run, onnx_dir, meta, a.default, a.use_int8)


if __name__ == "__main__":
    main()
