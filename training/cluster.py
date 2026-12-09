"""
Gom cụm bằng đặc trưng ImageNet (CHƯA train) để chọn số cụm K.

    python cluster.py select            # thử K = 2..10, in bảng số đo, gợi ý K
    python cluster.py view --k 4        # xem ảnh mẫu và chỉ số từng cụm với K = 4
"""
import argparse
import sys

import numpy as np
import pandas as pd

import config as C
from engine import (DEVICE, Space, SplitData, check_crop_info, cluster_features, kmeans, make_cluster_net, suggest_k,
                    sweep_k, write_report)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    ap = argparse.ArgumentParser(description="Gom cụm và chọn K")
    ap.add_argument("cmd", choices=["select", "view"])
    ap.add_argument("--k", type=int)
    ap.add_argument("--limit-subjects", type=int, help="chỉ dùng N người (chạy thử)")
    a = ap.parse_args()
    if a.cmd == "view" and not a.k:
        ap.error("view cần --k")
    check_crop_info()
    print(f"Thiết bị: {DEVICE}. Đang nạp ảnh train…", flush=True)
    data = SplitData("train", pd.read_csv(C.FRAMES_CSV), a.limit_subjects)
    feats = cluster_features(make_cluster_net(), data)
    x = Space(feats)(feats)
    out = C.ROOT / "runs" / "cluster"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(data)} mẫu, {data.meta.subject.nunique()} người, đặc trưng {feats.shape[1]} -> {x.shape[1]} chiều\n")

    if a.cmd == "select":
        t = sweep_k(x, data.meta)
        t.to_csv(out / "chon_k.csv", index=False, encoding="utf-8-sig")
        print(t.round(3).to_string(index=False))
        print("\nsilhouette, on_dinh: CÀNG CAO càng tốt. davies_bouldin: CÀNG THẤP càng tốt.")
        print("NMI_nguoi, NMI_kinh: càng thấp càng tốt (cao = gom theo mặt người/kính, không phải biểu cảm).")
        s = suggest_k(t)
        print(f"Gợi ý: K = {s}" if s else "Không có K nào vừa ổn định (>= 0.7) vừa không có cụm < 1%. Hãy xem view vài K.")
        print("Số đo chỉ là gợi ý: hãy chạy view để xem ảnh trước khi chốt K.")
    else:
        km = kmeans(x, a.k)
        dist = np.linalg.norm(x - km.cluster_centers_[km.labels_], axis=1)
        print(write_report(data, km.labels_, dist, out, f"k{a.k}").to_string())
        print(f"\nẢnh mẫu: {out / f'cum_k{a.k}.jpg'}")


if __name__ == "__main__":
    main()
