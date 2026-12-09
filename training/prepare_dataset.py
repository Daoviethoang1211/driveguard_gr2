"""
Chuẩn bị YawDD: quét video -> chia tập theo người -> cắt mặt từng khung.

    python prepare_dataset.py scan             # tạo data/videos.csv (nhanh)
    python prepare_dataset.py extract          # cắt mặt mọi video, tạo data/frames.csv
    python prepare_dataset.py extract --limit 8
    python prepare_dataset.py check            # thống kê + ảnh xem thử data/preview.jpg

KHÔNG tạo nhãn cho từng khung. Các cột ear, mar, blink, jaw, yaw, pitch chỉ dùng cho
baseline và để giải thích cụm; KHÔNG được dùng để gán nhãn huấn luyện.
Cột video_label (Normal/Talking/Yawning) là nhãn cả video, chỉ dùng để đối chiếu.
"""
import argparse
import json
import math
import re
import shutil
import sys

import cv2
import numpy as np
import pandas as pd

import config as C

NAME_RE = re.compile(r"^(\d+)-(Female|Male)(.*?)(?:-(Normal|Talking|Yawning|TalkingYawning))?$", re.I)
EXT_RE = re.compile(r"(\.(avi|mp4))+$", re.I)

# Chỉ số landmark: trùng js/app.js
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_H = (78, 308)
MOUTH_V = [(81, 178), (13, 14), (311, 402)]


# ---------------------------------------------------------------- quét video
def clean_stem(filename: str) -> str:
    return EXT_RE.sub("", filename).strip()


def parse_name(filename: str) -> dict:
    """'15-FemaleSunGlasses-Yawning.avi' -> thông tin người, kính, nhãn video."""
    m = NAME_RE.match(clean_stem(filename))
    if not m:
        raise ValueError(f"Tên file lạ: {filename}")
    num, sex, rest, label = m.groups()
    low = rest.lower()
    glasses = ("sunglasses" if "sunglasses" in low else "noglasses" if "noglasses" in low
               else "glasses" if "glasses" in low else "unknown")
    label = {"normal": "Normal", "talking": "Talking", "yawning": "Yawning",
             "talkingyawning": "TalkingYawning"}.get((label or "").lower(), "Mixed")
    return {"number": int(num), "sex": sex.capitalize(), "glasses": glasses, "video_label": label}


def split_subjects(subjects: pd.DataFrame, seed: int = C.SEED) -> dict:
    """Chia theo người, phân tầng theo giới tính và việc có video đeo kính hay không."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, grp in subjects.groupby(["sex", "has_glasses"], sort=True):
        ids = sorted(grp["subject"])
        rng.shuffle(ids)
        n_val = round(len(ids) * C.SPLIT["val"])
        n_test = round(len(ids) * C.SPLIT["test"])
        for i, s in enumerate(ids):
            out[s] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return out


def scan() -> pd.DataFrame:
    rows = []
    for camera in ("Mirror", "Dash"):
        base = C.YAWDD / camera
        for p in sorted([*base.rglob("*.avi"), *base.rglob("*.mp4")]):
            info = parse_name(p.name)
            rows.append({
                "video_id": f"{camera}_{clean_stem(p.name)}",
                # Bỏ phần kính khỏi mã người: 15-FemaleGlasses và 15-FemaleSunGlasses là MỘT người.
                "subject": f"{camera}_{info['sex']}_{info['number']:02d}",
                "camera": camera, **info,
                "path": p.relative_to(C.YAWDD).as_posix(),
            })
    if not rows:
        raise RuntimeError(f"Không thấy video nào trong {C.YAWDD}")
    df = pd.DataFrame(rows)
    if df["video_id"].duplicated().any():
        raise RuntimeError("Trùng video_id: " + ", ".join(df.loc[df["video_id"].duplicated(), "video_id"]))

    mirror = df[df["camera"] == "Mirror"]
    subj = mirror.groupby("subject").agg(
        sex=("sex", "first"), has_glasses=("glasses", lambda g: bool((g != "noglasses").any()))).reset_index()
    # Dash: không rõ có trùng người với Mirror không nên để riêng, không train.
    df["split"] = df["subject"].map(split_subjects(subj)).fillna("dash")
    C.DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.VIDEOS_CSV, index=False, encoding="utf-8")
    print(f"{len(df)} video -> {C.VIDEOS_CSV}")
    print(df.groupby("split").agg(nguoi=("subject", "nunique"), video=("video_id", "size")))
    print(pd.crosstab(df["split"], df["video_label"]))
    print(pd.crosstab(df["split"], df["glasses"]))
    return df


# ---------------------------------------------------------------- hình học mặt
def ear(p, idx):
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4) + 1e-9)


def mar(p):
    w = np.linalg.norm(p[MOUTH_H[0]] - p[MOUTH_H[1]]) + 1e-9
    return float(np.mean([np.linalg.norm(p[a] - p[b]) for a, b in MOUTH_V]) / w)


def head_pose(m):
    """Ma trận 4x4 -> (yaw, pitch, roll) độ. Cùng công thức headPose() trong js/app.js."""
    deg = 180 / math.pi
    return (math.atan2(-m[2, 0], math.hypot(m[2, 1], m[2, 2])) * deg,
            math.atan2(m[2, 1], m[2, 2]) * deg,
            math.atan2(m[1, 0], m[0, 0]) * deg)


def crop_matrix(p, size=C.CROP_SIZE, scale=C.CROP_SCALE):
    """Ma trận affine 2x3: xoay cho hai mắt nằm ngang rồi lấy hình vuông quanh mặt.
    Phải viết lại y hệt bằng canvas ở web, nếu không mô hình sẽ nhận ảnh khác lúc train."""
    a, b = p[L_EYE].mean(0), p[R_EYE].mean(0)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    c, s = math.cos(-ang), math.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    q = p @ rot.T
    lo, hi = q.min(0), q.max(0)
    ctr = (lo + hi) / 2
    k = size / (float((hi - lo).max()) * scale)
    M = np.zeros((2, 3), np.float64)
    M[:, :2] = rot * k
    M[:, 2] = size / 2 - ctr * k
    return M


def crop_face(frame, p, size=C.CROP_SIZE):
    # Viền đen khi khung vuông lọt ra ngoài ảnh: giống drawImage trên canvas.
    return cv2.warpAffine(frame, crop_matrix(p, size), (size, size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ---------------------------------------------------------------- cắt mặt
def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        # Đọc vào bộ nhớ để không lỗi khi đường dẫn có dấu tiếng Việt.
        base_options=mpt.BaseOptions(model_asset_buffer=C.LANDMARKER.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5)
    return mp, vision.FaceLandmarker.create_from_options(opts)


def extract_video(row) -> list:
    """Chạy landmarker trên MỌI khung (để bám mặt ổn định) nhưng chỉ lưu SAMPLE_FPS khung/giây."""
    cap = cv2.VideoCapture(str(C.YAWDD / row["path"]))
    if not cap.isOpened():
        raise RuntimeError("không mở được video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir = C.CROPS / row["video_id"]
    if out_dir.exists():
        shutil.rmtree(out_dir)       # bỏ kết quả dở của lần chạy trước (chỉ trong data/crops)
    out_dir.mkdir(parents=True)
    mp, lm = make_landmarker()
    rows, i, k = [], 0, 0
    with lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(t * 1000)))
            i += 1
            if t + 1e-6 < k / C.SAMPLE_FPS:
                continue
            rec = {"video_id": row["video_id"], "idx": k, "t": round(t, 3), "face": 0}
            k += 1
            if res.face_landmarks:
                h, w = frame.shape[:2]
                p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])
                name = f"{rec['idx']:04d}.jpg"
                ok_w, buf = cv2.imencode(".jpg", crop_face(frame, p), [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok_w:
                    raise RuntimeError(f"không nén được ảnh {name}")
                (out_dir / name).write_bytes(buf.tobytes())
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                yaw, pitch, roll = head_pose(np.asarray(res.facial_transformation_matrixes[0]))
                rec.update(face=1, crop=f"{row['video_id']}/{name}",
                           ear=(ear(p, L_EYE) + ear(p, R_EYE)) / 2, mar=mar(p),
                           blink=(bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2, jaw=bs["jawOpen"],
                           yaw=yaw, pitch=pitch, roll=roll)
            rows.append(rec)
    cap.release()
    return rows


def _job(row: dict):
    try:
        return row["video_id"], extract_video(row), None
    except Exception as e:  # một video lỗi không làm hỏng cả lượt chạy, nhưng phải báo ra
        return row["video_id"], [], f"{type(e).__name__}: {e}"


def extract(limit=None, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    df = pd.read_csv(C.VIDEOS_CSV) if C.VIDEOS_CSV.exists() else scan()
    if limit:   # lấy đều mỗi tập vài video
        df = df.groupby("split").head(max(1, limit // df["split"].nunique())).head(limit)
    jobs = df.to_dict("records")
    frames, errors = [], []
    with ProcessPoolExecutor(workers) as ex:
        for n, (vid, rows, err) in enumerate(ex.map(_job, jobs), 1):
            frames += rows
            if err:
                errors.append((vid, err))
            faces = sum(r["face"] for r in rows)
            print(f"[{n}/{len(jobs)}] {vid}: {faces}/{len(rows)} khung có mặt" + (f"  LỖI {err}" if err else ""), flush=True)
    out = pd.DataFrame(frames).merge(
        df[["video_id", "subject", "camera", "sex", "glasses", "video_label", "split"]], on="video_id")
    out.to_csv(C.FRAMES_CSV, index=False, encoding="utf-8", float_format="%.5f")
    (C.DATA / "crop_info.json").write_text(json.dumps(
        {"size": C.CROP_SIZE, "scale": C.CROP_SCALE, "fps": C.SAMPLE_FPS}))
    print(f"{len(out)} khung -> {C.FRAMES_CSV}; video lỗi: {errors or 'không có'}")
    return out


# ---------------------------------------------------------------- kiểm tra
def check():
    df = pd.read_csv(C.FRAMES_CSV)
    per = df.groupby("subject")["split"].nunique()
    if not (per == 1).all():
        raise RuntimeError("Rò rỉ: có người nằm ở hai tập: " + ", ".join(per[per > 1].index))
    print(df.groupby("split").agg(nguoi=("subject", "nunique"), video=("video_id", "nunique"),
                                  khung=("face", "size"), co_mat=("face", "sum"),
                                  ti_le_mat=("face", "mean")).round(3))
    rate = df.groupby("video_id")["face"].mean()
    print("Video thấy mặt < 80% số khung:", rate[rate < 0.8].round(2).to_dict() or "không có")
    s = df[df["face"] == 1].groupby("subject").sample(1, random_state=C.SEED)
    s = s.sample(min(60, len(s)), random_state=C.SEED)
    tiles = [cv2.imdecode(np.frombuffer((C.CROPS / c).read_bytes(), np.uint8), 1) for c in s["crop"]]
    while len(tiles) % 12:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)])
    cv2.imencode(".jpg", grid)[1].tofile(str(C.DATA / "preview.jpg"))
    print("Ảnh xem thử:", C.DATA / "preview.jpg")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chuẩn bị dữ liệu YawDD")
    ap.add_argument("cmd", choices=["scan", "extract", "check"])
    ap.add_argument("--limit", type=int, help="chỉ xử lý khoảng N video để thử")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "scan":
        scan()
    elif a.cmd == "extract":
        extract(a.limit, a.workers)
    else:
        check()
