"""
Kiểm thử dữ liệu và mô hình. KHÔNG huấn luyện gì (không tạo trọng số, không lưu checkpoint thật).

    python -m pytest -q test_model.py
"""
import numpy as np
import pandas as pd
import pytest
import torch

import config as C
from data import WindowDataset, augment, build_windows
from model import BACKBONES, DriverStateNet, export_onnx, load_checkpoint, save_checkpoint, temporal_pool
from prepare_dataset import L_EYE, R_EYE, crop_matrix, parse_name, split_subjects

S = C.CROP_SIZE


def batch(n=2, t=C.WINDOW, b=C.BASE_FRAMES):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, t, 3, S, S, generator=g), torch.randn(n, b, 3, S, S, generator=g)


def fake_frames(n=60, missing=()):
    return pd.DataFrame([{"video_id": "v", "idx": i, "t": i / C.SAMPLE_FPS, "face": int(i not in missing),
                          "crop": f"v/{i:04d}.jpg", "subject": "s", "split": "train", "glasses": "noglasses",
                          "video_label": "Normal"} for i in range(n)])


# ---------------------------------------------------------------- chuẩn bị dữ liệu
@pytest.mark.parametrize("name,exp", [
    ("15-FemaleSunGlasses-Yawning.avi", (15, "Female", "sunglasses", "Yawning")),
    ("20-MaleGlasses-Talkingyawning.avi", (20, "Male", "glasses", "TalkingYawning")),
    ("22-MaleGlassesmoustache-Normal.avi", (22, "Male", "glasses", "Normal")),
    ("11-FemaleGlasses.avi.mp4", (11, "Female", "glasses", "Mixed")),
    ("13-MaleNoGlasses .mp4", (13, "Male", "noglasses", "Mixed")),
])
def test_parse_name(name, exp):
    d = parse_name(name)
    assert (d["number"], d["sex"], d["glasses"], d["video_label"]) == exp


def test_split_is_deterministic_and_complete():
    df = pd.DataFrame([{"subject": f"s{i:02d}", "sex": "Male" if i % 2 else "Female", "has_glasses": i % 3 == 0}
                       for i in range(90)])
    a, b = split_subjects(df), split_subjects(df)
    assert a == b and set(a) == set(df["subject"])
    n = pd.Series(a).value_counts()
    assert n["train"] > n["val"] >= 10 and n["test"] >= 10


def test_crop_matrix_levels_the_eyes_and_stays_inside():
    rng = np.random.default_rng(0)
    p = rng.uniform(-60, 60, (478, 2))
    p[L_EYE], p[R_EYE] = [-30.0, 0.0], [30.0, 0.0]
    a = np.deg2rad(20)
    p = p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [300, 200]
    M = crop_matrix(p)
    q = p @ M[:, :2].T + M[:, 2]
    assert abs(q[L_EYE].mean(0)[1] - q[R_EYE].mean(0)[1]) < 1e-6
    assert q.min() > 0 and q.max() < S


def test_windows_never_cross_a_gap_and_skip_calibration():
    w = build_windows(fake_frames(60, missing={30}))
    assert w
    for it in w:
        ids = [int(c[2:6]) for c in it["crops"]]
        assert ids == list(range(ids[0], ids[0] + C.WINDOW)) and 30 not in ids
        assert ids[0] >= C.CALIB_SEC * C.SAMPLE_FPS
        assert all(int(c[2:6]) < C.CALIB_SEC * C.SAMPLE_FPS for c in it["base"])


def test_video_without_enough_base_frames_is_skipped():
    assert build_windows(fake_frames(60, missing=set(range(13)))) == []


def test_augment_is_reproducible():
    x = torch.randn(12, 3, 8, 8)
    f = lambda: augment(x, torch.Generator().manual_seed(3))
    assert torch.equal(f(), f())


# ---------------------------------------------------------------- mô hình
@pytest.mark.parametrize("name", BACKBONES)
def test_forward_shapes(name):
    m = DriverStateNet(name, pretrained=False).eval()
    w, b = batch()
    with torch.no_grad():
        assert m.num_clusters is None
        assert m.window_features(w, b).shape == (2, 3 * m.encoder.dim)
        for k in (3, 7):            # K thay đổi được sau mỗi vòng gom cụm
            m.set_num_clusters(k)
            assert m(w, b).shape == (2, k)


def test_forward_without_k_raises():
    with pytest.raises(RuntimeError):
        DriverStateNet("mobilenet_v3_small", pretrained=False).eval()(*batch(1))


def test_base_subtraction_removes_person_offset():
    """Cùng một độ lệch cộng vào cả cửa sổ và mốc thì kết quả không đổi."""
    m = DriverStateNet("mobilenet_v3_small", 4, pretrained=False).eval()
    d = m.encoder.dim
    f, b, off = torch.randn(3, C.WINDOW, d), torch.randn(3, d), 5 * torch.randn(3, d)
    with torch.no_grad():
        assert torch.allclose(m.head(f, b), m.head(f + off[:, None], b + off), atol=1e-3)


def test_temporal_pool_constant_window():
    z = torch.ones(2, C.WINDOW, 5, requires_grad=True)
    out = temporal_pool(z)
    out.sum().backward()
    assert torch.allclose(out[:, 10:], torch.zeros(2, 5)) and torch.isfinite(z.grad).all()


@pytest.mark.parametrize("name", BACKBONES)
def test_gradients_reach_every_parameter(name):
    """Chỉ lan truyền ngược một lần để kiểm tra, không cập nhật trọng số."""
    m = DriverStateNet(name, 4, pretrained=False).train()
    w, b = batch()
    torch.nn.functional.cross_entropy(m(w, b), torch.tensor([0, 3])).backward()
    bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad


def test_freeze_keeps_encoder_fixed():
    m = DriverStateNet("mobilenet_v3_small", 4, pretrained=False).freeze_encoder().train()
    before = {k: v.clone() for k, v in m.encoder.state_dict().items()}
    w, b = batch()
    m(w, b).sum().backward()
    assert all(p.grad is None for p in m.encoder.parameters())
    assert all(torch.equal(before[k], v) for k, v in m.encoder.state_dict().items())
    assert m.head.training and not m.encoder.training


def test_checkpoint_roundtrip(tmp_path):
    m = DriverStateNet("mobilenet_v3_small", 5, pretrained=False).eval()
    save_checkpoint(m, tmp_path / "m.pt", note="x")
    n, extra = load_checkpoint(tmp_path / "m.pt")
    w, b = batch(1)
    with torch.no_grad():
        assert torch.equal(m(w, b), n(w, b))
    assert n.num_clusters == 5 and extra["note"] == "x"


@pytest.mark.parametrize("name", BACKBONES)
def test_onnx_matches_pytorch(tmp_path, name):
    ort = pytest.importorskip("onnxruntime")
    m = DriverStateNet(name, 4, pretrained=False).eval()
    enc, head = export_onnx(m, tmp_path)
    e = ort.InferenceSession(str(enc), providers=["CPUExecutionProvider"])
    h = ort.InferenceSession(str(head), providers=["CPUExecutionProvider"])
    w, b = batch(1)
    with torch.no_grad():
        ref = m(w, b).softmax(1).numpy()
    fw = e.run(None, {"image": w[0].numpy()})[0]
    fb = e.run(None, {"image": b[0].numpy()})[0]
    prob = h.run(None, {"feats": fw[None], "base": fb.mean(0, keepdims=True)})[0]
    assert np.allclose(prob, ref, atol=1e-4) and np.isclose(prob.sum(), 1, atol=1e-5)


# ---------------------------------------------------------------- trên dữ liệu thật (nếu đã cắt)
@pytest.mark.skipif(not C.FRAMES_CSV.exists(), reason="chưa chạy prepare_dataset.py extract")
def test_real_data_end_to_end():
    fr = pd.read_csv(C.FRAMES_CSV)
    assert (fr.groupby("subject")["split"].nunique() == 1).all()
    ds = WindowDataset(fr["split"].iloc[0], fr, train=True)
    assert len(ds)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = [ds[i] for i in np.linspace(0, len(ds) - 1, 4).round().astype(int)]
    w = torch.stack([x["window"] for x in items]).to(dev)
    b = torch.stack([x["base"] for x in items]).to(dev)
    assert w.shape[1:] == (C.WINDOW, 3, S, S) and b.shape[1:] == (C.BASE_FRAMES, 3, S, S)
    m = DriverStateNet("resnet18", pretrained=False).to(dev).eval()
    m.set_num_clusters(4)
    with torch.no_grad():
        assert torch.isfinite(m(w, b)).all() and torch.isfinite(m.window_features(w, b)).all()
