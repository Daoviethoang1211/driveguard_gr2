"""Kiểm thử phần gom cụm trên dữ liệu giả.   python -m pytest -q test_engine.py"""
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

import config as C
import engine
from data import WindowDataset
from model import Encoder


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CROPS", tmp_path)
    rng, rows = np.random.default_rng(0), []
    for s in range(3):
        (tmp_path / f"v{s}").mkdir()
        for i in range(35):
            name = f"v{s}/{i:04d}.jpg"
            img = rng.integers(0, 255, (C.CROP_SIZE, C.CROP_SIZE, 3), dtype=np.uint8)
            (tmp_path / name).write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
            rows.append({"video_id": f"v{s}", "idx": i, "t": i / C.SAMPLE_FPS, "face": 1, "crop": name, "subject": f"s{s}",
                         "split": "train", "glasses": "noglasses", "video_label": "Normal", "ear": .3, "mar": .1,
                         "blink": .1, "jaw": .1, "yaw": 0., "pitch": 0.})
    return pd.DataFrame(rows)


def test_split_data_matches_window_dataset(tiny):
    a, b = engine.SplitData("train", tiny), WindowDataset("train", tiny)
    assert len(a) == len(b)
    w, base = a.batch(torch.tensor([1, 5]), device="cpu")
    for j, i in enumerate((1, 5)):
        assert torch.allclose(w[j], b[i]["window"]) and torch.allclose(base[j], b[i]["base"])


def test_cluster_features(tiny, monkeypatch):
    monkeypatch.setattr(engine, "DEVICE", "cpu")
    d = engine.SplitData("train", tiny)
    f = engine.cluster_features(Encoder("resnet18", pretrained=False).eval(), d)
    assert f.shape == (len(d), 512) and np.isfinite(f).all()


def test_person_norm_removes_identity():
    rng = np.random.default_rng(0)
    sub = np.repeat(["a", "b"], 50)
    x = rng.normal(size=(100, 4)) + (sub == "b")[:, None] * 30
    y = engine.person_norm(x, sub)
    assert abs(y[sub == "a"].mean(0) - y[sub == "b"].mean(0)).max() < 1e-6


def test_sweep_finds_true_k_and_align():
    rng = np.random.default_rng(0)
    c = np.array([[0, 0], [20, 0], [0, 20], [20, 20]])
    y = rng.integers(0, 4, 400)
    x = c[y] + rng.normal(size=(400, 2))
    meta = pd.DataFrame({"subject": "a", "glasses": "b", "video_label": "c"}, index=range(400))
    assert engine.suggest_k(engine.sweep_k(x, meta, range(2, 7))) == 4
    lab = engine.kmeans(x, 4).labels_
    assert (engine.align_to(y, lab, 4)[lab] == y).all()


def test_report_is_written(tiny, tmp_path):
    d = engine.SplitData("train", tiny)
    lab = np.arange(len(d)) % 3
    engine.write_report(d, lab, np.zeros(len(d)), tmp_path / "out", "x")
    assert (tmp_path / "out" / "cum_x.jpg").stat().st_size and (tmp_path / "out" / "cum_x.csv").exists()


def test_stale_crops_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DATA", tmp_path)
    with pytest.raises(SystemExit):
        engine.check_crop_info()
