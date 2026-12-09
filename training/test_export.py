"""Kiểm thử phần export cho web: gán ý nghĩa cụm và đổi phiên bản cache.   python -m pytest -q test_export.py"""
import pandas as pd

import export


def test_cluster_roles_finds_mouth_normal_and_head(tmp_path):
    pd.DataFrame({"cum": [0, 1, 2, 3], "ti_le_%": [20, 42, 31, 7], "d_mar": [0.02, -0.01, 0.02, 0.45],
                  "d_yaw": [8.6, 2.0, -6.4, 3.0], "d_pitch": [0, -1, 1.5, -5], "Yawning": [.2, .2, .1, .7]}
                 ).to_csv(tmp_path / "cum_model_train.csv", index=False, encoding="utf-8-sig")
    roles = {c["id"]: c for c in export.cluster_roles(tmp_path)}
    assert roles[3]["role"] == "mouth" and roles[1]["role"] == "normal"
    assert roles[0]["role"] == roles[2]["role"] == "head"
    assert roles[0]["label"] == "Đầu lệch +9°" and roles[2]["label"] == "Đầu lệch -6°"


def test_no_mouth_cluster_when_mar_barely_changes(tmp_path):
    pd.DataFrame({"cum": [0, 1], "ti_le_%": [50, 50], "d_mar": [0.01, 0.02], "d_yaw": [5, 0.5], "d_pitch": [0, 0]}
                 ).to_csv(tmp_path / "cum_model_train.csv", index=False, encoding="utf-8-sig")
    assert [c["role"] for c in export.cluster_roles(tmp_path)] == ["head", "normal"]


def test_bump_sw(tmp_path, monkeypatch):
    sw = tmp_path / "sw.js"
    sw.write_text("const VERSION = 'dg-v7';\n", encoding="utf-8")
    monkeypatch.setattr(export, "SW", sw)
    export.bump_sw()
    assert "dg-v8" in sw.read_text(encoding="utf-8")
