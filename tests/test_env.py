import shutil
import subprocess
from pathlib import Path

from src.utils.env_info import collect, file_sha256, git_state
from src.utils.io import read_jsonl, read_yaml, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load():
    for name in ("models", "arms", "eval"):
        assert isinstance(read_yaml(ROOT / "configs" / f"{name}.yaml"), dict)


def test_env_info_collects_packages():
    info = collect()
    assert info["packages"]["torch"] is not None
    assert "cuda_available" in info["gpu"]


def test_jsonl_roundtrip(tmp_path):
    rows = [{"id": "tr_000001", "good": "Dün kitapları gördüm."}, {"id": "x", "n": 3}]
    p = tmp_path / "a.jsonl"
    assert write_jsonl(p, rows) == 2
    assert list(read_jsonl(p)) == rows
    assert len(file_sha256(p)) == 64


def test_git_state_ignores_results(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "raw" / "a.jsonl").write_text("{}\n")
    (tmp_path / "kod.py").write_text("x = 1\n")
    git("init")
    git("add", ".")
    git("commit", "-m", "ilk")
    monkeypatch.chdir(tmp_path)
    assert git_state()["dirty"] is False
    shutil.rmtree(tmp_path / "results" / "raw")  # Colab: klasörün yerini Drive bağlantısı alır
    assert git_state()["dirty"] is False
    (tmp_path / "kod.py").write_text("x = 2\n")
    assert git_state()["dirty"] is True
