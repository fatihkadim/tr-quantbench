"""Onaylı modeller × kollar × görevler için `scripts.run_eval`'i sırayla çalıştırır.

Güncel sonuçlar atlanır; böylece yarıda kalan bir çalıştırma kaldığı yerden sürdürülebilir. Bir
sonuç, veri dosyaları ve `models.yaml`/`eval.yaml` hash'leri ile kolun `arms.yaml`'daki ayarları
(ve kalibrasyonlu kollarda kalibrasyon dosyası) değişmediyse güncel sayılır; `arms.yaml`'a başka
kolların eklenmesi mevcut sonuçları eskitmez.

Kalibrasyonlu kollar (`gptq_w4`, `awq_w4`) her kalibrasyon dili × tohum için önce
`scripts.quantize` ile `--quant-root` altına nicemlenir, sonra tüm görevlerde değerlendirilir;
`--keep-quant` verilmezse kontrol noktası iş bitince silinir. Kalibrasyonsuz kollarda görevler
dış döngüdedir (hızlı FLORES önce biter).

Örnek:
    uv run python -m scripts.run_all
    uv run python -m scripts.run_all --tasks flores_bpb --suffix __rerun
    uv run python -m scripts.run_all --arms fp16_colab gptq_w4 awq_w4 --quant-root /content/quant
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.eval.arms import arm_label
from src.utils.env_info import file_sha256
from src.utils.io import read_yaml

TASKS = ["flores_bpb", "tr_pairs", "en_pairs"]
WHOLE_FILE_CONFIGS = ("configs/models.yaml", "configs/eval.yaml")


def hashes_match(hashes: dict[str, str]) -> bool:
    return all(Path(p).exists() and file_sha256(p) == h for p, h in hashes.items())


def is_fresh(meta_path: Path, arms_yaml: dict, arm: str) -> bool:
    """Sonuç, şimdiki veri, yapılandırma ve kol ayarlarıyla mı üretilmiş?"""
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    env = meta["env"]
    configs = {p: h for p, h in env["config_sha256"].items() if p in WHOLE_FILE_CONFIGS}
    quant_meta = (meta.get("quantization") or {}).get("quant_meta")
    calib = quant_meta["env"]["data_sha256"] if quant_meta else {}
    return (hashes_match({**configs, **env["data_sha256"], **calib})
            and meta.get("arm_config") == arms_yaml["arms"][arm]
            and meta.get("reference_dtype") == arms_yaml["reference_dtype"])


def run(cmd: list[str], name: str) -> bool:
    print(f"BAŞLA {time.strftime('%H:%M:%S')} {name}", flush=True)
    t0 = time.time()
    rc = subprocess.call([sys.executable, "-m", *cmd])
    status = "BİTTİ" if rc == 0 else f"HATA (çıkış {rc})"
    print(f"{status} {time.strftime('%H:%M:%S')} {name} ({(time.time() - t0) / 60:.1f} dk)",
          flush=True)
    return rc == 0


def main() -> None:
    models_cfg = read_yaml("configs/models.yaml")["models"]
    arms_yaml = read_yaml("configs/arms.yaml")
    arms_cfg, cal = arms_yaml["arms"], arms_yaml["calibration"]
    raw_dir = Path(read_yaml("configs/eval.yaml")["paths"]["results_raw"])
    approved = [m for m, c in models_cfg.items() if c["status"] == "approved"]
    local = [a for a, c in arms_cfg.items() if c["where"] in ("local", "local_or_colab")]

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=approved)
    ap.add_argument("--arms", nargs="+", default=local)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--calibs", nargs="+", default=cal["langs"])
    ap.add_argument("--seeds", nargs="+", type=int, default=cal["seeds"])
    ap.add_argument("--quant-root", type=Path, help="kalibrasyonlu kolların kontrol noktaları")
    ap.add_argument("--keep-quant", action="store_true", help="kontrol noktalarını silme")
    ap.add_argument("--suffix", default="", help="çıktı adına ek (ör. '__rerun')")
    ap.add_argument("--force", action="store_true", help="güncel sonuçları da yeniden üret")
    args = ap.parse_args()

    plain = [a for a in args.arms if not arms_cfg[a].get("calibrated")]
    calibrated = [a for a in args.arms if arms_cfg[a].get("calibrated")]
    if calibrated and args.quant_root is None:
        ap.error("kalibrasyonlu kollar için --quant-root gerekli")

    failed = []

    def evaluate(model: str, arm: str, task: str, extra: list[str], label: str) -> None:
        name = f"{model}__{label}__{task}{args.suffix}"
        if not args.force and is_fresh(raw_dir / f"{name}.meta.json", arms_yaml, arm):
            print(f"ATLA  {name} (güncel)", flush=True)
            return
        if not run(["scripts.run_eval", "--model", model, "--arm", arm, "--task", task,
                     "--out-suffix", args.suffix, *extra], name):
            failed.append(name)

    for task in args.tasks:
        for model in args.models:
            for arm in plain:
                evaluate(model, arm, task, [], arm)

    for model in args.models:
        for arm in calibrated:
            for calib in args.calibs:
                for seed in args.seeds:
                    label = arm_label(arm, calib, seed)
                    names = [f"{model}__{label}__{t}{args.suffix}" for t in args.tasks]
                    if not args.force and all(is_fresh(raw_dir / f"{n}.meta.json", arms_yaml, arm)
                                              for n in names):
                        print(f"ATLA  {model}__{label} (tüm görevler güncel)", flush=True)
                        continue
                    qdir = args.quant_root / f"{model}__{label}"
                    quantize = ["scripts.quantize", "--model", model, "--arm", arm, "--calib",
                                calib, "--seed", str(seed), "--out", str(qdir)]
                    if (not (qdir / "quant_meta.json").exists()
                            and not run(quantize, f"{model}__{label} (nicemleme)")):
                        failed.append(f"{model}__{label} (nicemleme)")
                        continue
                    extra = ["--calib", calib, "--seed", str(seed), "--quant-dir", str(qdir)]
                    for task in args.tasks:
                        evaluate(model, arm, task, extra, label)
                    if not args.keep_quant:
                        shutil.rmtree(qdir, ignore_errors=True)

    if failed:
        print("Başarısız çalıştırmalar:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
