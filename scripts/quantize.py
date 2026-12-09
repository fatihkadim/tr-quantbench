"""GPTQ/AWQ ile 4 bit nicemlenmiş bir kontrol noktası üretir (PROTOCOL §5, §6.2).

Kalibrasyon: `data/calibration/{calib}_seed{seed}.jsonl`. Her metin, modelin tokenizer'ıyla ve
değerlendirmedeki önek kuralıyla (D-007) kodlanır ve `seq_len` token'a kırpılır. Ayarlar
`configs/arms.yaml`'dan okunur. Kontrol noktası `--out` dizinine (git dışı), nicemleme kaydı
aynı dizindeki `quant_meta.json`'a yazılır.

Örnek:
    uv run python -m scripts.quantize --model qwen2.5-1.5b --arm gptq_w4 --calib tr --seed 0 \\
        --out /content/drive/MyDrive/tr-quantbench/quant/qwen2.5-1.5b__gptq_w4_tr_s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.eval.arms import arm_label
from src.eval.models import DTYPES
from src.eval.nll import encode
from src.utils.env_info import collect, file_sha256
from src.utils.io import read_jsonl, read_yaml
from src.utils.seed import set_seed

CONFIGS = [Path("configs/models.yaml"), Path("configs/arms.yaml"), Path("configs/eval.yaml")]


def quantize_config(arm_cfg: dict):
    from gptqmodel import QuantizeConfig

    # Diske boşaltma yalnızca belleği etkiler; 1–1.5B modelde gerekmez, G/Ç bağımlılığı yaratır.
    common = {"bits": arm_cfg["bits"], "group_size": arm_cfg["group_size"], "sym": arm_cfg["sym"],
              "offload_to_disk": False}
    if arm_cfg["method"] == "gptq":
        return QuantizeConfig(method="gptq", desc_act=arm_cfg["desc_act"],
                              act_group_aware=arm_cfg["act_group_aware"],
                              damp_percent=arm_cfg["damp_percent"],
                              true_sequential=arm_cfg["true_sequential"], **common)
    if arm_cfg["method"] == "awq":
        return QuantizeConfig(method="awq", format=arm_cfg["format"], **common)
    raise ValueError(f"Kalibrasyonlu yöntem değil: {arm_cfg['method']}")


EFFECTIVE_FIELDS = ("method", "format", "bits", "group_size", "sym", "desc_act", "act_group_aware",
                    "damp_percent", "damp_auto_increment", "true_sequential", "offload_to_disk")


def effective_config(qcfg, arm_cfg: dict) -> dict:
    """Kütüphanenin çözümlediği ayarlar; `arms.yaml` ile çelişen varsa hata verir."""
    eff = {k: getattr(qcfg, k) for k in EFFECTIVE_FIELDS if hasattr(qcfg, k)}
    eff = {k: (v.value if hasattr(v, "value") else v) for k, v in eff.items()}
    diff = {k: (arm_cfg[k], eff[k]) for k in arm_cfg if k in eff and str(arm_cfg[k]) != str(eff[k])}
    if diff:
        raise ValueError(f"Nicemleme ayarları arms.yaml ile uyuşmuyor (beklenen, çözülen): {diff}")
    return eff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["gptq_w4", "awq_w4"])
    ap.add_argument("--calib", required=True, choices=["en", "tr", "mix"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="ilk N kalibrasyon örneği (yalnızca duman testi)")
    args = ap.parse_args()

    from gptqmodel import BACKEND, GPTQModel
    from transformers import AutoTokenizer

    models_cfg, arms_cfg, eval_cfg = (read_yaml(p) for p in CONFIGS)
    model_cfg = models_cfg["models"][args.model]
    arm_cfg = arms_cfg["arms"][args.arm]
    cal = arms_cfg["calibration"]
    set_seed(args.seed)

    calib_path = Path(eval_cfg["paths"]["calibration_dir"]) / f"{args.calib}_seed{args.seed}.jsonl"
    rows = list(read_jsonl(calib_path))[: args.limit]
    kwargs = {"revision": model_cfg["revision"]}
    if not model_cfg.get("gated"):
        kwargs["token"] = False
    tok = AutoTokenizer.from_pretrained(model_cfg["hf_id"], **kwargs)
    ids = [x[: cal["seq_len"]] for x in encode(tok, [r["text"] for r in rows])]
    if min(len(x) for x in ids) < cal["seq_len"]:
        raise RuntimeError(f"{cal['seq_len']} token'dan kısa kalibrasyon örneği var")
    calibration = [{"input_ids": x, "attention_mask": [1] * len(x)} for x in ids]

    # GPTQModel `revision`'ı yapılandırma okumasına iletmiyor; sabit revizyonun yerel kopyası
    # verilerek nicemlenen ağırlıkların tam olarak `models.yaml`'daki revizyon olması sağlanır.
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(model_cfg["hf_id"], ignore_patterns=["original/*"],
                                  allow_patterns=["*.json", "*.safetensors", "*.txt"], **kwargs)
    dtype = DTYPES[arms_cfg["reference_dtype"]]
    qcfg = quantize_config(arm_cfg)
    effective = effective_config(qcfg, arm_cfg)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = GPTQModel.load(local_dir, qcfg, dtype=dtype)
    # Paketleme/doğrulama için değerlendirmedeki çekirdek kullanılır (derleme gerektirmez).
    model.quantize(calibration, batch_size=1, backend=BACKEND(arm_cfg["backend"]))
    quant_seconds = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))

    meta = {"model": args.model, "model_id": model_cfg["hf_id"], "model_rev": model_cfg["revision"],
            "arm": args.arm, "label": arm_label(args.arm, args.calib, args.seed),
            "calib": args.calib, "seed": args.seed, "arm_config": arm_cfg,
            "quantize_config": effective,
            "quantize_config_saved": {k: str(v) for k, v in qcfg.to_dict().items()},
            "calibration_file": calib_path.as_posix(), "calibration_ids": [r["id"] for r in rows],
            "n_samples": len(calibration), "seq_len": cal["seq_len"],
            "quant_seconds": round(quant_seconds, 1),
            "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "env": collect(config_paths=CONFIGS, data_paths=[calib_path])}
    (args.out / "quant_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(args.out), "label": meta["label"],
                      "seconds": meta["quant_seconds"], "max_vram_gb": meta["max_vram_gb"],
                      "calibration_sha256": file_sha256(calib_path)}, indent=2))


if __name__ == "__main__":
    main()
