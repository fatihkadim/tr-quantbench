"""Kol adları (PROTOCOL §5): kalibrasyonlu kollar `{kol}_{kalibrasyon}_s{tohum}` biçiminde.

Örnek: `gptq_w4_tr_s0` = `gptq_w4` kolu, Türkçe kalibrasyon, tohum 0. Her kol, `arms.yaml`'daki
`reference` alanıyla (varsayılan `fp16`) aynı modelin referans koluyla karşılaştırılır.
"""

from __future__ import annotations

DEFAULT_REFERENCE = "fp16"


def arm_label(arm: str, calib: str | None = None, seed: int | None = None) -> str:
    return arm if calib is None else f"{arm}_{calib}_s{seed}"


def parse_arm_label(label: str, arms: dict) -> tuple[str, str | None, int | None]:
    """Etiketten (kol, kalibrasyon, tohum)."""
    if label in arms:
        return label, None, None
    base, calib, seed = label.rsplit("_", 2)
    if base not in arms or not seed.startswith("s"):
        raise ValueError(f"Tanınmayan kol etiketi: {label}")
    return base, calib, int(seed[1:])


def reference_arm(label: str, arms: dict) -> str:
    base, _, _ = parse_arm_label(label, arms)
    return arms[base].get("reference", DEFAULT_REFERENCE)
