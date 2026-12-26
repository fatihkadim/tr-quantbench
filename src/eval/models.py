"""Model ve tokenizer yükleme (configs/models.yaml + configs/arms.yaml).

Desteklenen kollar: `fp16` ve `fp16_colab` (referans, `reference_dtype`), bitsandbytes kolları
(`bnb_int8`, `bnb_nf4`) ve önceden nicemlenmiş GPTQ/AWQ kontrol noktaları (`gptq_w4`, `awq_w4`;
`scripts/quantize.py` çıktısı). Tüm kollarda nicemlenmeyen katmanlar (gömme, normalizasyon,
lm_head) referans veri tipinde kalır (DECISIONS.md D-014). GPTQ/AWQ kontrol noktaları GPTQModel ile,
`arms.yaml`'daki `backend` çekirdeğiyle ve referans veri tipinde yüklenir; açılan ağırlıklar
bellekte tutulur (`cache_weights`, D-021).
"""

from __future__ import annotations

from functools import partial

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
ATTENTION = "sdpa"  # transformers varsayılanı


def bnb_config(arm_cfg: dict) -> BitsAndBytesConfig:
    """`configs/arms.yaml` içindeki bir bitsandbytes kolundan nicemleme yapılandırması."""
    if arm_cfg["bits"] == 8:
        return BitsAndBytesConfig(load_in_8bit=True,
                                  llm_int8_threshold=arm_cfg["llm_int8_threshold"])
    if arm_cfg["bits"] == 4:
        return BitsAndBytesConfig(load_in_4bit=True,
                                  bnb_4bit_quant_type=arm_cfg["quant_type"],
                                  bnb_4bit_use_double_quant=arm_cfg["double_quant"],
                                  bnb_4bit_compute_dtype=DTYPES[arm_cfg["compute_dtype"]])
    raise ValueError(f"Desteklenmeyen bit sayısı: {arm_cfg['bits']}")


def load(model_cfg: dict, arm: str, arms_cfg: dict, device: str = "cuda",
         quant_dir: str | None = None, weight_cache: bool = True):
    """Bir modeli verilen kolda yükler; GPTQ/AWQ kollarında `quant_dir` kontrol noktasıdır.

    `weight_cache=False` yalnızca önbelleğin sonucu değiştirmediğini denetlemek içindir.
    """
    arm_cfg = arms_cfg["arms"][arm]
    dtype = DTYPES[arms_cfg["reference_dtype"]]
    kwargs = {"revision": model_cfg["revision"]}
    if not model_cfg.get("gated"):
        kwargs["token"] = False  # açık modellerde kayıtlı (olası geçersiz) token'ı gönderme
    tok = AutoTokenizer.from_pretrained(model_cfg["hf_id"], **kwargs)

    if arm_cfg["method"] == "none":
        model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], dtype=dtype, **kwargs)
        model.to(device)
    elif arm_cfg["method"] == "bitsandbytes":
        # Nicemlenmiş ağırlıklar yükleme sırasında GPU'ya yerleşir; sonradan .to() yapılamaz.
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["hf_id"], dtype=dtype, quantization_config=bnb_config(arm_cfg),
            device_map={"": device}, **kwargs)
    elif arm_cfg["method"] in ("gptq", "awq"):
        if quant_dir is None:
            raise ValueError(f"'{arm}' kolu için nicemlenmiş model dizini (quant_dir) gerekli")
        from gptqmodel import BACKEND, GPTQModel

        # Tokenizer yukarıda özgün revizyondan alındı; tokenizasyon referansla aynı kalır.
        model = GPTQModel.load(quant_dir, backend=BACKEND(arm_cfg["backend"]), device=device,
                               dtype=dtype).model
        if weight_cache:
            cache_weights(model)
    else:
        raise NotImplementedError(f"'{arm}' kolu ({arm_cfg['method']}) yerelde uygulanmadı")
    model.eval()
    check_attention(model)
    return model, tok


def cache_weights(model) -> int:
    """GPTQ/AWQ katmanlarının açılmış ağırlıklarını bellekte tutar; katman sayısını döndürür.

    GPTQModel'in PyTorch çekirdekleri 4 bitlik ağırlıkları her ileri geçişte yeniden açar.
    Ağırlıklar değişmediği için bir kez açmak sonucu değiştirmez, yalnızca hızlandırır
    (DECISIONS.md D-021).
    """
    n = 0
    for mod in model.modules():
        kind = type(mod).__name__
        if kind == "TorchLinear":  # GPTQ: kütüphanenin kendi önbelleği
            mod.enable_weight_cache()
        elif kind == "AwqTorchLinear":  # AWQ: kütüphanede önbellek yok
            mod.forward = partial(_awq_cached_forward, mod, _awq_weight(mod))
        else:
            continue
        n += 1
    if n == 0:
        raise RuntimeError("Önbelleğe alınacak GPTQ/AWQ katmanı bulunamadı")
    return n


def _awq_weight(mod) -> torch.Tensor:
    """`AwqTorchLinear.forward`'ın her çağrıda açtığı ağırlık (aynı kütüphane fonksiyonuyla)."""
    from gptqmodel.quantization.awq.utils.packing_utils import dequantize_gemm

    if mod.adapter:
        raise NotImplementedError("Önbellek, adaptörlü AWQ katmanını desteklemiyor")
    return dequantize_gemm(qweight=mod.qweight, qzeros=mod.qzeros, scales=mod.scales,
                           bits=mod.bits, group_size=mod.group_size).contiguous()


def _awq_cached_forward(mod, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`AwqTorchLinear.forward`'ın hazır ağırlıkla yapılan aynı hesabı."""
    if x.dtype != weight.dtype:
        raise TypeError(f"Girdi {x.dtype}, ağırlık {weight.dtype}")
    out = torch.matmul(x.reshape(-1, x.shape[-1]).contiguous(), weight)
    if mod.bias is not None:
        out = out + mod.bias
    return out.reshape(x.shape[:-1] + (mod.out_features,))


def check_attention(model) -> None:
    """Tüm kollar aynı dikkat çekirdeğini kullanmalı: GPTQModel, `flash_attn` kuruluysa
    kendiliğinden ona geçer ve BF16'daki sayısal fark nicemleme etkisine karışırdı."""
    impl = model.config._attn_implementation
    if impl != ATTENTION:
        raise RuntimeError(f"Dikkat çekirdeği '{impl}', beklenen '{ATTENTION}'")


def runtime_summary(model) -> dict:
    """Kollar arasında aynı olması gereken çalışma ayarları (`.meta.json` için)."""
    rotary = [b.dtype for n, b in model.named_buffers() if n.endswith("rotary_emb.inv_freq")]
    return {"attention": model.config._attn_implementation,
            "rotary_dtype": sorted({str(d) for d in rotary})}


def quantization_summary(model) -> dict:
    """Nicemlenmiş ve nicemlenmemiş doğrusal katman sayıları (kaydı doğrulamak için)."""
    import bitsandbytes as bnb

    counts = {"linear8bit": 0, "linear4bit": 0, "linear_unquantized": []}
    for name, mod in model.named_modules():
        if isinstance(mod, bnb.nn.Linear8bitLt):
            counts["linear8bit"] += 1
        elif isinstance(mod, bnb.nn.Linear4bit):
            counts["linear4bit"] += 1
        elif isinstance(mod, torch.nn.Linear):
            counts["linear_unquantized"].append(name)
    return counts


def linear_summary(model) -> dict:
    """Doğrusal katmanların sınıflarına göre sayısı (GPTQ/AWQ kayıtları için)."""
    from collections import Counter

    classes = Counter(type(m).__name__ for m in model.modules() if "Linear" in type(m).__name__)
    unquantized = [n for n, m in model.named_modules() if type(m) is torch.nn.Linear]
    return {"linear_classes": dict(classes), "linear_unquantized": unquantized,
            "n_linear_unquantized": len(unquantized)}
