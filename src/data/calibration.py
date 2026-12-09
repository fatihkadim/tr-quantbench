"""Kalibrasyon örnekleri (PROTOCOL §6.2): Vikipedi'den tohuma göre seçilen metin parçaları.

Her örnek tek bir makaleden, rastgele bir paragraftan başlayan ardışık düzyazı paragraflarıdır
(en az `min_sample_chars` karakter). Aynı metin parçaları tüm modellerde kullanılır; 512 token'a
kırpma nicemleme sırasında her modelin kendi tokenizer'ıyla yapılır.

FLORES devtest ile örtüşme: normalleştirilmiş metinde (NFKC, küçük harf, yalnızca harf/rakam)
herhangi bir FLORES cümlesi (TR veya EN) geçen parça elenir.

`mix` seti, aynı tohumun `tr` ve `en` setlerinin ilk yarılarından dönüşümlü olarak oluşur.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LANG_SEED_OFFSET = {"tr": 0, "en": 1}


def normalize(text: str) -> str:
    """NFKC + küçük harf; harfle birleşemeyen artık işaretler (ör. "İ".casefold() sonrası kalan
    nokta) atılır, ü/ö/ç gibi birleşik harfler korunur; kalan harf/rakam dışı karakterler boşluk
    olur. Türkçe'ye özgü I/ı eşlemesi yapılmaz; iki taraf aynı kuralla normalleştirildiği için
    örtüşme kontrolünü etkilemez."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text).casefold())
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def download(source: dict, lang: str, raw_dir: Path) -> list[Path]:
    """Sabit revizyondaki parquet dosyalarını indirir (hash'ler VERSION.md'ye yazılır)."""
    from huggingface_hub import hf_hub_download

    return [Path(hf_hub_download(source["repo"], name, repo_type="dataset",
                                 revision=source["revision"], local_dir=raw_dir, token=False))
            for name in source["files"][lang]]


def read_articles(paths: Iterable[Path]) -> list[dict]:
    rows = []
    for p in paths:
        rows.extend(pq.read_table(p, columns=["id", "url", "title", "text"]).to_pylist())
    return rows


def article_chunk(text: str, rng: np.random.Generator, min_par: int,
                  min_chars: int) -> tuple[int, int, str] | None:
    """Rastgele bir paragraftan başlayıp `min_chars`'a ulaşana dek ardışık paragraflar."""
    pars = [p.strip() for p in text.split("\n")]
    pars = [p for p in pars if len(p) >= min_par]
    # Başlangıç olarak yalnızca kalan metni yeterince uzun olan paragraflar seçilebilir.
    remaining = np.cumsum([len(p) for p in pars][::-1])[::-1] if pars else np.array([])
    starts = [i for i, r in enumerate(remaining) if r >= min_chars]
    if not starts:
        return None
    start = starts[int(rng.integers(len(starts)))]
    out, n = [], 0
    for p in pars[start:]:
        out.append(p)
        n += len(p)
        if n >= min_chars:
            break
    return start, len(out), "\n\n".join(out)


def sample(articles: list[dict], lang: str, seed: int, n: int, min_par: int, min_chars: int,
           flores_norm: list[str]) -> tuple[list[dict], dict]:
    """Tohuma göre `n` örnek; FLORES ile örtüşen parçalar elenip yerine yenisi alınır."""
    rng = np.random.default_rng([seed, LANG_SEED_OFFSET[lang]])
    order = rng.permutation(len(articles))
    out, stats = [], {"articles_seen": 0, "too_short": 0, "flores_overlap": 0}
    for idx in order:
        if len(out) == n:
            break
        stats["articles_seen"] += 1
        a = articles[int(idx)]
        chunk = article_chunk(a["text"], rng, min_par, min_chars)
        if chunk is None:
            stats["too_short"] += 1
            continue
        start, n_pars, text = chunk
        norm = normalize(text)
        if any(f in norm for f in flores_norm):
            stats["flores_overlap"] += 1
            continue
        out.append({"id": f"cal_{lang}_s{seed}_{len(out):03d}", "lang": lang, "seed": seed,
                    "wiki_id": a["id"], "title": a["title"], "url": a["url"],
                    "para_start": start, "n_paras": n_pars, "n_chars": len(text),
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text": text})
    if len(out) < n:
        raise RuntimeError(f"{lang} tohum {seed}: yalnızca {len(out)}/{n} örnek bulunabildi")
    return out, stats


def make_mix(tr: list[dict], en: list[dict], seed: int) -> list[dict]:
    """`tr` ve `en` setlerinin ilk yarılarından dönüşümlü %50/%50 set."""
    half = len(tr) // 2
    out = []
    for i in range(half):
        for src in (tr[i], en[i]):
            out.append({**src, "id": f"cal_mix_s{seed}_{len(out):03d}", "source_id": src["id"]})
    return out
