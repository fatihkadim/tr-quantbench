"""Kalibrasyon setlerini üretir (PROTOCOL §6.2): `{tr,en,mix}_seed{n}.jsonl` ve VERSION.md.

Vikipedi parquet dosyaları `data/calibration/raw/` altına indirilir (git dışı). `--check-tokens`
onaylı modellerin tokenizer'larıyla her örneğin en az `seq_len` token olduğunu doğrular.
`--verify` hiçbir şey indirmeden mevcut setleri VERSION.md'deki hash'lerle karşılaştırır.

Örnek:
    uv run python -m scripts.prepare_calibration --check-tokens
    uv run python -m scripts.prepare_calibration --verify
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.data.calibration import download, make_mix, normalize, read_articles, sample
from src.utils.env_info import file_sha256
from src.utils.io import read_jsonl, read_yaml, write_jsonl

FLORES = [Path(f"data/flores/processed/devtest_{lang}.jsonl") for lang in ("tr", "en")]


def token_stats(sets: dict[str, list[dict]], seq_len: int) -> dict[str, dict]:
    from transformers import AutoTokenizer

    from src.eval.nll import encode

    models = read_yaml("configs/models.yaml")["models"]
    out = {}
    for name, m in models.items():
        if m["status"] != "approved":
            continue
        kw = {"revision": m["revision"]} | ({} if m.get("gated") else {"token": False})
        tok = AutoTokenizer.from_pretrained(m["hf_id"], **kw)
        lens = {k: [len(ids) for ids in encode(tok, [r["text"] for r in rows])]
                for k, rows in sets.items()}
        short = {k: sum(n < seq_len for n in v) for k, v in lens.items()}
        out[name] = {"min_tokens": {k: min(v) for k, v in lens.items()}, "below_seq_len": short}
        if any(short.values()):
            raise RuntimeError(f"{name}: {seq_len} token'dan kısa örnekler var: {short}")
    return out


def verify(out_dir: Path) -> None:
    pattern = re.compile(r"^\| `(\w+\.jsonl)` .*`([0-9a-f]{64})` \|$")
    found = [m.groups() for line in (out_dir / "VERSION.md").read_text("utf-8").splitlines()
             if (m := pattern.match(line))]
    if not found:
        raise RuntimeError("VERSION.md'de set hash'i bulunamadı")
    bad = [name for name, h in found if file_sha256(out_dir / name) != h]
    for name, _ in found:
        print(f"{'HASH UYUŞMUYOR' if name in bad else 'TAMAM'}  {name}")
    if bad:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-tokens", action="store_true")
    ap.add_argument("--verify", action="store_true", help="yalnızca hash denetimi")
    args = ap.parse_args()

    cal = read_yaml("configs/arms.yaml")["calibration"]
    out_dir = Path(read_yaml("configs/eval.yaml")["paths"]["calibration_dir"])
    if args.verify:
        verify(out_dir)
        return
    raw_dir = out_dir / "raw"
    flores_norm = [t for p in FLORES for t in (normalize(r["text"]) for r in read_jsonl(p))
                   if len(t) >= cal["min_overlap_chars"]]

    sets, stats, parquet = {}, {}, {}
    for lang in ("tr", "en"):
        paths = download(cal["source"], lang, raw_dir)
        parquet.update({p.resolve().relative_to(raw_dir.resolve()).as_posix(): file_sha256(p)
                        for p in paths})
        articles = read_articles(paths)
        for seed in cal["seeds"]:
            rows, st = sample(articles, lang, seed, cal["n_samples"], cal["min_paragraph_chars"],
                              cal["min_sample_chars"], flores_norm)
            sets[f"{lang}_seed{seed}"] = rows
            stats[f"{lang}_seed{seed}"] = {**st, "n_articles": len(articles)}
        del articles
    for seed in cal["seeds"]:
        sets[f"mix_seed{seed}"] = make_mix(sets[f"tr_seed{seed}"], sets[f"en_seed{seed}"], seed)

    for name, rows in sets.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)
    tok = token_stats(sets, cal["seq_len"]) if args.check_tokens else None

    src = cal["source"]
    lines = ["# Kalibrasyon setleri sürüm notu", "",
             "- Üretim: `uv run python -m scripts.prepare_calibration --check-tokens`",
             (f"- Kaynak: [`{src['repo']}`](https://huggingface.co/datasets/{src['repo']}) "
              f"revizyon `{src['revision']}` (Vikipedi 2023-11-01 dökümü; CC BY-SA 3.0 + GFDL)"),
             (f"- Örnek: {cal['n_samples']} parça/set, en az {cal['min_sample_chars']} karakter, "
              f"paragraf eşiği {cal['min_paragraph_chars']} karakter; tohumlar {cal['seeds']}"),
             (f"- FLORES örtüşme kontrolü: {len(flores_norm)} normalleştirilmiş devtest cümlesi "
              f"(TR+EN, >= {cal['min_overlap_chars']} karakter) parçalarda aranır; "
              "geçen parça elenir"),
             "", "## Kaynak dosyalar (git dışı, `raw/`)", "", "| Dosya | SHA-256 |", "|---|---|"]
    lines += [f"| `{k}` | `{v}` |" for k, v in parquet.items()]
    lines += ["", "## Setler", "",
              ("| Set | Örnek | Taranan makale | Kısa (atlandı) | FLORES örtüşmesi (atlandı) "
               "| SHA-256 |"), "|---|---|---|---|---|---|"]
    for name, rows in sets.items():
        st = stats.get(name)
        cells = (f"{st['articles_seen']} | {st['too_short']} | {st['flores_overlap']}" if st
                 else "— | — | —")
        lines.append(f"| `{name}.jsonl` | {len(rows)} | {cells} | "
                     f"`{file_sha256(out_dir / f'{name}.jsonl')}` |")
    if tok:
        lines += ["", f"## Token sayıları (önek dahil; kırpma {cal['seq_len']})", "",
                  "| Model | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
        for m, t in tok.items():
            lines.append(f"| {m} (en az) | " + " | ".join(str(t["min_tokens"][k]) for k in sets)
                         + " |")
    (out_dir / "VERSION.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
