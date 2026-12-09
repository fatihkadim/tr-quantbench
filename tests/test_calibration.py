"""Kalibrasyon örnekleme (PROTOCOL §6.2) ve kol adlandırma (PROTOCOL §5)."""

import numpy as np
import pytest

from scripts.summarize import seed_summary
from src.data.calibration import article_chunk, make_mix, normalize, sample
from src.eval.arms import arm_label, parse_arm_label, reference_arm

ARMS = {"fp16": {}, "fp16_colab": {}, "bnb_nf4": {},
        "gptq_w4": {"calibrated": True, "reference": "fp16_colab"}}


def article(i: int, n_pars: int = 6, par_len: int = 250) -> dict:
    pars = [f"Makale {i} paragraf {j}. " + "x" * par_len for j in range(n_pars)]
    return {"id": str(i), "title": f"M{i}", "url": f"u{i}", "text": "\n".join(pars)}


def test_normalize():
    # İ→i ve I→i (Türkçe I/ı eşlemesi yok); ü gibi birleşik harfler korunur.
    assert normalize("  Dün KİTAPLARIMIZDA, “alıntı”!\n") == "dün kitaplarimizda alıntı"
    assert normalize("İstanbul") == normalize("i̇stanbul")


def test_article_chunk_min_chars_and_short_paragraphs():
    rng = np.random.default_rng(0)
    text = "Başlık\n" + "\n".join("p" * 300 for _ in range(5))
    _, n_pars, chunk = article_chunk(text, rng, min_par=200, min_chars=900)
    assert n_pars == 3
    assert "Başlık" not in chunk
    assert len(chunk.replace("\n\n", "")) >= 900
    assert article_chunk("kısa\n" + "p" * 300, rng, min_par=200, min_chars=900) is None


def test_sample_deterministic_and_rejects_flores_overlap():
    arts = [article(i) for i in range(11)]  # 10 örnek için 11 makalenin hepsi taranır
    flores = [normalize("Makale 7 paragraf")]  # bu makalenin her parçası FLORES'le örtüşür
    a, st = sample(arts, "tr", 0, 10, 200, 600, flores)
    assert st["flores_overlap"] == 1
    b, _ = sample(arts, "tr", 0, 10, 200, 600, flores)
    assert a == b
    assert len(a) == 10 and all(r["wiki_id"] != "7" for r in a)
    c, _ = sample(arts, "tr", 1, 10, 200, 600, flores)
    assert [r["wiki_id"] for r in c] != [r["wiki_id"] for r in a]
    with pytest.raises(RuntimeError):
        sample(arts[:3], "tr", 0, 10, 200, 600, [])


def test_make_mix_alternates_first_halves():
    tr = [{"id": f"tr{i}", "lang": "tr"} for i in range(4)]
    en = [{"id": f"en{i}", "lang": "en"} for i in range(4)]
    mix = make_mix(tr, en, seed=0)
    assert [r["source_id"] for r in mix] == ["tr0", "en0", "tr1", "en1"]
    assert [r["id"] for r in mix] == [f"cal_mix_s0_{i:03d}" for i in range(4)]


def test_arm_labels():
    assert arm_label("bnb_nf4") == "bnb_nf4"
    assert arm_label("gptq_w4", "mix", 2) == "gptq_w4_mix_s2"
    assert parse_arm_label("gptq_w4_mix_s2", ARMS) == ("gptq_w4", "mix", 2)
    assert parse_arm_label("fp16_colab", ARMS) == ("fp16_colab", None, None)
    assert reference_arm("gptq_w4_tr_s0", ARMS) == "fp16_colab"
    assert reference_arm("bnb_nf4", ARMS) == "fp16"
    with pytest.raises(ValueError):
        parse_arm_label("bilinmeyen_tr_s0", ARMS)


def test_seed_summary():
    def row(arm, v):
        return {"model": "m", "arm": arm, "task": "tr_pairs", "subset": "all",
                "acc": {"value": 0.9}, "dacc": {"value": v}}
    rows = [row("gptq_w4_tr_s0", 0.01), row("gptq_w4_tr_s1", 0.03), row("bnb_nf4", 0.5)]
    (s,) = seed_summary(rows, "pairs", ARMS)
    assert (s["arm"], s["calib"], s["seeds"]) == ("gptq_w4", "tr", [0, 1])
    assert s["dacc"]["mean"] == pytest.approx(0.02)
    assert s["dacc"]["sd"] == pytest.approx(np.std([0.01, 0.03], ddof=1))
