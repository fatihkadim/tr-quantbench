# Veri ve model lisansları

## Veri

| Kaynak | Kullanım | Lisans | Doğrulama tarihi | Atıf |
|---|---|---|---|---|
| FLORES-200 devtest | Paralel test seti | CC-BY-SA 4.0 ([facebookresearch/flores](https://github.com/facebookresearch/flores) README, "Licenses") | 2026-10-08 | NLLB Team ve ark. (2022), *No Language Left Behind: Scaling Human-Centered Machine Translation*, arXiv:2207.04672 |
| Vikipedi (TR/EN), [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) 2023-11-01 dökümü | GPTQ/AWQ kalibrasyonu; seçilen parçalar `data/calibration/` altında, makale başlığı ve URL'siyle | CC BY-SA 3.0 + GFDL (veri seti kartı). `data/calibration/*.jsonl` bu lisansla paylaşılır (kodun MIT lisansı bu dosyaları kapsamaz) | 2026-10-17 | Wikimedia Foundation, Vikipedi katkıcıları |
| BLiMP (6 özne-fiil uyumu alt kümesi) | İngilizce kontrol seti | CC-BY 4.0 ([alexwarstadt/blimp](https://github.com/alexwarstadt/blimp) README, "License") | 2026-10-11 | Warstadt ve ark. (2020), *BLiMP: The Benchmark of Linguistic Minimal Pairs for English*, TACL 8 |
| TR-QuantBench minimal çiftleri | Morfoloji probları | MIT | | Bu çalışma |

## Modeller

| Model | Lisans | Erişim | Doğrulama tarihi | Çalışmada |
|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | Apache-2.0 | açık | 2026-10-08 | kullanılıyor |
| Qwen/Qwen2.5-3B | Qwen Research License | açık | 2026-10-08 | aday, seçilmedi |
| google/gemma-2-2b | Gemma Terms of Use | onay gerekli | 2026-10-08 | aday, seçilmedi |
| meta-llama/Llama-3.2-1B / 3B | Llama 3.2 Community License | onay gerekli | 2026-10-08 | 1B kullanılıyor; 3B aday, seçilmedi |
