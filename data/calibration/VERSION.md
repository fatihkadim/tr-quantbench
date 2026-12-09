# Kalibrasyon setleri sürüm notu

- Üretim: `uv run python -m scripts.prepare_calibration --check-tokens`
- Kaynak: [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) revizyon `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` (Vikipedi 2023-11-01 dökümü; CC BY-SA 3.0 + GFDL)
- Örnek: 128 parça/set, en az 3000 karakter, paragraf eşiği 200 karakter; tohumlar [0, 1, 2]
- FLORES örtüşme kontrolü: 2024 normalleştirilmiş devtest cümlesi (TR+EN, >= 30 karakter) parçalarda aranır; geçen parça elenir

## Kaynak dosyalar (git dışı, `raw/`)

| Dosya | SHA-256 |
|---|---|
| `20231101.tr/train-00000-of-00002.parquet` | `6994014607c0920f049ff62c3ea03bfaa218848fa31fa331b6ad1e17ef8f393a` |
| `20231101.tr/train-00001-of-00002.parquet` | `252310d22e2a6e08cf43fe0da1e4f2761e1e5437451326888b43d1c6798db73e` |
| `20231101.en/train-00000-of-00041.parquet` | `382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677` |

## Setler

| Set | Örnek | Taranan makale | Kısa (atlandı) | FLORES örtüşmesi (atlandı) | SHA-256 |
|---|---|---|---|---|---|
| `tr_seed0.jsonl` | 128 | 1907 | 1779 | 0 | `aff1a2320dbdff6f53b65b7d80906d4b834957584ab39ebb5bd5222aec1fb60a` |
| `tr_seed1.jsonl` | 128 | 1616 | 1488 | 0 | `7a0978500a94e1ee7905ca1ee74c600f9c48127174ff20b3b7aad8ecee230dbd` |
| `tr_seed2.jsonl` | 128 | 1705 | 1577 | 0 | `a62ba9c27c944fe738ec6554a1edb8668947b924a5cd5f36aafbf46738bdbe34` |
| `en_seed0.jsonl` | 128 | 490 | 362 | 0 | `37ce385bc686a5875fec979f693a08eb63e421930e7c8d651808c325da240a74` |
| `en_seed1.jsonl` | 128 | 441 | 313 | 0 | `81896b21a018bc331f3dd75a7d494fe1f3d47af20980df9bc2ddf8c3ab5790cd` |
| `en_seed2.jsonl` | 128 | 427 | 299 | 0 | `88b62c8cc6b934bbef13e174127c403a4e61bc68feccccc4d3b63d167241c025` |
| `mix_seed0.jsonl` | 128 | — | — | — | `d684dbe102cbe49d6831eb9d5659623696b04b3159c188081367f2f6b5c9efcd` |
| `mix_seed1.jsonl` | 128 | — | — | — | `c11b301975b8a92818693ee58e7f8b65d15d613cc93da5c75c738266d18f2145` |
| `mix_seed2.jsonl` | 128 | — | — | — | `bfd213d2024608872455f6ce1e39d8996f0125467924cddcc0329e59cb573783` |

## Token sayıları (önek dahil; kırpma 512)

| Model | tr_seed0 | tr_seed1 | tr_seed2 | en_seed0 | en_seed1 | en_seed2 | mix_seed0 | mix_seed1 | mix_seed2 |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b (en az) | 902 | 821 | 869 | 568 | 593 | 594 | 615 | 593 | 594 |
| llama-3.2-1b (en az) | 762 | 746 | 763 | 567 | 593 | 583 | 608 | 593 | 583 |
