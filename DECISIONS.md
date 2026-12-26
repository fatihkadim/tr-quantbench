# Kararlar

Protokolden ([`docs/PROTOCOL.md`](docs/PROTOCOL.md)) sapmalar ve protokolün açık bıraktığı teknik seçimler. Her kayıt tarihli; biçim: **Karar**, **Neden**, **Etki**.

## 2026-10-08

### D-001: Python 3.11 ve uv
- **Karar:** `requires-python = ">=3.11,<3.12"`; bağımlılıklar `uv` ile yönetilir ve `uv.lock` ile sabitlenir.
- **Neden:** Bazı nicemleme paketleri Python 3.12+ sürümlerinde henüz sorunlu.

### D-002: PyTorch CUDA 12.8 indeksi
- **Karar:** `torch`, Windows ve Linux'ta `https://download.pytorch.org/whl/cu128` indeksinden kurulur.
- **Neden:** Ölçüm donanımının sürücüsü CUDA 12.8; PyPI'deki Windows tekerleği yalnızca CPU destekli.

### D-003: Referans veri tipi BF16
- **Karar:** `fp16` kolu tüm modellerde **bfloat16** ile çalıştırılır (`configs/arms.yaml: reference_dtype`). Kol adı protokolle uyum için `fp16` olarak kalır.
- **Neden:** Protokol FP16 ile BF16 arasında tutarlı bir seçim istiyor. BF16'nın dinamik aralığı geniş olduğundan bazı modellerde FP16'da görülen taşma riskini taşımaz; ölçüm GPU'su (Ampere) BF16'yı donanımsal olarak destekler.

### D-004: Paket yerleşimi
- **Karar:** `src/` doğrudan Python paketi olarak kullanılır (`from src.eval import nll`); betikler `python -m scripts.<ad>` ile çalışır.

### D-005: Aday modeller
- **Karar:** Adaylar Hugging Face API'si üzerinden doğrulandı ve revizyonları `configs/models.yaml`'a sabitlendi: Qwen2.5-1.5B (Apache-2.0), Qwen2.5-3B (Qwen Research License, ticari değil), Gemma-2-2B (erişim onayı gerekli), Llama-3.2-1B/3B (erişim onayı gerekli).

### D-006: FLORES-200 kaynağı
- **Karar:** Veri, Meta'nın resmi arşivinden (`dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`) alınır ve SHA-256 ile doğrulanır.
- **Neden:** Hugging Face'teki `facebook/flores` ve `openlanguagedata/flores_plus` erişim onayı istiyor; `Muennighoff/flores200` yalnızca bir yükleme betiği içeriyor ve güncel `datasets` sürümü betik tabanlı veri setlerini desteklemiyor. Resmi arşiv kimlik doğrulama gerektirmez ve sürümü sabittir.
- **Etki:** FLORES+ (düzeltilmiş sürüm) yerine orijinal FLORES-200 kullanılır. Lisans aynıdır (CC-BY-SA 4.0).

### D-007: BOS'u olmayan modellerde önek token'ı
- **Karar:** Her cümlenin başına modelin BOS token'ı eklenir (Llama-3.2: `<|begin_of_text|>`). BOS'u tanımsız modellerde (Qwen2.5: `bos_token = None`) EOS token'ı (`<|endoftext|>`) önek olarak kullanılır. Önek skorlanmaz; cümlenin tüm token'ları skorlanır.
- **Neden:** PROTOCOL §7.3 başa BOS eklenmesini ve ilk token'ın da skorlanmasını istiyor. Qwen2.5 ön eğitiminde belgeler `<|endoftext|>` ile ayrıldığından bu token doğal bir belge başı bağlamıdır. Kural tüm kollarda aynıdır.

### D-008: Model seçimi için minimal çift prototipi
- **Karar:** Model seçim ölçütü (PROTOCOL §4), 32 köklü bir prototip sözlük (`data/lexicon/tr_roots_prototype.tsv`, 8 ünlünün her biri için 4 kök) ve `-lAr-(I)mIz-DA-ki` ek zinciriyle üretilen 384 çiftle ölçülür.
- **Neden:** Seçim ölçütü minimal çift doğruluğu gerektiriyor; tam sözlük ve insan doğrulaması bu aşamada henüz hazır değildi. Çoğul eki her zaman ilk sırada olduğundan ünsüz yumuşaması tetiklenmez.
- **Etki:** Prototip sonuçları yalnızca model seçimi için kullanılır; asıl analizler insan doğrulamasından geçmiş tam setle yapılır.

### D-009: Değerlendirmede batch boyutu 1
- **Karar:** `configs/eval.yaml: batch_size = 1`; dolgu kullanılmaz.
- **Neden:** Qwen2.5-1.5B (BF16) üzerinde 16 FLORES TR cümlesiyle ölçüldü: batch 4 ve 8, batch 1'e göre cümle NLL'sinde ortalama %0.2, en fazla %0.6 göreli fark veriyor. Bu, ölçülmek istenen nicemleme etkileriyle aynı büyüklükte. Batch 1'de iki çalıştırma bit düzeyinde aynı sonucu verdi. Dolgu mantığının kendisi float32 küçük bir modelde birim testle doğrulandı (`tests/test_nll.py`, fark < 1e-4).
- **Etki:** Değerlendirme daha yavaş ama belirlenimli. Tam sözlük üzerindeki float32 log-softmax satır satır alınır (batch 8'de tepe VRAM 4.26 → 3.23 GB).

## 2026-10-09

### D-010: Seçilen modeller
- **Karar:** `Qwen/Qwen2.5-1.5B` ve `meta-llama/Llama-3.2-1B`. Diğer adaylar seçilmedi.
- **Seçim ölçümleri** (BF16; FLORES-200 devtest, 1012'şer cümle; 384 prototip çift; `results/raw/`):

  | Model | TR BPB | EN BPB | TR token/kelime | EN token/kelime | Çift doğruluğu |
  |---|---|---|---|---|---|
  | Qwen2.5-1.5B | 1.578 | 0.999 | 2.55 | 1.26 | %98.4 |
  | Llama-3.2-1B | 1.402 | 0.991 | 2.16 | 1.24 | %98.7 |

- **Neden:** İki farklı aile; ikisi de seçim ölçütünü (≥ %60) geçti; ikisinin de BF16 referansı tek bir 4 GB GPU'da çalışıyor (tepe VRAM 3.08 / 2.45 GB).
- **Kapsam sapması:** Llama-3.2-1B ~1.2B parametreyle PROTOCOL §2'deki 1.5–3B aralığının biraz altında. Bulgular 1–1.5B ölçeği için geçerli olacak; raporda sınırlılık olarak belirtilecek.
- **Tavan riski:** Referans çift doğruluğu tavana yakın. Nicemleme düşüşleri yine ölçülebilir, ancak ek sayısı kademeleri arasındaki farkı görmek zorlaşabilir. Tam çift setinde daha zor çift türleri değerlendirilecek; eklenirse ayrıca kaydedilecek.

## 2026-10-11

### D-011: Minimal çiftlerde token sayısı etkisi (ölçüldü)
- **Soru:** Yanlış form tokenizer tarafından genellikle daha fazla token'a bölünüyor; yüksek referans doğruluğu (%98+) yalnızca bu uzunluk farkından mı kaynaklanıyor?
- **Ölçüm** (384 prototip çift, BF16): Doğru ve yanlış formun token sayısı **eşit** olan çiftlerde doğruluk Qwen2.5-1.5B'de %99.3 (267 çift), Llama-3.2-1B'de %98.8 (163 çift). Yanlış formun daha uzun olduğu çiftlerde ise %96.4 ve %98.6.
- **Sonuç:** Yüksek doğruluk token uzunluğu farkından kaynaklanmıyor; modeller ünlü uyumunu gerçekten ayırt ediyor. Token başına ortalama log-olasılıkla karşılaştırma, yanlış formun daha uzun olduğu çiftlerde doğruluğu %52–62'ye düşürüyor (fazladan token'lar ortalamayı seyreltiyor). Bu da toplam log-olasılığın birincil ölçüt olarak seçilmesini destekliyor.
- **Etki:** Üretim yöntemi değiştirilmedi. Analizde token farkı (`n_tokens_bad − n_tokens_good`) ikincil bir kırılım olarak raporlanacak; tavan etkisi PROTOCOL §11'de geçerlilik tehdidi olarak kayıtlı.

### D-012: Tam minimal çift seti
- **Kök sözlüğü:** 162 düzenli isim (`data/lexicon/tr_roots.tsv`); son ünlüye göre 17–23 kök, 1–3 heceli. Ünlü uyumu istisnası olan alıntılar (saat, kalp, rol, gol, kontrol, metal, alkol, hal, sembol vb.) dışarıda bırakıldı.
- **Ek dizileri:** Her kademe için birden fazla dizi: 1 ek (çoğul, bulunma, ayrılma), 2 ek (çoğul + iyelik/bulunma/ayrılma/yönelme/ilgi), 3 ek (çoğul + 1. çoğul iyelik + bulunma/ayrılma/yönelme/ilgi), 4 ek (çoğul + 1. çoğul iyelik + bulunma/ilgi + -ki). Her dizi çoğulla ya da ünsüzle başlayan bir hal ekiyle başladığından ünsüz yumuşaması ve ünlü düşmesi hiç tetiklenmez; bu yüzden ilgili kökleri ayrıca etiketlemeye gerek kalmadı.
- **Taşıyıcı cümleler:** Dizinin son ekinin işlevine göre 5'er şablon (ör. ayrılma için `Bu ses ___ geliyordu.`), toplam 35 şablon.
- **Boyut:** Kademe başına 1200 çift (toplam 4800), kategoriler arasında eşit paylaştırılmış; ihlal edilen ek tohuma göre seçiliyor ve `violated` / `violated_pos` alanlarında kayıtlı.
- **İngilizce kontrol seti:** BLiMP'in altı özne-fiil uyumu alt kümesi (düzenli/düzensiz çoğul ×2, ilişkisel isim ve ilgi cümleciği çeldiricili), commit `3e56b06` sabitlendi. Altı dosyada toplam 6000 çift var; aynı çift ("The children smile." / "The child smile.") iki alt kümede birden geçtiği için yalnızca ilk geçtiği yerde tutuldu: 5999 çift.
- Hash'ler: `data/probes/VERSION.md`.

### D-013: Minimal çiftlerin insan doğrulaması
- **Kim / nasıl:** Türkçe'yi ana dili olarak konuşan proje yürütücüsü; kök listesinin tamamı ve kademe başına eşit sayıda rastgele seçilmiş %10'luk çift örneklemi (480 çift, tohum 0). Doldurulmuş tablolar: `data/probes/validation/`.
- **Ölçütler:** (1) doğru cümle dilbilgisel mi; (2) yanlış cümle yalnızca tek bir ünlü uyumu hatası mı içeriyor ve tesadüfen geçerli bir kelime oluşmamış mı. Anlamsal tuhaflık ölçüt değildir: çiftin iki üyesi aynı bağlamı paylaştığından karşılaştırmayı etkilemez (BLiMP'te de benzer cümleler bulunur).
- **Otomatik kontrol:** 4800 çiftin tamamında doğru ve yanlış cümlenin yalnızca bir harfte ayrıldığı ve bu harfin kalın/ince ünlü karşıtı olduğu programla doğrulandı.
- **Sonuç:** 162 kökün tamamı uygun; 480 çiftte 0 hata (%0, eşik %2). `uv run python -m scripts.validation check` → GEÇTİ.

## 2026-10-13

### D-014: bitsandbytes kolları
- **Karar:** `bnb_int8` ve `bnb_nf4` kolları `bitsandbytes` 0.50.2 (resmi Windows/CUDA tekerleği) ve transformers'ın `BitsAndBytesConfig` arayüzüyle yüklenir. Nicemlenmiş modeli yükleme sırasında GPU'ya yerleştirmek (`device_map`) için `accelerate` de gerekir. Ayarlar `configs/arms.yaml`'dadır:
  - `bnb_int8`: LLM.int8, aykırı değer eşiği `llm_int8_threshold: 6.0`. Bu kütüphanenin varsayılan değeridir; sürümler arasında değişmesine karşı yapılandırmaya açıkça yazıldı.
  - `bnb_nf4`: NF4, çift nicemleme açık, hesaplama veri tipi BF16.
- **Nicemlenmeyen katmanlar:** Gömme, normalizasyon katmanları ve `lm_head` referans veri tipinde (BF16) kalır. `lm_head` transformers'ın varsayılan davranışıyla nicemlenmez; iki modelde de gömme katmanıyla ortak ağırlıktır (`tie_word_embeddings: true`). Nicemlenen doğrusal katmanlar Qwen2.5-1.5B'de 196 (28 katman × 7), Llama-3.2-1B'de 112 (16 × 7). Sayılar her çalıştırmanın `.meta.json` dosyasında (`quantization`) kayıtlıdır.
- **INT8 hesaplama notu:** bitsandbytes, LLM.int8 matris çarpımında BF16 girdileri FP16'ya çevirir (kütüphane uyarısı). Bu, yöntemin kendi uygulamasıdır; kol bu haliyle değerlendirilir.
- **Belirlenimlilik:** Duman testinde 3 kol × 2 model × 3 görev (10'ar öğe) ikişer kez çalıştırıldı; 18 çiftin tamamı bit düzeyinde aynı sonucu verdi.
- **Etki:** `configs/arms.yaml` değiştiği için `fp16` sonuçları güncel yapılandırma hash'leriyle yeniden üretildi. Yeni `fp16` FLORES ve prototip çift sonuçları, model seçiminde (D-010) üretilen dosyalarla öğe öğe birebir aynı çıktı.
- **Tekrar üretilebilirlik (2026-10-17):** FLORES ölçümü altı kolun tamamında baştan yeniden çalıştırıldı (`results/raw/*__flores_bpb__rerun.jsonl`); `scripts/compare_runs.py` ile 2024'er cümlenin hepsinde NLL ve token sayıları birebir aynı. `scripts/summarize.py` iki çalıştırmada bayt düzeyinde aynı tabloları üretti.

### D-015: GPTQ ve AWQ için GPTQModel
- **Karar:** İki yöntem de `gptqmodel==7.6.0` (+ `optimum==2.3.0`) ile nicemlenir ve değerlendirilir. Ayarlar `configs/arms.yaml`'da açıkça sabittir:
  - `gptq_w4`: 4 bit, grup 128, simetrik, `desc_act: false`, `damp_percent: 0.01`, `true_sequential: true`. GPTQModel'in kendi eklentisi olan grup duyarlı yeniden sıralama (`act_group_aware`, kütüphanede varsayılan açık) kapatıldı; amaç özgün GPTQ.
  - `awq_w4`: 4 bit, grup 128, sıfır noktalı (`sym: false`; kütüphane varsayılanı simetrik, özgün AWQ sıfır noktalıdır), GEMM biçimi.
  - Nicemleme betiği (`scripts/quantize.py`), kütüphanenin çözümlediği ayarları `arms.yaml` ile karşılaştırır; uyuşmazlıkta durur. Çözülen ayarlar `quant_meta.json`'a yazılır.
- **Neden:** AutoAWQ resmi olarak bırakıldı (son test edilen yapılandırma Transformers 4.51); llm-compressor 0.14 `transformers<=5.17` istiyor (projede 5.19). transformers 5.19 GPTQ ve AWQ kontrol noktalarını zaten GPTQModel ile yüklüyor. Tek araç, iki yöntem arasında araç farkını ortadan kaldırır.
- **Veri tipi ve çekirdek:** Değerlendirmede saf PyTorch çekirdekleri (`gptq_torch`, `awq_torch`) kullanılır: ağırlıklar BF16'ya açılıp standart matris çarpımı yapılır. Böylece GPTQ/AWQ kolları referansla aynı veri tipinde (BF16) çalışır ve donanıma özgü hızlı çekirdeklerin sayısal farkı ölçüme karışmaz. transformers'ın AWQ yükleyicisi CUDA'da BF16'yı FP16'ya zorladığı için kontrol noktaları transformers yerine GPTQModel ile yüklenir.
- **Revizyon:** GPTQModel `revision` argümanını yapılandırma okumasına iletmiyor; nicemlenen modelin `models.yaml`'daki revizyon olması için önce o revizyonun yerel kopyası (`snapshot_download`) alınır.
- **Diğer:** `offload_to_disk: false` (yalnızca belleği etkiler; 1–1.5B modellerde gerekmez). Kalibrasyon metinleri değerlendirmedeki önek kuralıyla (D-007) kodlanıp 512 token'a kırpılır.
- **Platform:** GPTQModel, Türkçe yerel ayarlı Windows'ta kurulamıyor: bağımlılığı `pypcre` derlenirken Visual Studio bulucusunun (`vswhere`) Türkçe çıktısı çözülemiyor. Gerçek çalıştırmalar Linux'ta (Colab, D-017) yapılır. Kod yolu yerelde, `pypcre` yerine standart `re` kullanan geçici bir uyumluluk katmanıyla ve 8 kalibrasyon örneğiyle uçtan uca denendi (iki yöntemde de 196 doğrusal katman nicemlendi, `lm_head` nicemlenmedi, BF16 yüklendi); bu denemenin çıktıları sonuç olarak kullanılmadı.

### D-016: Kalibrasyon setleri
- **Kaynak:** Hugging Face `wikimedia/wikipedia` (Vikipedi 2023-11-01 dökümü), revizyon `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`; lisans CC BY-SA 3.0 + GFDL. TR'nin iki parquet dosyasının tamamı; EN için yalnızca ilk dosya (`train-00000-of-00041`, 156.289 makale). EN dökümünün tamamı 11.6 GB olduğu için örnekleme bu dosyayla sınırlandı; dosya makale kimliğine göre sıralı olduğundan (kimlik 12–5.275.597) EN örnekleri görece eski makalelerden gelir.
- **Örnek:** Tohuma göre karıştırılmış makale sırasıyla, her makaleden rastgele bir paragraftan başlayan ardışık düzyazı paragrafları (paragraf ≥ 200 karakter; parça ≥ 3000 karakter). 3000 karakter, iki tokenizer'da da her örneğin 512 token'ı aşması için seçildi (en kısa örnek 567 token). TR'de taranan makalelerin %92–93'ü bu eşiğin altında kaldığından (VERSION.md) TR örnekleri uzun makalelerden gelir.
- **`mix`:** Aynı tohumun `tr` ve `en` setlerinin ilk 64'er örneğinin dönüşümlü birleşimi. Böylece üç kalibrasyon koşulu aynı tohumda ortak metin paylaşır ve karşılaştırma eşleştirilmiş olur.
- **FLORES örtüşmesi:** Normalleştirilmiş metinde (NFKC, küçük harf, harf/rakam dışı karakterler boşluk) 30 karakterden uzun 2024 FLORES devtest cümlesinin (TR+EN) her biri aranır; geçen parça elenir. Dokuz sette elenen parça: 0.
- **Kayıt:** `data/calibration/{tr,en,mix}_seed{0,1,2}.jsonl` (metin, makale kimliği/başlığı/URL'si, SHA-256) ve `data/calibration/VERSION.md` (kaynak dosya ve set hash'leri, eleme ve token istatistikleri). Üretim belirlenimli: iki ayrı çalıştırma aynı hash'leri verdi.

### D-017: GPTQ/AWQ çalıştırma platformu ve referansı
- **Karar:** GPTQ/AWQ nicemleme ve değerlendirmesi Colab'da BF16 destekli bir GPU'da (L4 veya A100) yapılır (`notebooks/gptq_awq_colab.ipynb`). Aynı GPU'da BF16 referansı yeniden ölçülür (`fp16_colab` kolu) ve GPTQ/AWQ kolları bu referansla karşılaştırılır (`arms.yaml: reference`). `fp16_colab` ile yerel `fp16` arasındaki fark ayrıca raporlanır (donanım etkisi).
- **Neden:** Yerel Windows'ta GPTQModel kurulamıyor (D-015). Ücretsiz Colab/Kaggle GPU'ları (T4, P100) BF16'yı desteklemiyor; referans veri tipi BF16 olduğundan (D-003) bu platformlar protokolden sapma gerektirirdi. Yürütücü Colab Pro kullanmayı seçti.
- **Ortam:** `uv.lock`'taki ortam + `gptqmodel==7.6.0`, `optimum==2.3.0`. GPTQModel `numpy==2.2.6` istediği için bu iki paket kilit dosyasına eklenmedi (yerel ortamı değiştirirdi); Colab'da ayrıca kurulur ve sürümleri her çalıştırmanın `.meta.json`'una yazılır. Her çalıştırma artık git commit kimliğini ve kaydedilmemiş değişiklik olup olmadığını da kaydeder.

### D-018: Sonuçların güncelliği
- **Karar:** `scripts/run_all.py` bir sonucu, veri dosyaları ile `models.yaml`/`eval.yaml` hash'leri, kolun `arms.yaml`'daki ayarları ve referans veri tipi (kalibrasyonlu kollarda kalibrasyon dosyası da) değişmediyse güncel sayar. `arms.yaml` dosyasının tamamının hash'i artık bu karar için kullanılmaz (her sonuçta yine kayıtlıdır).
- **Neden:** `arms.yaml`'a GPTQ/AWQ ayarlarının eklenmesi, ayarları değişmeyen fp16 ve bitsandbytes ölçümlerini eskimiş gösteriyordu. Mevcut 26 sonucun hepsi yeni kurala göre günceldir.

## 2026-12-22

### D-019: Colab çalıştırması öncesi denetim
- **Dikkat çekirdeği:** Tüm kollar `sdpa` ile değerlendirilir; `src/eval/models.py` yüklemeden sonra bunu denetler, farklıysa durur. Kullanılan çekirdek ve konum kodlamasının veri tipi `.meta.json`'a (`runtime`) yazılır. Neden: GPTQModel, `flash_attn` kurulu bir ortamda kendiliğinden ona geçer; BF16'daki sayısal fark nicemleme etkisine karışırdı.
- **GPU türü:** Defter ilk oturumun GPU'sunu Drive'a kaydeder ve sonraki oturumlarda farklı bir GPU verilirse durur. Neden: referans ve kollar aynı donanımda ölçülmelidir (D-017).
- **Kod sürümü kaydı:** `git_state`, çıktı klasörü olan `results/`'taki farkları kaydedilmemiş kod değişikliği saymaz (Colab'da `results/raw` Drive'a bağlantıdır).
- **Sürdürme:** Yeniden bağlanınca Drive'daki sonuçların üzerine yazılmaz; kopyalama kabuk sürümünden bağımsızdır.
- **Etki:** Mevcut sonuçlar ve ölçüm yöntemi değişmedi.

## 2026-12-26

### D-020: Colab'da yardımcı paketlerin sabitlenmesi
- **Karar:** GPTQModel'in yardımcı paketleri de defterde sabittir (`EXTRA_PACKAGES`: `tokenicer` 0.0.14, `defuser` 0.0.28, `logbar` 0.4.14, `device-smi` 0.5.7, `pypcre` 0.6.2, `torchao` 0.18.0 vb.) ve proje ortamına açıkça (`--python`) kurulur.
- **Neden:** GPTQModel 7.6.0 bu paketlere üst sürüm sınırı koymuyor; Aralık 2026'daki `tokenicer` 0.1.14 ile içe aktarılamadı. Hedef ortam belirtilmeyince Colab'da `uv pip` sistem Python'una kuruyordu.
- **Etki:** Sürümler, 2026-10-17 itibarıyla çözülen kümedir; `pypcre` dışındakiler D-015'teki yerel denemeyle aynıdır. GPTQModel, transformers, torch ve nicemleme ayarları değişmedi.

### D-021: GPTQ/AWQ değerlendirmesinde ağırlık önbelleği
- **Karar:** GPTQ ve AWQ kollarında 4 bitlik ağırlıklar model yüklendikten sonra bir kez BF16'ya açılır ve bellekte tutulur (`src/eval/models.py: cache_weights`). GPTQ'da kütüphanenin kendi önbelleği (`enable_weight_cache`) kullanılır; AWQ çekirdeğinde önbellek olmadığı için ağırlık kütüphanenin kendi fonksiyonuyla (`dequantize_gemm`) açılıp aynı matris çarpımında kullanılır.
- **Neden:** GPTQModel'in PyTorch çekirdekleri aynı ağırlıkları her cümlede yeniden açıyor. Colab L4'te AWQ cümle başına 0.61 sn sürdü; tam çalıştırma tahmini 87 saatti, bunun 76'sı AWQ.
- **Denetim:** Defterdeki duman testi, aynı öğeleri önbelleksiz de (`--no-weight-cache`) ölçer ve sonuçları öğe öğe karşılaştırır; tek bir fark varsa durur.
- **Etki:** Nicemleme, ağırlıklar ve ölçüm tanımları değişmedi. `fp16`, `bnb_int8` ve `bnb_nf4` sonuçları bu kodu kullanmaz ve geçerliliğini korur; GPTQ/AWQ'nun tam ölçümü bu karardan önce yapılmamıştı. GPTQ/AWQ'nun yan veri olan VRAM ve token/s değerleri açılmış ağırlıkları yansıtır, 4 bitlik modelin bellek kazancını göstermez.
