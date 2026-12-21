# DiCo-NLI (SemEval-2027 Task 2): proje devir notu

Bu not, projeyi devralıp final için geliştirme ve model eğitimi yapacak ekip arkadaşı ve onun
kullandığı yapay zekâ asistanı için yazıldı. Durum tarihi: **21 Aralık 2026**.

- Repo: <https://github.com/ertugrl/nlp-term-project> (herkese açık), dal `main`.
- Teslim edilen ara rapor: `report/build/main.pdf` (İngilizce). Türkçe kopyası:
  `report/build/main_tr.pdf`.
- Komutlar ve dizin yapısı için `README.md` dosyasına da bakın. Bu not, oradaki bilgilerin üzerine
  projenin geçmişini, alınan kararları ve sıradaki işleri ekliyor.

---

## 0. Kısa özet

- **Ders:** İTÜ BLG505 (NLP) yüksek lisans dönem projesi, 4 kişilik ekip. Teslimler ACL formatında:
  4 sayfa gövde, sonra kaynaklar ve ek.
- **Görev:** SemEval-2027 Task 2 "DiCo-NLI". İki ifade arasındaki yönlü ilişki sınıflandırılıyor
  (eşdeğer / ileri gerektirme / geri gerektirme / diğer). Bir çiftin iki yönüne verilen tahminlerin
  birbiriyle tutarlı olması da ölçülüyor.
- **Ana katkımız, ortak çözümleme (joint decoding):** Bir örnek ile ters yönü test anında birlikte
  çözümleniyor. Ek eğitim gerekmiyor. HardCons 72 değerlendirmenin 72'sinde de arttı (ortalama +3,9
  puan).
- **En iyi sistem:** NLI üzerinde önceden ince ayarlanmış mDeBERTa'nın 3 seed'lik ensemble'ı ve
  ortak çözümleme. Dev ortalaması **78,9 F1 / 82,8 HardCons**.
- **Eğitimler:** 54 koşu yapıldı. **Model ağırlıkları kaydedilmedi**, ama ihtiyaç da yok: eğitim her
  seferinde Hugging Face'teki açık modellerden başlıyor. Rapordaki her sayı, repodaki örnek başına
  log-olasılık dosyalarından yeniden hesaplanabiliyor (ayrıntı: Bölüm 5).
- **Ara rapor** 23 Kasım'da teslim edildi; iki geri bildirim turundan sonra son haline getirildi.
- **Final rapor ve sunum 28 Aralık 2026'da.** Final için planlanan 4 işin (Bölüm 8) hiçbirine henüz
  başlanmadı.

---

## 1. Ders ve takvim

| Tarih | Teslim | Durum |
|---|---|---|
| 23 Kas 2026 | Ara rapor: yöntem, ilk sonuçlar, görev dağılımı | Teslim edildi |
| 30 Kas 2026 | İki başka grubun raporuna Ninova üzerinden hakemlik | Repo dışında |
| **28 Ara 2026** | **Final rapor + sunum** | Bekliyor |

Rapora ilişkin kurallar:

- Rapor İngilizce teslim ediliyor. Türkçe kopyası yalnızca repoda referans için tutuluyor.
- İsimli (preprint) modda; anonimleştirme istenmedi.
- Finalde §7 (Work Plan and Task Division) ve Tablo 4 (görev dağılımı) çıkarılacak. Plan maddeleri
  yapıldıkça sonuçlar ilgili bölümlere girecek.

---

## 2. Görev: DiCo-NLI

Kaynak: <https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/>

**Veri.** PhrasIS veri setinin tersine çevrilebilir alt kümesinden türetildi. PhrasIS, resim
altyazılarından ve haber başlıklarından alınmış ifade çiftlerinden oluşuyor. İspanyolca ve Baskça
sürümler, birden fazla sistemle makine çevirisi yapılıp otomatik denetim ve iki dilli uzman
doğrulamasından geçirilerek üretildi.

**Etiketler.** Her örnek sıralı bir `(a, b)` ifade çifti:

| Etiket | Anlam | Ters yönü (Rev) |
|---|---|---|
| `EQUIVALENCE` (EQ) | a ile b eşdeğer | EQ |
| `FORWARD_ENTAILMENT` (FWD) | a, b'yi gerektirir; a daha özel. Örnek: "Conservative opposition" → "Conservatives" | BWD |
| `BACKWARD_ENTAILMENT` (BWD) | b, a'yı gerektirir | FWD |
| `NEGATIVE_OTHER` (NEG) | PhrasIS'teki diğer tüm ilişkiler (daha zayıf ya da ilgisiz) | Tanımsız |

`(a, b)` çiftinin altın etiketi y ise `(b, a)` çiftininki Rev(y) oluyor. NEG'in resmi bir tersi yok
ve yalnızca F1 hesabında kullanılıyor. Kodda, karşılaştırma yapabilmek için Rev(NEG)=NEG alınıyor.

**Track'ler.** Etiket dağılımı her track'te yaklaşık EQ %26, FWD %29, BWD %29, NEG %16.

| Track | İçerik | Train | Dev |
|---|---|---|---|
| track1 | EN-EN | 3.042 | 660 |
| track2 | ES-ES | 3.042 | 660 |
| track3 | EU-EU | 3.042 | 660 |
| track4 | Karışık: her kaynak çift 6 sıralı dil kombinasyonunda (en-es, es-en, en-eu, …) | 18.252 | 3.960 |

Kaynak çift sayıları:

- Train: 1.760 çift (1.282 tersine çevrilebilir + 478 NEG).
- Dev: 383 çift (277 + 106).

Track4'te bir en-es örneğinin tersi, ifadelerin yer değiştirdiği es-en örneğidir.

**Dosyalar.** `data/{train,dev}/dico_nli_{split}_{track}_{participant_labeled|reference|submission_template}.csv`

- Kolonlar: `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label`.
- Teslim formatı: `instance_id,label`.
- Test seti Ocak 2027'de yayımlanacak. Bu yüzden **dev setini test seti olarak kullanıyoruz** ve
  model seçiminde asla kullanmıyoruz.
- Test dosyasında `pair_id` bulunup bulunmayacağı görev sayfasında belirtilmemiş. Çözümleyicimiz bu
  yüzden `pair_id` kullanmıyor (Bölüm 4).

**Metrikler.** Resmi puanlayıcı `third_party/dico-nli/evaluation_functions/` altında (GPL-3.0).
`src/dico/common.py` içindeki `score()` onu çağırıyor.

- **Weighted F1:** 4 sınıf üzerinden.
- **SoftCons:** Tersine çevrilebilir çiftlerde iki tahmin birbiriyle tutarlı mı? Yani f(x)≠NEG ve
  f(x̄)=Rev(f(x)) mi? **Altın etiketlere bakmaz.** Tahminlerden biri NEG ise çift tutarsız sayılır.
- **HardCons:** İki yönün ikisi de doğru mu? Çift bazında doğruluk.

**Pilot çalışma.** Görev sayfasında, İngilizce veri için F1 / SoftCons / HardCons:

| Model | F1 | SoftCons | HardCons |
|---|---|---|---|
| DeBERTa-v3-base | 0,75 | 0,84 | 0,79 |
| BART-large | 0,68 | 0,80 | 0,72 |
| OPT-125M | 0,61 | 0,65 | 0,58 |

---

## 3. Veride bulduğumuz iki gözlem

- **O1:** SoftCons altın etiketlere bakmadığı için, girdiye hiç bakmadan her şeye EQ diyen bir
  sistem SoftCons = %100 alıyor. SoftCons bu yüzden F1 ve HardCons olmadan yorumlanamaz.
- **O2:** Train ve dev'de her tersine çevrilebilir örnek iki yönde de var, her NEG örneği ise
  (`pair_id` bazında) tek yönde. Bu yüzden bir örneğin ters girdisinin dosyada bulunup bulunmaması
  NEG'i ele veriyor: dev'de %100 kesinlik ve duyarlılık.
  - Yalnızca metin eşleşmesine bakılınca train'de birkaç istisna var: T1'de 3, T2'de 6, T3'te 3,
    T4'te 22. Dev'de istisna yok.
  - Bunu kullanan çözümleyiciyi (`struct`) **yalnızca tanı amaçlı** raporluyoruz; sistemimiz bu
    değil.
  - Organizatörlere bu konuda issue açılmayacak (ekip kararı).

---

## 4. Yaklaşımımız

**Yönlü sınıflandırıcı.**

- Çok dilli bir kodlayıcı `(a, b)` çiftini standart cümle çifti olarak okuyor; doğrusal bir katman 4
  etiket üzerinden p(y|a,b) veriyor.
- Kayıp: cross-entropy. Eğitim verisi tersine çevrilebilir çiftlerin iki yönünü de zaten içeriyor.
- Kodlayıcılar:
  - `FacebookAI/xlm-roberta-base`
  - `microsoft/mdeberta-v3-base`
  - `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`: XNLI ve çevrilmiş İngilizce NLI
    verisiyle ince ayarlanmış mDeBERTa. Eğitim verisinde Baskça yok (model kartından doğrulandı).
    3 sınıflı çıkış katmanı yerine yeni bir 4 sınıflı katman takılıyor.

**Ortak çözümleme (joint decoding, ana katkı).** Kod: `src/dico/common.py` içindeki `decode`.

- Her `(a, b)` örneği için girdisi tam olarak `(b, a)` olan satır aranıyor. Eşleştirme yalnızca
  ifade metinleri ve dilleriyle yapılıyor; `pair_id` ya da başka bir kimlik kullanılmıyor.
  Birden fazla eşleşme varsa ortalamaları alınıyor.
- Ters satır bulunursa şu seçiliyor:
  **y\* = argmax_y [ log p(y|a,b) + log p(Rev(y)|b,a) ]** (Rev(NEG)=NEG).
  Çiftin iki satırının amaç fonksiyonları birbirinin aynası. Bu yüzden `(a,b)` y\*, `(b,a)` da
  Rev(y\*) alıyor ve tutarlılık yapı gereği sağlanıyor.
- Ters satır yoksa düz argmax kullanılıyor.
- Dev'deki skorlar, eski `pair_id` gruplamasıyla elde edilenlerle birebir aynı.
- Bu yöntem iki uzmanın çarpımı (product of experts) gibi çalışıyor: daha emin olan yön diğerini
  düzeltebiliyor. Modelden bağımsız ve ek eğitim gerektirmiyor.
- Örnek:
  - p(·|a,b) = EQ ,30 / FWD ,45 / BWD ,05 / NEG ,20 ve p(·|b,a) = EQ ,40 / FWD ,10 / BWD ,35 / NEG ,15.
  - Ayrı ayrı çözümlemede sonuç FWD / EQ çıkıyor, ki bu tutarsız.
  - Ortak çözümlemede puanlar EQ ,30×,40 = ,120 ve FWD ,45×,35 = ,158 → FWD / BWD.
- `decode` modları:
  - `indep`: her örnek için ayrı argmax.
  - `joint`: sistemimiz.
  - `struct`: tanı amaçlı. Ters satırı olmayan örnekler NEG yapılıyor, diğerlerine NEG hariç ortak
    çözümleme uygulanıyor.

**Tutarlılık kaybı (eğitim zamanı alternatifi).** Tersine çevrilebilir her eğitim çiftinde
p(·|a,b) ile Rev∘p(·|b,a) arasına simetrik KL terimi ekleniyor:
L = CE + λ·½[KL(p_ab‖Rev p_ba) + KL(Rev p_ba‖p_ab)]. λ=1 kullanıldı ve ayarlanmadı.

**Diller arası aktarım ayarları.**

- *in-track:* her track için ayrı model.
- *EN only:* yalnız İngilizce ile eğitip diğer track'lere sıfır atış (zero-shot) uygulama.
- *pooled:* dört eğitim setinin birleşimiyle tek model.

**Basit karşılaştırma sistemleri** (`src/baselines.py`): en sık sınıf, rastgele, hep EQ ve
yalnızca yapıya bakan sistem.

---

## 5. Model eğitimi süreci

### 5.1 Ağırlıklar neden yok, eğitim nereden başlıyor?

- Eğitim her seferinde Hugging Face'teki açık modellerden başlıyor (Bölüm 4'teki üç model).
  `train.py` bunları ilk çalıştırmada kendisi indiriyor.
- Bizim ince ayarladığımız modelleri bilerek kaydetmedik. Her biri ~1,1 GB (54 koşu ≈ 60 GB) ve
  GitHub 100 MB'tan büyük dosya kabul etmiyor.
- Her koşu dev ve val örnekleri için **örnek başına log-olasılıkları** (`logp_*.csv`) yazıyor.
  Çözümleme, puanlama, seed ensemble'ı ve bütün tablolar bu dosyalardan çevrimdışı hesaplanıyor.
  Eski sonuçları yeniden puanlamak ya da yeni bir çözümleyiciyi eski koşularda denemek için ağırlığa
  gerek yok.
- **Yeni:** `--save_model` bayrağıyla, en iyi epoch'taki model ve tokenizer `models/<run_name>/`
  altına kaydediliyor (git'e gitmiyor). Yeniden yükleme
  `AutoModelForSequenceClassification.from_pretrained("models/<run_name>")` ile yapılıyor.
  Yeniden yüklenen modelin çıktısı, kaydedilen log-olasılıklarla aynı (en büyük fark 5e-7).
  Modelin sonradan başka girdileri de puanlaması gerekecekse (örneğin Bölüm 8'deki (i) işi ya da
  Ocak'taki test seti) bu bayrağı kullanın.

### 5.2 Ortam

- Python 3.10 veya üstü gerekiyor; sürümler `requirements.txt` içinde sabit (torch 2.8.0,
  transformers 4.48.3).
- Cihaz kendiliğinden seçiliyor: önce MPS, sonra CUDA, sonra CPU.
- Bizim koşularımız Apple M3 Pro'da (MPS, 18 GB) yapıldı.
- Mac'te kurulum:
  `python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Linux / Colab (GPU):
  ```bash
  git clone https://github.com/ertugrl/nlp-term-project.git && cd nlp-term-project
  pip install -r requirements.txt
  export PYTHONPATH=src TOKENIZERS_PARALLELISM=false
  python src/sanity_check.py      # veri ve eşleştirme varsayımlarını kontrol eder
  ```
- `scripts/*.sh` dosyaları zsh istiyor (Linux'ta `apt-get install -y zsh`). `.venv` yerine
  sistemdeki Python'u kullanmak için `PY=python` verin.

### 5.3 Veri bölme ve model seçimi

- Doğrulama dilimi (val), train'den ayrılıyor: `pair_id`'nin MD5 özeti `h % 1000 < 100` koşulunu
  sağlayan kaynak çiftler (`is_val_pair`). Bu, 1.760 çiftten 175'i ediyor. Aynı çiftler her
  track'te ayrılıyor, böylece diller arası sızıntı olmuyor. Kalan kısım `fit`.
- Öğrenme oranı ve en iyi epoch yalnızca val'de seçiliyor. Seçim hep `indep` çözümlemeyle yapılıyor,
  yani çözümleyiciden bağımsız. Dev seçimde hiç kullanılmıyor.
- Not: val'de NEG oranı %19,45, fit'te %15,31. Dilim tabakalı değil.

### 5.4 Eğitim döngüsü (`src/train.py`)

1. `fit` satırları yükleniyor. Birden fazla `--train_tracks` verilirse birleştiriliyor.
2. **Gruplu batch'leme:** Ters çift grupları (`groups_of`, `pair_id` + ifade kümesi) karıştırılıp
   32'lik batch'lere dolduruluyor. Böylece bir çiftin iki yönü hep aynı batch'e düşüyor; KL terimi
   bunu gerektiriyor. λ=0 iken bu düzenin kayba etkisi yok.
3. Kodlayıcıya `(text1, text2)` cümle çifti olarak veriliyor; `max_len=64`, `pad_to_multiple_of=16`.
4. **Kelime gömmeleri donduruluyor** (250 bin kelimelik sözlük; 18 GB belleğe sığmak için).
   `--train_embeddings` bunu kapatıyor, ama karşılaştırılabilirlik için kapatmayın.
5. Optimizasyon:
   - AdamW, ağırlık azaltma 0,01 (bias ve LayerNorm hariç).
   - %10 doğrusal ısınma, ardından doğrusal azalma.
   - Gradyan kırpma 1,0.
   - `--cons_lambda > 0` ise CE'ye simetrik KL ekleniyor.
6. Her epoch sonunda val'de `indep` weighted F1 ölçülüyor; birden çok track varsa ortalaması
   alınıyor. En iyi epoch'un ağırlıkları bellekte tutuluyor.
7. Eğitim bitince en iyi ağırlıklar yükleniyor. İsteğe bağlı olarak kaydediliyor
   (`--save_model`). Ardından val ve dev için log-olasılıklar yazılıyor.

**Bir koşunun çıktıları** (`results/runs/<run>/`):

| Dosya | İçerik |
|---|---|
| `config.json` | Koşunun bütün argümanları |
| `train_log.json` | Epoch başına CE, KL ve val skorları; en iyi epoch |
| `logp_val_<track>.csv`, `logp_dev_<track>.csv` | `instance_id` + 4 etiketin log-olasılığı |
| `scores.json` | `evaluate.py` üretiyor: her split, track ve mod için resmi metrikler |
| `pred_dev_<track>_{indep,joint}.csv` | Resmi teslim formatında tahminler |

Konsol çıktıları `results/logs/<run>.log` dosyasına yazılıyor.

### 5.5 Hiperparametre seçimi

Öğrenme oranı yalnızca EN'de (track1, seed 1, 10 epoch) {2e-5, 5e-5} arasından seçildi. Kayıt:
`results/hp_track1.txt`.

| Model | 2e-5 (en iyi val F1) | 5e-5 (en iyi val F1) | Seçilen |
|---|---|---|---|
| XLM-R | 0,718 | 0,656 | 2e-5 |
| mDeBERTa | 0,739 | 0,838 | 5e-5 |
| mDeBERTa-NLI | 0,785 | 0,831 | 5e-5 |

Epoch sayısı:

- Tek dilli ve EN only eğitimlerde 10.
- Karışık ve pooled eğitimlerde 4, süre sınırı nedeniyle.

Seed'ler 1, 2 ve 3. Seed ensemble'ı olasılıkların ortalaması alınarak yapılıyor (log'u alınmış ortalama
olasılık).

### 5.6 Koşu envanteri (54 koşu = 18 ayar × 3 seed)

Koşu adı `<config>_s<seed>` biçiminde. Süreler M3 Pro'da koşu başına.

| Config | Başlangıç modeli | Eğitim | Değerlendirme | Epoch | LR | λ | En iyi epoch (s1, s2, s3) | Süre |
|---|---|---|---|---|---|---|---|---|
| `xlmr_track{1,2,3}` | xlm-roberta-base | kendi track'i | aynı | 10 | 2e-5 | 0 | 8–10 | ~3,5 dk |
| `xlmr_track4` | xlm-roberta-base | track4 | track4 | 4 | 2e-5 | 0 | 4,4,4 | ~8,6 dk |
| `mdeberta_track{1,2,3}` | mdeberta-v3-base | kendi track'i | aynı | 10 | 5e-5 | 0 | 6–10 | ~5–6 dk |
| `mdeberta_track4` | mdeberta-v3-base | track4 | track4 | 4 | 5e-5 | 0 | 4,4,3 | ~13 dk |
| `mdeberta-xnli_track{1,2,3}` | mDeBERTa-…-nli-2mil7 | kendi track'i | aynı | 10 | 5e-5 | 0 | 6–10 | ~5–5,5 dk |
| `mdeberta-xnli_track4` | mDeBERTa-…-nli-2mil7 | track4 | track4 | 4 | 5e-5 | 0 | 3,3,3 | ~12,6 dk |
| `mdeberta-cons_track{1,2,3}` | mdeberta-v3-base | kendi track'i | aynı | 10 | 5e-5 | 1 | 8–10 | ~5–5,5 dk |
| `mdeberta-cons_track4` | mdeberta-v3-base | track4 | track4 | 4 | 5e-5 | 1 | 4,4,4 | ~12,6 dk |
| `mdeberta-en2all` | mdeberta-v3-base | track1 | 4 track | 10 | 5e-5 | 0 | 9,8,8 | ~5 dk |
| `mdeberta-pooled` | mdeberta-v3-base | 4 track birlikte | 4 track | 4 | 5e-5 | 0 | 4,4,2 | ~19 dk |

Hangi koşuyu hangi script çalıştırdı:

- `scripts/run_chain.sh`: NLI modeli için öğrenme oranı denemesi, ardından xlmr ve mdeberta.
- `scripts/run_main.sh`: 3 model × 4 track × 3 seed.
- `scripts/run_extra.sh`: cons, en2all ve pooled.

Gözlem: karışık ve pooled koşuların çoğu en iyi sonucunu son epoch'ta (4) verdi. Daha uzun eğitim
fayda sağlayabilir.

### 5.7 Değerlendirme hattı (sırayla)

```bash
export PYTHONPATH=src
python src/baselines.py      # results/baselines/scores_dev.json
python src/evaluate.py       # her koşu: scores.json + pred CSV'leri; her <config>: results/ensembles/<config>/scores.json
python src/make_tables.py    # results/summary.md / summary.json (seed ortalaması ± örneklem std, ddof=1)
python src/analysis.py       # results/analysis.{json,txt}: çift bazında hata ayrıştırması, NEG P/R/F1, karışık track'te dil kombinasyonları
python src/make_latex.py     # report/tables/*.tex  (--lang tr → report/tables_tr/)
cd report && tectonic -X compile main.tex --outdir build   # ve main_tr.tex
```

- `evaluate.py` her çalıştığında `results/runs/` altındaki bütün koşuları yeniden puanlıyor.
- Adı `_` ile başlayan koşular atlanıyor.
- Aynı `<config>` adına sahip en az iki seed varsa ensemble kendiliğinden oluşturuluyor.

### 5.8 Yeni deney eklerken uyulacak kurallar

- Yeni deneylere **yeni koşu adı** verin. Scriptler `results/runs/<run>/train_log.json` dosyası
  bulunan koşuları atlıyor; repodaki 54 koşu clone'dan sonra da atlanır.
- Ensemble istiyorsanız adı `<config>_s<seed>` biçiminde verin. Hızlı denemeler için `_` ile
  başlayan bir ad kullanın; git ve `evaluate.py` bu koşuları yok sayıyor.
- Varsayılanları değiştirmeyin: donmuş gömmeler, `--bs 32`, `--max_len 64`, warmup 0,1, wd 0,01.
  Aksi halde rapordaki sayılarla karşılaştırma yapılamaz.
- Örnek komut:
  ```bash
  python src/train.py --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 \
    --train_tracks track1 track2 track3 track4 --epochs 4 --lr 5e-5 \
    --run_name mdeberta-xnli-pooled_s1 --seed 1 --save_model
  ```
- Rapordaki tablolar `make_latex.py` ile üretiliyor; `report/tables*/` altını elle düzenlemeyin.
  Yeni bir sistem tabloya girecekse `make_latex.py` içinde tanımlanmalı.

### 5.9 Bilinen sorunlar ve tuzaklar

- **LR zamanlaması:** `steps_per_epoch = ceil(len(fit)/bs)` hesaplanıyor. Gruplu batch'leme epoch
  başına %1–2 daha fazla batch ürettiği için öğrenme oranı eğitimin bitiminden birkaç adım önce 0'a
  iniyor. Örnek: track1'de 86 batch planlanıyor, 87–88 batch oluşuyor. Bütün rapor koşularında bu
  durum var. Düzeltirseniz karşılaştırdığınız temel koşuları da yeniden çalıştırın. Düzeltme kolay:
  bütün epoch'ların batch'lerini önceden üretip toplam adım sayısını oradan alın. `rng` başka hiçbir
  yerde kullanılmadığı için batch'ler aynı kalır.
- **GPU belirlenimsizliği:** `mdeberta_track1` ile `mdeberta-en2all` EN'de aynı ayarla eğitildi,
  ama sonuçları biraz farklı (Tablo 3). Başka bir donanımda da birebir aynı sayıları beklemeyin.
- **XLM-R kararsız:** Bir İspanyolca seed'i çöktü (val F1 41,3); standart sapması 20 puana kadar
  çıkıyor.
- **Dosya adı tuzağı:** `evaluate.py` koşu dizininde `logp_*_track*.csv` desenine uyan her dosyayı
  `logp_<split>_<track>` olarak okuyor. Yeni türde log-olasılık yazacaksanız (örneğin ters girdi
  puanları) bu desene uymayan bir ad seçin, örneğin `swaplogp_dev_track1.csv`. Aksi halde dosya
  yanlış split olarak puanlanır.
- **O2 asimetrisi:** Dev'de hiçbir NEG örneğinin ters satırı yok. Bu yüzden ortak çözümleme altın
  etiketi NEG olan örnekleri hiç değiştirmiyor; NEG duyarlılığı `indep` ile aynı kalıyor.

---

## 6. Sonuçlar (dev, 4 track ortalaması: F1 / SoftCons / HardCons, %)

| Sistem | Çözümleme | F1 | Soft | Hard |
|---|---|---|---|---|
| Rastgele | – | 25,2 | 18,1 | 5,7 |
| Hep EQ | – | 11,0 | 100 | 31,4 |
| XLM-R | indep / joint | 62,0 / 63,3 | 77,1 / 92,5 | 63,1 / 71,3 |
| mDeBERTa | indep / joint | 76,7 / 77,1 | 84,3 / 88,7 | 77,2 / 80,2 |
| mDeBERTa-NLI | indep / joint | 77,9 / 78,0 | 84,5 / 89,9 | 78,5 / 81,6 |
| mDeBERTa + tutarlılık kaybı | indep / joint | 76,2 / 76,3 | 87,0 / 90,0 | 78,8 / 80,8 |
| **NLI, 3 seed ensemble** | indep / **joint** | 78,7 / **78,9** | 86,0 / 90,3 | 80,2 / **82,8** |
| Pooled, 3 seed ensemble | joint | 78,7 | 90,4 | 82,9 |
| struct (tanı amaçlı) | – | 89,5 | 100 | 87,5 |

Track bazında ayrıntılar `results/summary.md` içinde. En iyi İngilizce sonuç: NLI ensemble + joint,
84,3 F1 / 89,9 HardCons.

**Ana bulgular:**

- **Ortak çözümleme:**
  - HardCons 72/72 değerlendirmede arttı, ortalama +3,9 (mDeBERTa +3,0, XLM-R +8,2). 72 =
    Tablo 1'deki 4 sistem ve Tablo 3'teki 2 aktarım ayarı × 3 seed × 4 track.
  - SoftCons her değerlendirmede arttı (ortalama +6,5).
  - F1 ortalama +0,5 arttı; 72 değerlendirmenin 51'inde artış var.
- **Kodlayıcılar:**
  - `indep` çözümlemede mDeBERTa, XLM-R'yi ortalama 14,7 F1 geçiyor.
  - XLM-R'nin yüksek SoftCons değeri, nadiren NEG demesinden kaynaklanıyor (NEG duyarlılığı %29;
    O1).
  - Başarı sırası EN > ES > EU > Karışık. Karışık track'te en zor kombinasyon es-eu.
- **NLI ön eğitimi** (`indep` F1 farkı): EN +3,2, ES +1,7, Karışık +1,3, EU −1,4 (Baskça NLI
  verisinde yok). `joint` ile HardCons'a ortalama +1,4.
- **Tutarlılık kaybı:**
  - Tutarsız çift oranı %2,5'ten %1,7'ye iniyor.
  - `indep` ile HardCons +1,6, SoftCons +2,7, F1 −0,5.
  - `joint`'in altında yalnızca +0,6 HardCons getirirken 0,8 F1 kaybettiriyor.
  - Sonuç: tutarlılığı çözümlemede zorlamak, eğitimde öğretmekten hem daha ucuz hem daha etkili.
- **Hata ayrıştırması** (mDeBERTa, `indep` → `joint`, tersine çevrilebilir altın çiftler):

  | Çıktı | indep | joint |
  |---|---|---|
  | İki yön de doğru | %77,2 | %80,2 |
  | En az bir yöne NEG denmiş | %13,2 | %11,3 |
  | Tutarsız | %2,5 | %0 |
  | Tutarlı ama yanlış | %7,1 | %8,5 |

  NEG F1 yalnızca ~54. Asıl zorluk ilişkinin yönünü bulmak değil, ilişkinin tersine çevrilebilir
  olup olmadığına karar vermek.
- **Aktarım** (`joint`, F1 / HardCons):

  | Eğitim | EN | ES | EU | Karışık |
  |---|---|---|---|---|
  | in-track | 80,3 / 84,5 | 77,9 / 81,1 | 76,7 / 78,8 | 73,5 / 76,6 |
  | EN only | 79,6 / 84,0 | 74,4 / 80,7 | 64,7 / 68,5 | 53,1 / 54,4 |
  | pooled | 80,8 / 84,8 | 78,7 / 83,6 | 77,0 / 81,5 | 74,2 / 77,7 |

  - EN only, İspanyolcada HardCons'u koruyor ama daha az NEG diyor (NEG duyarlılığı %42, in-track'te
    %59).
  - EU ve Karışık track'te ciddi düşüş var.
  - Pooled, tek model olarak en iyi HardCons'u veriyor (ortalama 81,9).

---

## 7. Rapor

**Dosyalar:**

- `report/main.tex` (EN, teslim edilen) ve `report/main_tr.tex`.
- Metinler `report/sections/` ve `report/sections_tr/` altında: `abstract`, `body`, `experiments`,
  `appendix`.
- Tablolar `report/tables*/` altında ve otomatik üretiliyor.
- Kaynaklar `report/references.bib` içinde.
- Derleme: `report/` içinde `tectonic -X compile main.tex --outdir build`.

**Yapı:**

1. Introduction
2. Task and Data
3. Related Work
4. System
5. Experimental Setup
6. Results
7. Work Plan and Task Division (finalde çıkacak)
8. Conclusion

Ardından Limitations ve ekler gelir:

- Ek A: seed başına değişkenlik.
- Ek B: aktarım sonuçlarının tamamı.
- Ek C: hiperparametreler.

Gövde tam 4 sayfa; Conclusion 4. sayfada bitiyor. Eklenen her şey için başka bir yerden kısaltmak
gerekiyor. EN ve TR metinler birbirinin aynası tutuluyor.

**Geri bildirim turları (20–21 Kasım; model yeniden eğitilmedi):**

- Ortak çözümleme `pair_id`'den bağımsız hale getirildi (ters satır metinden bulunuyor). Skorlar
  birebir aynı kaldı.
- Standart sapma örneklem std'ye (ddof=1) çevrildi.
- Tablo 3'e HardCons eklendi; tam aktarım tablosu Ek B'ye kondu.
- Kaynak beyanı ve görev sayfası bağlantısı eklendi.
- Görev dağılımı tablosu dengelendi.
- İkinci incelemede (`revize.md`, yalnızca yerelde) sayısal iddialar scriptle doğrulandı. Doğru
  olanlar uygulandı:
  - NEG duyarlılığı 42.
  - struct ile joint karşılaştırması.
  - Sınırlılıklara O2 asimetrisi ve 4 epoch sınırı.
  - "En iyi sistem" ifadeleri.

---

## 8. Final'e kadar yapılacaklar (raporun §7'sindeki plan)

**(i) NLI + pooled 3 seed ensemble ve her örneğin kendi tersiyle puanlanması (self-swap).**

- Eğitim: Bölüm 5.8'deki komut, seed 1–3 (koşu başına ~19 dk). Pooled koşular 4. epoch'ta tepe
  yaptığı için `--epochs 6` denenebilir.
- Kod değişikliği: Şu an ters girdi yalnızca dosyada varsa kullanılıyor. Self-swap için model, her
  örneğin ters girdisini kendisi de puanlamalı.
  - `train.py` sonunda her değerlendirme satırı için `text1↔text2` ve `text1_lang↔text2_lang`
    değiştirilmiş bir kopya oluşturun.
  - `predict_logp` ile puanlayın.
  - Sonucu `swaplogp_<split>_<track>.csv` dosyasına yazın (Bölüm 5.9'daki dosya adı tuzağına
    dikkat).
  - `decode` fonksiyonuna yeni bir mod ekleyin: her satır için
    `logp[i] + swaplogp[i][REV_PERM]`. Bu mod NEG örnekleri dahil her satıra uygulanır.
  - Ensemble'da olasılıklar seed'ler üzerinden ortalanır.
- Bu iş O2 asimetrisini ortadan kaldırıyor ve ortak çözümlemenin NEG örnekleri üzerindeki etkisini
  de ölçmeyi sağlıyor.

**(ii) NEG kararı.**

- **Kalibrasyon yeniden eğitim gerektirmiyor.** NEG logit'ine bir sabit b ekleyin. b'yi
  mevcut `logp_val_*.csv` dosyalarında val F1'i (ya da HardCons'u) en üst düzeye çıkaracak şekilde
  seçin, sonra `logp_dev_*.csv`'ye uygulayın.
- **Veri artırma eğitim gerektiriyor.** Ters çevrilmiş NEG örneklerini de NEG olarak ekleyin ve
  kayıp ağırlığını 0,5 verin. Bunun için `train.py`'de örnek başına ağırlık desteği gerekiyor.

**(iii) λ ∈ {0,1; 0,3}.** λ=1 sonuçları mevcut. Komut: `--cons_lambda 0.1` ile mdeberta, 4 track ×
3 seed. Bir λ değeri M3 Pro'da yaklaşık 1,5 saat sürüyor.

**(iv) Nitel hata analizi.** `pred_dev_*_joint.csv` dosyaları referansla karşılaştırılarak tipik
hata örnekleri çıkarılabilir, özellikle NEG ile tersine çevrilebilir etiketlerin karıştığı durumlar.
İsteğe bağlı olarak küçük bir açık LLM ile zero-shot `indep` ve `joint` karşılaştırması yapılabilir.

**Diğer adaylar:**

- Karışık ve pooled eğitimde 4'ten fazla epoch.
- Tabakalı val dilimi.
- LR zamanlama düzeltmesi (Bölüm 5.9).

**Önerilen sıra** (son tarih 28 Aralık):

1. (ii)'deki kalibrasyon: eğitim gerektirmiyor, dakikalar sürüyor.
2. (i): ana yeni sonuç.
3. Zaman kalırsa (iii).
4. (iv) için mevcut tahminler yeterli.

Final raporda §7 ve Tablo 4 çıkarılacak; yeni sonuçlar §6'ya ve Limitations'a işlenecek. Sunum da
28 Aralık'ta.

---

## 9. Ekip ve görev dağılımı (ara rapordaki Tablo 4)

| Üye | Kod / analiz | Plan maddesi | Yazdığı bölümler |
|---|---|---|---|
| Metin Ertekin Küçük | Puanlayıcı entegrasyonu, basit karşılaştırma sistemleri, hata analizi (Tablo 2) | (iv) | §1, §6 |
| Ertuğrul Şahin | Eğitim hattı, ortak çözümleme, deney koşuları | (i) | §4, §5, §7, §8 |
| Bekir Okudurlar | Kodlayıcılar, NLI aktarımı, tutarlılık kaybı | (iii) | §3, §6 |
| Mungunsarnai Tumurkhuu | Veri gözlemleri (O1/O2), diller arası aktarım (Tablo 3) | (ii) | §2, §6 |

---

## 10. Kararlar ve kısıtlar

- Dev = test. Model seçimi yalnızca train'in val diliminde yapılıyor.
- `struct` yalnızca tanı amaçlı; sistem olarak sunulmuyor.
- Organizatörlere O2 hakkında issue açılmayacak.
- LLM deneyi ara raporda atlandı; finalde isteğe bağlı.
- Raporda somut veri örneği verilmeyecek.
- Commit mesajlarına yapay zekâ asistanını ortak yazar olarak ekleyen `Co-Authored-By` satırı
  konmuyor.
- `revize.md` ve yerel HTML rehber git'e gitmiyor (`.gitignore`).

---

## 11. Dosya haritası

```
data/{train,dev}/                 resmi CSV'ler (participant_labeled, reference, submission_template)
third_party/dico-nli/             resmi puanlayıcı (GPL-3.0)
src/dico/common.py                etiketler, Rev, veri yükleme, val dilimi, ters satır arama, decode, score
src/train.py                      ince ayar → results/runs/<run>/ (+ --save_model → models/<run>/)
src/evaluate.py                   çözümleme + puanlama + seed ensemble
src/baselines.py                  basit karşılaştırma sistemleri
src/analysis.py                   hata ayrıştırması, NEG P/R/F1, dil kombinasyonları
src/make_tables.py                results/summary.md
src/make_latex.py                 report/tables*/ (rapor tabloları)
src/sanity_check.py               veri varsayımı kontrolleri ve istatistikler
scripts/run_{chain,main,extra}.sh deney sürücüleri (zsh)
results/runs/  results/logs/      54 koşunun log-olasılıkları, skorları ve logları
results/ensembles/                seed ensemble skorları
results/summary.md                bütün sonuç tablosu (ortalama ± std)
report/                           ACL LaTeX kaynakları ve build/main.pdf, build/main_tr.pdf
```
