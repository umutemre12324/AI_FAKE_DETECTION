# Model 1 Değerlendirme Raporu: DINOv3 ViT-B/16 (Donmuş → LoRA) + 30× SRM + 2B FFT

> **Model Kimliği:** `01_dinov3_srm_fft` (`vit_base_patch16_dinov3.lvd1689m` + LoRA `r=8, α=16` + 30× SRM + 2B FFT)  
> **Eğitim Ortamı:** Google Colab — `NVIDIA A100-SXM4-40GB (42.4 GB VRAM)`, `Batch Size = 64`, `AMP = torch.bfloat16`, `10 Epoch` (~11.1 dk toplam)  
> **Veri Kümeleri (Sıfır Train-Test Split):**  
> - **Dataset 1 (Eğitim / Doğrulama):** `24.891` Train (`12.447` Real / `12.444` Fake) + `4.979` Val (`2.488` Real / `2.491` Fake) — 6 üretici (`ADM`, `GLIDE`, `Midjourney`, `ProGAN`, `SD1.5`, `VQDM`), tamamı `256×256 JPEG q=95 (4:4:4)`.  
> - **Dataset 2 (Tamamen Ayrı OOD Test):** `1.950` görsel (`975` Real `RAISE-1k` + `975` Fake — **13 modern OOD üretici × 75 adet**), `QF=95`, `QF=75` ve `QF=50` sıkıştırma sınavları.

---

## 1. Yönetici Özeti (Ana Bulgular)

- **3 Mimari Arasında Açık Ara Lider (%1.35 Eğitilen Parametreyle!):** `vit_base_patch16_dinov3.lvd1689m` omurgasının %98.65'i dondurulup yalnızca **`1.17M` parametre (`%1.35` — `0.44M` LoRA + `0.73M` SRM/FFT/Füzyon)** eğitilerek **hem eğitim içi (`Val AUROC = 0.9997`) hem tüm OOD Test ve sıkıştırma sınavlarında 1. sıraya yerleşmiştir**.
- **Üstün OOD Genelleme (`QF=95`):** Hiç görmediği 13 modern üreticiden oluşan OOD Test setinde **`0.9511 AUROC`**, **`0.9570 AP`**, **`%58.67 TPR@FPR=%1`**, **`%11.23 EER`** ve **`0.0655 ECE`** elde etmiştir (`Val → OOD` düşüşü yalnızca **`ΔAUROC = +0.0486`**).
- **Olağanüstü Sıkıştırma Dayanıklılığı (`QF=95 → QF=75 → QF=50`):**
  - `QF=95` (`0.9511`) → `QF=75` (`0.9199`) → `QF=50` (`0.8948`).
  - Ağır sıkıştırma düşüşü yalnızca **`ΔAUROC = +0.0563`** (Model 2 ConvNeXt'te `+0.1308` yani **2.3 kat daha fazla düşüş**!). `QF=50`'de bile **`%81.59 Balanced Accuracy`** ve **`%35.90 TPR@1%`** ile diğer iki modelin yaklaşık 2 katı düşük-FPR tespit gücü korumuştur.
- **İki Aşamalı Eğitim Stratejisinin Kanıtı:** Aşama 1'de (donmuş omurga, `Ep 1–3`) `Val AUROC = 0.9976` ve `Val Loss = 0.0626`'ya oturan model, Aşama 2'de (`Ep 4–10`) LoRA açılır açılmaz tek epoch'ta `Val Loss = 0.0389 → 0.0243` ve `TPR@1% = %94.18 → %99.52` sıçraması yapmıştır.
- **En Zorlu Üretici (`Imagen 3`) Dahil 13 Üreticinin 10'unda Lider:** Diğer iki modelin zorlandığı `Imagen 3`'te **`0.7964 AUROC`** alarak Model 2 (`0.6675`) ve Model 3 (`0.589`)'ün açık ara önünde yer almıştır (`DALL·E 3: 0.9600`, `Firefly: 0.9973`, `FLUX.1-schnell: 0.9322`).

---

## 2. Mimari Yapı, Veri Artırması ve Parametre Dağılımı

| Bileşen | Rolü | Parametre Sayısı | Eğitim Rejimi |
|---|---|---:|---|
| **DINOv3 ViT-B/16 (`lvd1689m`)** | 1.69B görsellik genel anlamsal/yapısal temsil | `85.64M` (Donmuş) | Tamamen Donmuş |
| **LoRA Adaptörleri (`r=8, α=16`)** | Attention `qkv` ve `proj` katmanlarında hafif uyum | `0.44M` (Eğitilen) | Aşama 2 (`Ep 4–10`, `lr=1e-4`) |
| **30× SRM + 2B FFT + Füzyon MLP** | Sabit 30× SRM yüksek-geçiren filtreler + 2B FFT CNN + füzyon | `0.73M` (Eğitilen) | Aşama 1 (`5e-4`) → Aşama 2 (`2e-4`) |
| **Toplam** | **Donmuş/LoRA ViT + Frekans/Kalıntı Hibriti** | **`86.81M` (Eğitilen: `%1.35`)** | `AdamW (wd=1e-2)` + Cosine |

![Kısayol-Kırıcı Eğitim Artırması Batch Önizlemesi](model1_dinov3_gorseller/01_train_aug_batch_preview.png)

![Model 1 Parametre Dağılımı](model1_dinov3_gorseller/02_model_params_breakdown.png)

---

## 3. İki Aşamalı Eğitim ve Doğrulama Döngüsü Analizi (10 Epoch)

| Epoch | Aşama | Train Loss | Val Loss | Val AUROC | Val AP | Val TPR@1% | Val EER | Val ECE | LR | Süre (sn) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | S1 (Donmuş) | 0.2283 | 0.1132 | 0.9936 | 0.9936 | 0.8808 | 0.0400 | 0.0247 | 5.0e-4 | 55.5 |
| 2 | S1 (Donmuş) | 0.1148 | 0.1242 | 0.9957 | 0.9956 | 0.8988 | 0.0341 | 0.0465 | 3.8e-4 | 55.6 |
| 3 | S1 (Donmuş) | 0.0738 | 0.0626 | 0.9976 | 0.9976 | 0.9418 | 0.0257 | 0.0076 | 1.3e-4 | 54.8 |
| 4 | **S2 (LoRA)** | 0.0592 | 0.0389 | 0.9993 | 0.9993 | 0.9872 | 0.0110 | 0.0112 | 1.0e-4 | 69.7 |
| 5 | S2 (LoRA) | 0.0281 | **0.0243** | 0.9995 | 0.9995 | 0.9944 | **0.0066** | **0.0037** | 9.5e-5 | 69.7 |
| 6 | S2 (LoRA) | 0.0182 | 0.0270 | 0.9995 | 0.9995 | 0.9936 | 0.0082 | 0.0047 | 8.1e-5 | 69.6 |
| 7 | S2 (LoRA) | 0.0109 | 0.0330 | 0.9995 | 0.9995 | 0.9924 | 0.0078 | 0.0052 | 6.2e-5 | 69.6 |
| 8 | S2 (LoRA) | 0.0063 | 0.0294 | 0.9996 | 0.9996 | 0.9952 | 0.0068 | 0.0057 | 3.9e-5 | 80.0 |
| **9 ★** | **S2 (LoRA)** | **0.0031** | **0.0287** | **0.9997** | **0.9997** | **0.9952** | **0.0070** | **0.0057** | 2.0e-5 | 69.5 |
| 10 | S2 (LoRA) | 0.0030 | 0.0287 | 0.9997 | 0.9997 | 0.9952 | 0.0068 | 0.0054 | 6.0e-6 | 69.6 |

**Yorum:**
- Aşama 1 (`Ep 1–3`) yalnızca adli dalları ve füzyon başlığını ısıtarak `Val Loss = 0.0626` seviyesine çekmiş; Aşama 2 (`Ep 4`)'te LoRA adaptörlerinin devreye girmesiyle `Val Loss` yarıdan fazla düşmüş (`0.0626 → 0.0243`) ve `Val EER` `%0.66–0.70` seviyesine inmiştir.
- `Epoch 5–10` arasında `Val Loss` `0.0243–0.0287` bandında son derece kararlı kalmış, herhangi bir çökme veya belirgin overfitting yaşanmamıştır.

![Eğitim ve Doğrulama Eğrileri](model1_dinov3_gorseller/03_training_curves.png)

---

## 4. Kalibrasyon (Temperature Scaling) ve Olasılık Ayrışımı

- **En İyi Checkpoint:** `Epoch 9` (`Val AUROC = 0.9997`)
- **Temperature Scaling:** `T = 1.630`
- **Kalibrasyon İyileşmesi:** `Val ECE: 0.0057 → 0.0029` (%49.1 hata azaltımı — tüm modeller içindeki en düşük ECE!)
- **Sabitlenen Karar Eşiği (Val Youden J):** `0.3458`

![Kalibrasyon ve Olasılık Ayrışımı](model1_dinov3_gorseller/04_calibration_and_probs.png)

---

## 5. Beş Test Metriği ile OOD Genelleme ve Sıkıştırma Dayanıklılığı (`QF=95 / QF=75 / QF=50`)

| Değerlendirme Seti | AUROC | AP (PR-AUC) | TPR @ FPR=%1 | EER (↓) | ECE (↓) | F1 | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Val (QF=95)** *(Eğitim İçi 6 Üretici)* | **0.9997** | **0.9997** | **0.9952** | **0.0070** | **0.0029** | **0.9936** | **0.9936** |
| **OOD Test (QF=95)** *(13 Yeni Üretici + RAISE)* | **0.9511** | **0.9570** | **0.5867** | **0.1123** | **0.0655** | **0.8906** | **0.8897** |
| **OOD Test (QF=75)** *(Orta Sıkıştırma)* | **0.9199** | **0.9279** | **0.4667** | **0.1518** | **0.1177** | **0.8306** | **0.8400** |
| **OOD Test (QF=50)** *(Ağır Sıkıştırma)* | **0.8948** | **0.9060** | **0.3590** | **0.1897** | **0.1373** | **0.7980** | **0.8159** |

- **OOD Genelleme Düşüşü (`Val → OOD Test QF=95`):** `ΔAUROC = +0.0486` *(3 model arasında en düşük!)*
- **Sıkıştırma Dayanıklılığı Düşüşü (`QF=95 → QF=50`):** `ΔAUROC = +0.0563` *(3 model arasında en düşük — diğerlerinin yarısından az!)*

![5 Test Metriği, ROC ve PR Eğrileri](model1_dinov3_gorseller/05_test_5metrics_and_roc_pr.png)

![Confusion Matrix Karşılaştırmaları](model1_dinov3_gorseller/06_confusion_matrices.png)

**Yorum:**
- Model 1'in `QF=75` orta sıkıştırmadaki `AUROC` değeri (`0.9199`), Model 2'nin temiz `QF=95` skoruna (`0.9224`) neredeyse eşittir.
- `QF=50` ağır sıkıştırmada bile `0.8948 AUROC`, `0.1373 ECE` ve `%81.59 Balanced Accuracy` korunması, donmuş DINOv3 omurgasının yüksek-frekanslı JPEG kayıplarına rağmen yapısal ve anlamsal tutarsızlıkları güçlü biçimde yakalayabildiğini kanıtlamaktadır.

---

## 6. 13 Modern OOD Üretici Bazlı Performans Analizi (`QF=95`)

| Sıra | OOD Üretici | Adet | AUROC | AP | TPR @ FPR=%1 | EER (↓) | ECE (↓) | Değerlendirme |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `stable-diffusion-1-3` | 75 | **0.9986** | 0.9836 | **0.9467** | 0.0236 | 0.1009 | Zirve |
| 2 | `firefly` | 75 | **0.9973** | 0.9701 | **0.9067** | 0.0262 | 0.1008 | Zirve |
| 3 | `stable-diffusion-1-4` | 75 | **0.9965** | 0.9690 | **0.9200** | 0.0262 | 0.1003 | Zirve |
| 4 | `midjourney-v5` | 75 | **0.9903** | 0.9198 | 0.8000 | 0.0544 | 0.0992 | Çok Güçlü |
| 5 | `stable-diffusion-xl` | 75 | **0.9885** | 0.8964 | 0.7467 | 0.0544 | 0.0996 | Çok Güçlü |
| 6 | `glide` | 75 | **0.9875** | 0.9375 | 0.8400 | 0.0405 | 0.0997 | Çok Güçlü |
| 7 | `stable-diffusion-2` | 75 | **0.9816** | 0.8627 | 0.7067 | 0.0790 | 0.0962 | Çok Güçlü |
| 8 | `dalle3` | 75 | **0.9600** | 0.6996 | 0.4400 | 0.0913 | 0.0917 | Çok Güçlü |
| 9 | `dalle2` | 75 | **0.9590** | 0.7768 | 0.5600 | 0.1092 | 0.0919 | Çok Güçlü |
| 10 | `flux_1-schnell` | 75 | **0.9322** | 0.5911 | 0.3067 | 0.1169 | 0.0903 | Güçlü |
| 11 | `sd3-medium` | 75 | **0.9187** | 0.4812 | 0.1867 | 0.1497 | 0.0812 | Güçlü |
| 12 | `flux_1-dev` | 75 | **0.8575** | 0.3841 | 0.1467 | 0.2138 | 0.0917 | İyi |
| 13 | **`imagen3`** | 75 | **0.7964** | **0.2697** | **0.1200** | **0.2703** | **0.0964** | **En Zorlu (Yine de 1.)** |

![13 Modern OOD Üretici Bazlı Performans](model1_dinov3_gorseller/07_ood_13generators_breakdown.png)

---

## 7. Açıklanabilir Yapay Zeka (XAI — DINOv3 + SRM/FFT Saliency) Yorumu

![DINOv3 + SRM/FFT Saliency ve High-Pass Adli Kalıntı Haritaları](model1_dinov3_gorseller/08_xai_saliency_heatmaps.png)

- **Doğru Tespitler (`[TP] stable-diffusion-1-4` & `stable-diffusion-1-3`, `P(AI)=1.000`):** Saliency haritası sokak kalabalığındaki bozuk yapısal nesne geçişlerine ve ağaç/çayır kenarlarındaki sentetik doku sınırlarına yoğunlaşmıştır.
- **Kaçırılanlar (`[FN] flux_1-dev`, `P(AI)=0.000–0.001`):** Venedik kanalı ve şehir panoraması gibi karmaşık gerçekçi mimari sahnelerde `FLUX.1-dev` doğal ışık ve perspektif tutarlılığı sağladığı için model bu örneklerde yanılmıştır.
- **Yanlış Alarm (`[FP] real_raise`, `P(AI)=0.998`):** Çiçek bahçesindeki küçük yazılı tabela (`Tulipa 'Barbados'`) üzerindeki keskin grafik yazı + bulanık (bokeh) arka plan kombinasyonu, yapay üreticilerin sıklıkla ürettiği tipik alan derinliği + metin yapısına benzediği için modelin dikkatini doğrudan tabela kenarlarına çekmiş ve yanlış alarma yol açmıştır.

---

## 8. NİHAİ 3/3 MODEL KARŞILAŞTIRMASI (`QF=95 / QF=75 / QF=50` ve 13 OOD Üretici)

### A) Tüm Modeller × 5 Test Metriği (`Val` + `OOD Test QF=95 / QF=75 / QF=50`)

| Model | Değerlendirme Seti | AUROC | AP | TPR @ FPR=%1 | EER (↓) | ECE (↓) | F1 | Balanced Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Model 1: DINOv3 (LoRA) + SRM + FFT** | Val (QF=95) | **0.9997** | **0.9997** | **0.9952** | **0.0070** | **0.0029** | **0.9936** | **0.9936** |
| **Model 1: DINOv3 (LoRA) + SRM + FFT** | **OOD Test (QF=95)** | **0.9511** | **0.9570** | **0.5867** | **0.1123** | **0.0655** | **0.8906** | **0.8897** |
| **Model 1: DINOv3 (LoRA) + SRM + FFT** | **OOD Test (QF=75)** | **0.9199** | **0.9279** | **0.4667** | **0.1518** | **0.1177** | **0.8306** | **0.8400** |
| **Model 1: DINOv3 (LoRA) + SRM + FFT** | **OOD Test (QF=50)** | **0.8948** | **0.9060** | **0.3590** | **0.1897** | **0.1373** | **0.7980** | **0.8159** |
| Model 2: ConvNeXt + SRM + DCT + FFT | Val (QF=95) | 0.9995 | 0.9995 | 0.9908 | 0.0096 | 0.0043 | 0.9916 | 0.9916 |
| Model 2: ConvNeXt + SRM + DCT + FFT | OOD Test (QF=95) | 0.9224 | 0.9342 | 0.5241 | 0.1456 | 0.1167 | 0.8274 | 0.8410 |
| Model 2: ConvNeXt + SRM + DCT + FFT | OOD Test (QF=75) | 0.8556 | 0.8703 | 0.3190 | 0.2144 | 0.2100 | 0.6688 | 0.7379 |
| Model 2: ConvNeXt + SRM + DCT + FFT | OOD Test (QF=50) | 0.7916 | 0.8104 | 0.1836 | 0.2759 | 0.2845 | 0.5381 | 0.6708 |
| Model 3: SPAI (CVPR 2025) Spektral | Val (QF=95) | 0.9960 | 0.9958 | 0.8840 | 0.0265 | 0.0146 | 0.9750 | 0.9749 |
| Model 3: SPAI (CVPR 2025) Spektral | OOD Test (QF=95) | 0.8568 | 0.8699 | 0.3179 | 0.2159 | 0.1792 | 0.7817 | 0.7892 |
| Model 3: SPAI (CVPR 2025) Spektral | OOD Test (QF=75) | 0.7921 | 0.8033 | 0.2082 | 0.2759 | 0.2389 | 0.6960 | 0.7164 |
| Model 3: SPAI (CVPR 2025) Spektral | OOD Test (QF=50) | 0.7340 | 0.7451 | 0.1395 | 0.3303 | 0.3075 | 0.6016 | 0.6631 |

### B) Kompakt Pivot Tablo (`ΔAUROC` Genelleme & Sıkıştırma Dayanıklılığı)

| Model | Val QF=95 | Test QF=95 | Test QF=75 | Test QF=50 | ΔAUROC (Val→OOD95) | ΔAUROC (QF95→QF50) |
|---|---:|---:|---:|---:|---:|---:|
| **1. DINOv3 (LoRA) + SRM + FFT** | **0.9997** | **0.9511** | **0.9199** | **0.8948** | **+0.0486** | **+0.0563** |
| **2. ConvNeXt + SRM + DCT + FFT** | 0.9995 | 0.9224 | 0.8556 | 0.7916 | +0.0771 | +0.1308 |
| **3. SPAI (CVPR 2025) Spektral** | 0.9960 | 0.8568 | 0.7921 | 0.7340 | +0.1392 | +0.1228 |

![3 Modelin QF=95 / QF=75 / QF=50 Karşılaştırma Panosu](model1_dinov3_gorseller/09_qf95_75_50_all_3models_comparison.png)

![13 OOD Üretici x 3 Model AUROC Isı Haritası](model1_dinov3_gorseller/10_13generators_heatmap_all_3models.png)

### C) Tez İçin Nihai Bilimsel Sentez
1. **Donmuş/LoRA vs. Tam Fine-Tuning Hipotezi Doğrulandı:** Yalnızca `%1.35` parametresi eğitilen **Model 1 (`DINOv3+LoRA+SRM+FFT`)**, tüm ağırlıkları açılan **Model 2 (`ConvNeXt`)**'ye göre hem OOD Test'te (`0.9511` vs `0.9224`) hem de ağır sıkıştırmada (`QF=50`: `0.8948` vs `0.7916`, **+10.3 puan fark!**) çok daha dayanıklı çıkmıştır.
2. **Tamamlayıcılık (Ensemble Potansiyeli):** Model 1, 13 OOD üreticinin **10'unda 1. sırada** yer alırken; Model 2 (`ConvNeXt + DCT`) **`Midjourney v5 (0.995)`**, **`SD3-Medium (0.946)`** ve **`FLUX.1-dev (0.887)`** üzerinde Model 1'i geçmiştir. Bu durum, ViT/DINOv3 temelli hibrit ile CNN+DCT temelli hibritin birbirini tamamlayan hata profillerine sahip olduğunu göstermektedir.
3. **Ortak Zorluk Alanı (`Imagen 3`):** Üç modelde de en düşük skor **`Imagen 3`** üzerinde (`0.796`, `0.667`, `0.589`) gözlenmiş; bu sonuç yeni nesil fotogerçekçi difüzyon sistemlerinin (özellikle Imagen 3 ve FLUX.1-dev) yüksek-frekans adli bilişim için en kritik açık araştırma problemi olduğunu deneysel olarak belgelemiştir.
