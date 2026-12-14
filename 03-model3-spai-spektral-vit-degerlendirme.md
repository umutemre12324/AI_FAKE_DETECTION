# Model 3 Değerlendirme Raporu: SPAI (CVPR 2025) Spektral-Uzamsal ViT-B/16

> **Model Kimliği:** `03_spai_spectral_vit` (`vit_base_patch16_224.mae` + 2B FFT Spektral Ayrıştırma + Spectral Reconstruction Similarity + Spectral Context Attention)  
> **Eğitim Ortamı:** Google Colab — `NVIDIA A100-SXM4-40GB (42.4 GB VRAM)`, `Batch Size = 64`, `AMP = torch.bfloat16`, `10 Epoch` (~12.9 dk toplam)  
> **Veri Kümeleri (Sıfır Train-Test Split):**  
> - **Dataset 1 (Eğitim / Doğrulama):** `24.891` Train (`12.447` Real / `12.444` Fake) + `4.979` Val (`2.488` Real / `2.491` Fake) — 6 üretici (`ADM`, `GLIDE`, `Midjourney`, `ProGAN`, `SD1.5`, `VQDM`), tamamı `256×256 JPEG q=95 (4:4:4)`.  
> - **Dataset 2 (Tamamen Ayrı OOD Test):** `1.950` görsel (`975` Real `RAISE-1k` + `975` Fake — **13 modern OOD üretici × 75 adet**), `QF=95`, `QF=75` ve `QF=50` sıkıştırma sınavları.

---

## 1. Yönetici Özeti (Ana Bulgular)

- **Sıfır Overfitting & Mükemmel Doğal Kalibrasyon:** Hafif `Label Smoothing (0.03)` + `Dropout (0.35)` + `Weight Decay (2e-2)` ve son 4 ViT bloğu fine-tuning dengesiyle `Train Loss (0.0858)` ve `Val Loss (0.0964)` arasında **yalnızca `+0.0106` fark** oluşmuştur (10 epoch'un tamamı yeşil genelleme bölgesinde!). Temperature Scaling neredeyse gerekmeden (`T = 1.023`) **`Val ECE = 0.0049`** seviyesine ulaşmıştır.
- **Eğitim İçi Güçlü Performans (`Val QF=95`):** **`AUROC = 0.9956`**, **`AP = 0.9953`**, **`TPR@FPR=%1 = %90.77`** *(Epoch 9'da `%91.57`)*, **`EER = %2.69`**, **`Balanced Acc = %97.41`**.
- **OOD Genelleme ve Sıkıştırma Dayanıklılığı (`QF=95 → QF=75 → QF=50`):**
  - `QF=95` (`0.8559`) → `QF=75` (`0.7953`) → `QF=50` (`0.7426`).
  - Basit `CPU 2B FFT` tabanının (`0.4604`) **+39.5 puan** üzerindedir ve `DALL·E 3` üzerinde **`0.9154 AUROC`** ile Model 2 (`0.9083`)'yi geride bırakmıştır.
  - Göreli sıkıştırma düşüşü **`ΔAUROC (QF=95→QF=50) = +0.1133`** olup, Model 2 (`+0.1308`)'den daha yataydır; ancak başlangıç OOD skoru (`0.8559`) ve düşük-FPR hassasiyeti (`TPR@1% = %16.00`) Model 1 (`DINOv3+LoRA`, `0.9511`) ve Model 2 (`ConvNeXt`, `0.9224`)'nin gerisinde kalmıştır.
- **Neden Model 1 ve Model 2'nin Gerisinde Kaldı? (Önemli Bilimsel Bulgu):** SPAI mimarisinin orijinal makalesindeki gücü, milyonlarca gerçek görüntü üzerinde 35 epoch yapılan *Masked Spectral Pre-training* aşamasından gelir. Standart MAE omurgası üzerine yalnızca 10 epoch denetimli fine-tuning yapıldığında, DINOv3'ün (1.69B görsellik) ve ConvNeXt-IN22k+SRM+DCT'nin uzamsal-doku zenginliğine kıyasla yeni Flow-Matching üreticilerinde (`FLUX.1`, `Imagen 3`) daha fazla zorlanmaktadır.

---

## 2. Mimari Yapı, Veri Artırması ve Parametre Dağılımı

| Bileşen | Rolü | Parametre Sayısı | Öğrenme Oranı (LR) |
|---|---|---:|---|
| **ViT-B/16 MAE (İlk 8 Blok)** | Temel öz-denetlemeli yama temsili | `57.45M` (Donmuş) | `0` |
| **ViT-B/16 MAE (Son 4 Blok + Norm)** | Orijinal, Alçak ve Yüksek frekans yama kodlayıcı | `28.35M` (Eğitilen) | `3e-5` (Cosine) |
| **SPAI SCA + Spektral CNN Başlığı** | Spectral Context Attention + Spektral Benzerlik + 2B FFT CNN | `3.22M` (Eğitilen) | `2e-4` (Cosine) |
| **Toplam** | **Spektral-Uzamsal ViT Hibriti** | **`89.02M` (Eğitilen: `%35.5`)** | `AdamW (wd=2e-2, ls=0.03)` |

![Kısayol-Kırıcı Eğitim Artırması Batch Önizlemesi](model3_spai_gorseller/01_train_aug_batch_preview.png)

![Model 3 Parametre Dağılımı](model3_spai_gorseller/02_model_params_breakdown.png)

---

## 3. Eğitim ve Doğrulama Döngüsü Analizi (10 Epoch — Sıfır Overfitting)

| Epoch | Train Loss | Val Loss | Val AUROC | Val AP | Val TPR@1% | Val EER | Val ECE | LR | Süre (sn) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3301 | 0.2765 | 0.9878 | 0.9879 | 0.7828 | 0.0558 | 0.1093 | 3.0e-5 | 66.5 |
| 2 | 0.2003 | 0.1184 | 0.9935 | 0.9934 | 0.8487 | 0.0394 | 0.0268 | 2.9e-5 | 63.4 |
| 3 | 0.1586 | 0.1148 | 0.9941 | 0.9941 | 0.8663 | 0.0370 | 0.0215 | 2.7e-5 | 73.4 |
| 4 | 0.1328 | 0.1013 | 0.9951 | 0.9950 | 0.8980 | 0.0341 | 0.0127 | 2.4e-5 | 73.4 |
| 5 | 0.1181 | 0.1234 | 0.9945 | 0.9949 | 0.8788 | 0.0277 | 0.0263 | 2.0e-5 | 63.4 |
| 6 | 0.1055 | 0.0975 | 0.9954 | 0.9954 | 0.9133 | 0.0285 | 0.0146 | 1.6e-5 | 63.5 |
| 7 | 0.0963 | **0.0959** | 0.9955 | 0.9945 | 0.9049 | 0.0273 | 0.0099 | 1.1e-5 | 63.3 |
| 8 | 0.0932 | 0.1011 | 0.9948 | 0.9947 | 0.8944 | 0.0297 | **0.0061** | 7.0e-6 | 63.4 |
| 9 | 0.0883 | 0.1049 | 0.9952 | 0.9952 | **0.9157** | **0.0253** | 0.0139 | 4.0e-6 | 174.0 |
| **10 ★** | **0.0858** | **0.0964** | **0.9956** | **0.9953** | **0.9077** | **0.0269** | **0.0061** | 2.0e-6 | 73.5 |

**Yorum:**
- İlk denemede 5. epoch sonrası `+0.135`'e fırlayan `Val Loss - Train Loss` farkı, dengeli düzenlileştirme (`LABEL_SMOOTHING=0.03`, `Dropout=0.35`, `wd=2e-2`) ile **10 epoch boyunca `≤ +0.016`** (tamamı yeşil!) aralığında tutulmuştur.
- `Val ECE` 1. epoch'taki `0.1093` değerinden 10. epoch'ta **`0.0061`** seviyesine inmiştir.

![Eğitim ve Doğrulama Eğrileri](model3_spai_gorseller/03_training_curves.png)

---

## 4. Kalibrasyon (Temperature Scaling) ve Olasılık Ayrışımı

- **En İyi Checkpoint:** `Epoch 10` (`Val AUROC = 0.9956`)
- **Temperature Scaling:** `T = 1.023` *(Label Smoothing sayesinde doğuştan kalibre!)*
- **Kalibrasyon İyileşmesi:** `Val ECE: 0.0061 → 0.0049`
- **Sabitlenen Karar Eşiği (Val Youden J):** `0.5697`

![Kalibrasyon ve Olasılık Ayrışımı](model3_spai_gorseller/04_calibration_and_probs.png)

---

## 5. Beş Test Metriği ile OOD Genelleme ve Sıkıştırma Dayanıklılığı (`QF=95 / QF=75 / QF=50`)

| Değerlendirme Seti | AUROC | AP (PR-AUC) | TPR @ FPR=%1 | EER (↓) | ECE (↓) | F1 | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Val (QF=95)** *(Eğitim İçi 6 Üretici)* | **0.9956** | **0.9953** | **0.9077** | **0.0269** | **0.0049** | **0.9741** | **0.9741** |
| **OOD Test (QF=95)** *(13 Yeni Üretici + RAISE)* | **0.8559** | **0.8608** | **0.1600** | **0.2144** | **0.1749** | **0.7658** | **0.7821** |
| **OOD Test (QF=75)** *(Orta Sıkıştırma)* | 0.7953 | 0.7951 | 0.1128 | 0.2708 | 0.2440 | 0.6632 | 0.7031 |
| **OOD Test (QF=50)** *(Ağır Sıkıştırma)* | 0.7426 | 0.7402 | 0.1015 | 0.3231 | 0.2973 | 0.5658 | 0.6497 |

- **OOD Genelleme Düşüşü (`Val → OOD Test QF=95`):** `ΔAUROC = +0.1397`
- **Sıkıştırma Dayanıklılığı Düşüşü (`QF=95 → QF=50`):** `ΔAUROC = +0.1133`

![5 Test Metriği, ROC ve PR Eğrileri](model3_spai_gorseller/05_test_5metrics_and_roc_pr.png)

![Confusion Matrix Karşılaştırmaları](model3_spai_gorseller/06_confusion_matrices.png)

---

## 6. 13 Modern OOD Üretici Bazlı Performans Analizi (`QF=95`)

| Sıra | OOD Üretici | Adet | AUROC | AP | TPR @ FPR=%1 | EER (↓) | ECE (↓) | Değerlendirme |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `midjourney-v5` | 75 | **0.9597** | 0.6535 | 0.2800 | 0.1072 | 0.1494 | Çok Güçlü |
| 2 | `stable-diffusion-1-4` | 75 | **0.9463** | 0.6115 | 0.2000 | 0.1200 | 0.1463 | Güçlü |
| 3 | `stable-diffusion-1-3` | 75 | **0.9349** | 0.5721 | 0.2267 | 0.1267 | 0.1450 | Güçlü |
| 4 | `stable-diffusion-xl` | 75 | **0.9217** | 0.5498 | 0.2267 | 0.1738 | 0.1425 | Güçlü |
| 5 | **`dalle3`** | 75 | **0.9154** | 0.5454 | 0.2400 | 0.1754 | 0.1393 | **Güçlü (Model 2'yi Geçti!)** |
| 6 | `glide` | 75 | **0.9154** | 0.5495 | 0.2267 | 0.1451 | 0.1423 | Güçlü |
| 7 | `stable-diffusion-2` | 75 | **0.9074** | 0.4926 | 0.1733 | 0.1621 | 0.1400 | Güçlü |
| 8 | `firefly` | 75 | **0.9008** | 0.4645 | 0.1467 | 0.1728 | 0.1400 | Güçlü |
| 9 | `sd3-medium` | 75 | 0.8033 | 0.3088 | 0.1200 | 0.2672 | 0.1415 | Orta |
| 10 | `dalle2` | 75 | 0.8011 | 0.2353 | 0.0133 | 0.2641 | 0.1397 | Orta |
| 11 | `flux_1-dev` | 75 | 0.7749 | 0.2914 | 0.1200 | 0.3077 | 0.1450 | Zayıf-Orta |
| 12 | `flux_1-schnell` | 75 | 0.7447 | 0.2707 | 0.0800 | 0.3328 | 0.1507 | Zayıf-Orta |
| 13 | **`imagen3`** | 75 | **0.6017** | **0.1393** | **0.0267** | **0.4497** | **0.1642** | **Kırılma Noktası** |

![13 Modern OOD Üretici Bazlı Performans](model3_spai_gorseller/07_ood_13generators_breakdown.png)

---

## 7. Açıklanabilir Yapay Zeka (XAI — SPAI Spectral Context Attention) Yorumu

![SPAI Spectral Attention ve High-Pass Adli Kalıntı Haritaları](model3_spai_gorseller/08_xai_spectral_attention_heatmaps.png)

- **Doğru Tespitler (`[TP] sd3-medium` & `stable-diffusion-2`, `P(AI)=0.986`):** Spectral Context Attention, çimen/gölge geçişindeki anormal yüksek frekanslı gürültü ve homojen gri duvardaki sentetik spektral doku noktalarına odaklanmıştır.
- **Kaçırılanlar (`[FN] imagen3` & `sd3-medium`, `P(AI)=0.015`):** `Imagen 3` gökyüzü/bulut fotoğrafı ile `SD3-Medium` tabela metninde yüksek frekanslı kenar yapısı doğal fotoğraf spektrumuna çok benzediği için model bunları gerçek sınıfa atmıştır.
- **Doğru Gerçek (`[TN] real_raise`, `P(AI)=0.013`):** Yoğun taş yazıt üzerindeki yüksek frekanslı gerçek kamera dokusunu doğru biçimde gerçek olarak tanımıştır.
- **Yanlış Alarm (`[FP] real_raise`, `P(AI)=0.985`):** Düz boyalı turuncu bina cephesi + temiz gökyüzü sahnesinde düşük dokulu duvar yüzeyi yanlış pozitif üretmiştir.

---

## 8. GÜNCEL 3/3 NİHAİ MODEL KARŞILAŞTIRMASI (`QF=95 / QF=75 / QF=50` ve 13 OOD Üretici)

| Model | Val QF=95 AUROC | Test QF=95 AUROC | Test QF=75 AUROC | Test QF=50 AUROC | Test QF=95 TPR@1% | Test QF=50 TPR@1% | ΔAUROC (Val→OOD95) | ΔAUROC (95→50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. DINOv3 (LoRA) + SRM + FFT** | **0.9997** | **0.9511** | **0.9199** | **0.8948** | **0.5867** | **0.3590** | **+0.0486** | **+0.0563** |
| **2. ConvNeXt + SRM + DCT + FFT** | 0.9995 | 0.9224 | 0.8556 | 0.7916 | 0.5241 | 0.1836 | +0.0771 | +0.1308 |
| **3. SPAI (CVPR 2025) Spektral** | 0.9956 | 0.8559 | 0.7953 | 0.7426 | 0.1600 | 0.1015 | +0.1397 | +0.1133 |

![3 Modelin Güncel QF=95 / QF=75 / QF=50 Karşılaştırma Panosu](model3_spai_gorseller/09_qf95_75_50_all_3models_comparison.png)

![13 OOD Üretici x 3 Model Güncel AUROC Isı Haritası](model3_spai_gorseller/10_13generators_heatmap_all_3models.png)
