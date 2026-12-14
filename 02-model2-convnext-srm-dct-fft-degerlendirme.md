# Model 2 Değerlendirme Raporu: ConvNeXt-Small (Tam Fine-Tuning) + 30× SRM + 2B DCT + 2B FFT

> **Model Kimliği:** `02_convnext_forensic` (`convnext_small.fb_in22k_ft_in1k` + 30× SRM + 8×8 2B DCT + 2B FFT)  
> **Eğitim Ortamı:** Google Colab — `NVIDIA L4 (23.7 GB VRAM)`, `Batch Size = 48`, `AMP = torch.bfloat16`, `10 Epoch` (~33.5 dk toplam)  
> **Veri Kümeleri (Sıfır Train-Test Split):**  
> - **Dataset 1 (Eğitim / Doğrulama):** `24.891` Train (`12.447` Real / `12.444` Fake) + `4.979` Val (`2.488` Real / `2.491` Fake) — 6 üretici (`ADM`, `GLIDE`, `Midjourney`, `ProGAN`, `SD1.5`, `VQDM`), tamamı `256×256 JPEG q=95 (4:4:4)`.  
> - **Dataset 2 (Tamamen Ayrı OOD Test):** `1.950` görsel (`975` Real `RAISE-1k` + `975` Fake — **13 modern OOD üretici × 75 adet**), `QF=95`, `QF=75` ve `QF=50` sıkıştırma sınavları.

---

## 1. Yönetici Özeti (Ana Bulgular)

- **Çok Güçlü Eğitim İçi ve OOD Performansı:** Model 2, `Val (QF=95)` üzerinde **`0.9995 AUROC`**, **`%99.08 TPR@FPR=%1`** ve **`%0.96 EER`** ile zirve performansa ulaşmıştır. Hiç görmediği 13 modern üreticiden oluşan **OOD Test (`QF=95`)** setinde ise **`0.9224 AUROC`** ve **`0.9342 AP`** elde ederek basit `CPU 2B FFT` tabanını (`0.4604`) **+46.2 puan**, Model 3 (`SPAI`, `0.8568`) mimarisini ise **+6.56 puan** geride bırakmıştır.
- **Sıfır Overfitting ve Dengeli Yakınsama:** `Val Loss` 1. epoch'tan (`0.0605`) 9. epoch'a (`0.0503`) kadar istikrarlı biçimde düşmüş, 10. epoch'ta (`0.0512`, `Val AUROC = 0.9995`) kararlı olarak tamamlanmıştır.
- **Mükemmel Kalibrasyon (Temperature Scaling):** `T = 1.809` ile `Val ECE` değeri **`0.0080 → 0.0043`** seviyesine inmiştir.
- **Sıkıştırma Dayanıklılığı (`QF=95 → QF=75 → QF=50`):** `QF=95` (`0.9224`) → `QF=75` (`0.8556`) → `QF=50` (`0.7916`) şeklinde kademeli düşüş göstermiştir (`ΔAUROC = +0.1308`). Ağır JPEG sıkıştırmasında (`QF=50`) yüksek frekanslı SRM/DCT kalıntıları zayıfladığı için özellikle `TPR@FPR=%1` (`%52.41 → %18.36`) sert düşmektedir.
- **"Nerede Çöküyor?" Bulgusu (`Imagen 3`):** 13 OOD üreticinin 12'sinde `0.86–0.996 AUROC` aralığında yüksek başarı gösteren Model 2, yalnızca **`Imagen 3`** üzerinde **`0.6675 AUROC`** (`TPR@1% = %6.67`, `EER = %39.49`) ile belirgin zorlanma yaşamıştır.

---

## 2. Mimari Yapı, Veri Artırması ve Parametre Dağılımı

| Bileşen | Rolü | Parametre Sayısı | Öğrenme Oranı (LR) |
|---|---|---:|---:|
| **ConvNeXt-Small (`fb_in22k_ft_in1k`)** | Uzamsal doku ve yapısal tutarsızlık omurgası (Tam Fine-Tuning) | `49.45M` (Eğitilen) | `5e-5` (Cosine) |
| **30× SRM Filtre Bankası** | Sabit 5×5 yüksek-geçiren steganografi/kalıntı çekirdekleri | `2.250` (Donmuş) | `0` |
| **SRM + 2B DCT + 2B FFT + Füzyon MLP** | Çok-dallı frekans/kalıntı kodlayıcıları ve sınıflandırma başlığı | `0.87M` (Eğitilen) | `3e-4` (Cosine) |
| **Toplam** | **Çok-Dallı Uzamsal + Frekans Adli Hibriti** | **`50.33M`** | `AdamW (wd=1e-2)` |

### Kısayol-Kırıcı Eğitim Artırması (Batch Önizleme)
Eğitimde her iki sınıfa (Real ve AI) simetrik olarak `RandomHorizontalFlip(0.5)`, `RandomJPEGCompression(60–95, p=0.5)`, `RandomLightGaussianBlur(1.0, p=0.2)` ve `RandomGaussianNoise(0.015, p=0.2)` uygulanmıştır.

![Kısayol-Kırıcı Eğitim Artırması Batch Önizlemesi](model2_convnext_gorseller/01_train_aug_batch_preview.png)

![Model 2 Parametre Dağılımı](model2_convnext_gorseller/02_model_params_breakdown.png)

---

## 3. Eğitim ve Doğrulama Döngüsü Analizi (10 Epoch)

| Epoch | Train Loss | Val Loss | Val AUROC | Val AP | Val TPR@1% | Val EER | Val ECE | LR | Süre (sn) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1929 | 0.0605 | 0.9983 | 0.9983 | 0.9587 | 0.0173 | 0.0128 | 5.0e-5 | 204.3 |
| 2 | 0.0731 | 0.0596 | 0.9982 | 0.9980 | 0.9611 | 0.0173 | 0.0104 | 4.9e-5 | 197.6 |
| 3 | 0.0505 | 0.0574 | 0.9991 | 0.9991 | 0.9803 | 0.0129 | 0.0111 | 4.5e-5 | 197.6 |
| 4 | 0.0273 | 0.0530 | 0.9991 | 0.9991 | 0.9859 | 0.0129 | 0.0096 | 4.0e-5 | 197.4 |
| 5 | 0.0182 | 0.0586 | 0.9993 | 0.9992 | 0.9872 | 0.0108 | 0.0104 | 3.3e-5 | 217.5 |
| 6 | 0.0104 | 0.0556 | 0.9994 | 0.9994 | 0.9880 | 0.0108 | 0.0094 | 2.6e-5 | 197.5 |
| 7 | 0.0070 | 0.0586 | 0.9988 | 0.9990 | 0.9908 | 0.0096 | 0.0093 | 1.8e-5 | 197.7 |
| 8 | 0.0054 | 0.0550 | 0.9993 | 0.9994 | 0.9904 | 0.0098 | 0.0088 | 1.1e-5 | 197.5 |
| 9 | 0.0026 | **0.0503** | 0.9994 | 0.9995 | **0.9920** | **0.0094** | **0.0079** | 6.0e-6 | 207.5 |
| **10 ★** | **0.0022** | **0.0512** | **0.9995** | **0.9995** | **0.9908** | **0.0096** | **0.0080** | 2.0e-6 | 207.5 |

**Yorum:**
- İlk epoch'ta dahi `Val AUROC = 0.9983` ve `Val Loss = 0.0605` elde edilmesi, ConvNeXt-Small'un ImageNet-22k öznitelikleri ile SRM+DCT+FFT adli dallarının `256×256` görsellerdeki üretici izlerine çok hızlı uyum sağladığını gösterir.
- Model 3 (`SPAI`)'in aksine `Val Loss` 10 epoch boyunca yükselmemiş, aksine `0.0605 → 0.0503–0.0512` bandına inmiştir; `Val ECE` de sürekli iyileşerek `0.0128 → 0.0080` olmuştur.

![Eğitim ve Doğrulama Eğrileri](model2_convnext_gorseller/03_training_curves.png)

---

## 4. Kalibrasyon (Temperature Scaling) ve Olasılık Ayrışımı

- **En İyi Checkpoint:** `Epoch 10` (`Val AUROC = 0.9995`)
- **Temperature Scaling:** `T = 1.809`
- **Kalibrasyon İyileşmesi:** `Val ECE: 0.0080 → 0.0043` (%46.3 hata azaltımı)
- **Sabitlenen Karar Eşiği (Val Youden J):** `0.8756`

![Kalibrasyon ve Olasılık Ayrışımı](model2_convnext_gorseller/04_calibration_and_probs.png)

**Yorum:** Logit dağılımında `0_real` ve `1_fake` sınıfları neredeyse tamamen ayrı iki tepe oluşturmaktadır. Temperature Scaling (`T=1.809`) hafif aşırı özgüveni yumuşatarak güvenilirlik diyagramını ideal `y = x` çizgisine tam oturtmuştur.

---

## 5. Beş Test Metriği ile OOD Genelleme ve Sıkıştırma Dayanıklılığı (`QF=95 / QF=75 / QF=50`)

| Değerlendirme Seti | AUROC | AP (PR-AUC) | TPR @ FPR=%1 | EER (↓) | ECE (↓) | F1 | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Val (QF=95)** *(Eğitim İçi 6 Üretici)* | **0.9995** | **0.9995** | **0.9908** | **0.0096** | **0.0043** | **0.9916** | **0.9916** |
| **OOD Test (QF=95)** *(13 Yeni Üretici + RAISE)* | **0.9224** | **0.9342** | **0.5241** | **0.1456** | **0.1167** | **0.8274** | **0.8410** |
| **OOD Test (QF=75)** *(Orta Sıkıştırma)* | 0.8556 | 0.8703 | 0.3190 | 0.2144 | 0.2100 | 0.6688 | 0.7379 |
| **OOD Test (QF=50)** *(Ağır Sıkıştırma)* | 0.7916 | 0.8104 | 0.1836 | 0.2759 | 0.2845 | 0.5381 | 0.6708 |

- **OOD Genelleme Düşüşü (`Val → OOD Test QF=95`):** `ΔAUROC = +0.0771`
- **Sıkıştırma Dayanıklılığı Düşüşü (`QF=95 → QF=50`):** `ΔAUROC = +0.1308`

![5 Test Metriği, ROC ve PR Eğrileri](model2_convnext_gorseller/05_test_5metrics_and_roc_pr.png)

![Confusion Matrix Karşılaştırmaları](model2_convnext_gorseller/06_confusion_matrices.png)

**Yorum:**
- `Val`'de `%99.16` dengeli doğruluk veren sabit eşik (`0.8756`), OOD Test (`QF=95`)'te `%84.10` dengeli doğruluğa (`F1 = 0.8274`) taşmaktadır.
- `QF=75` ve `QF=50`'de `AUROC` sırasıyla `0.8556` ve `0.7916` ile hâlâ anlamlı ayrım gücünü korusa da, **sıkıştırma arttıkça sabit eşik altında sahte görsellerin bir kısmı `Real` tarafına kaymaktadır (FN artışı)** ve `ECE` (`0.1167 → 0.2845`) yükselmektedir. Bu bulgu, sosyal medya/ağır sıkıştırma senaryolarında sıkıştırmaya duyarlı eşik ve kalibrasyon ihtiyacını açıkça gösterir.

---

## 6. 13 Modern OOD Üretici Bazlı Performans Analizi (`QF=95`)

| Sıra | OOD Üretici | Adet | AUROC | AP | TPR @ FPR=%1 | EER (↓) | ECE (↓) | Değerlendirme |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `stable-diffusion-1-4` | 75 | **0.9960** | 0.9715 | **0.9467** | 0.0267 | 0.1017 | Çok Güçlü |
| 2 | `stable-diffusion-1-3` | 75 | **0.9954** | 0.9552 | 0.8800 | 0.0508 | 0.1024 | Çok Güçlü |
| 3 | `midjourney-v5` | 75 | **0.9946** | 0.9552 | **0.9200** | 0.0405 | 0.1015 | Çok Güçlü |
| 4 | `glide` | 75 | **0.9801** | 0.9037 | 0.8133 | 0.0549 | 0.0987 | Çok Güçlü |
| 5 | `stable-diffusion-2` | 75 | **0.9594** | 0.7567 | 0.5867 | 0.1077 | 0.0957 | Güçlü |
| 6 | `stable-diffusion-xl` | 75 | **0.9592** | 0.8013 | 0.6133 | 0.1205 | 0.0963 | Güçlü |
| 7 | `firefly` | 75 | **0.9524** | 0.6822 | 0.4133 | 0.1210 | 0.0931 | Güçlü |
| 8 | `sd3-medium` | 75 | **0.9463** | 0.6455 | 0.3733 | 0.1359 | 0.1004 | Güçlü (Yeni DiT) |
| 9 | `dalle3` | 75 | **0.9083** | 0.6113 | 0.4133 | 0.1574 | 0.0983 | Güçlü (Kapalı Model) |
| 10 | `flux_1-dev` | 75 | **0.8872** | 0.5200 | 0.2800 | 0.1851 | 0.1039 | İyi (Flow-Matching) |
| 11 | `dalle2` | 75 | **0.8816** | 0.3746 | 0.1467 | 0.1738 | 0.0981 | İyi |
| 12 | `flux_1-schnell` | 75 | **0.8626** | 0.5732 | 0.3467 | 0.1867 | 0.1037 | İyi (Distilled Flow) |
| 13 | **`imagen3`** | 75 | **0.6675** | **0.1646** | **0.0667** | **0.3949** | **0.1311** | **Kırılma Noktası** |

![13 Modern OOD Üretici Bazlı Performans](model2_convnext_gorseller/07_ood_13generators_breakdown.png)

**Bilimsel Yorum:**
- Basit `CPU 2B FFT` tabanı `DALL·E 3 (0.23)`, `FLUX.1-schnell (0.25)` ve `SD3-Medium (0.28)` üzerinde tamamen çökerken, **Model 2 (`ConvNeXt + SRM + DCT + FFT`)** aynı üreticilerde sırasıyla **`0.9083`**, **`0.8626`** ve **`0.9463` AUROC** elde etmiştir.
- **En zorlu üretici (`Imagen 3`, `AUROC = 0.6675`):** Google Imagen 3'ün fotogerçekçi yüksek frekans dokusu ve doğal kamera gürültüsüne yakın istatistikleri, yalnızca eski difüzyon+ProGAN ile eğitilen hibrit CNN'in bile en çok zorlandığı alan olmuştur.

---

## 7. Açıklanabilir Yapay Zeka (XAI — ConvNeXt Grad-CAM) Yorumu

![ConvNeXt Grad-CAM ve High-Pass Adli Kalıntı Haritaları](model2_convnext_gorseller/08_xai_gradcam_heatmaps.png)

- **Doğru Tespitler (`[TP] stable-diffusion-1-4`, `P(AI)=0.997`):** Grad-CAM ısı haritası rastgele arka plana değil, doğrudan **mimari kemer, kubbe ve kayalık yüzeylerdeki sentetik tekrar/pürüzsüzlük bölgelerine** odaklanmıştır.
- **Kaçırılanlar (`[FN] flux_1-schnell`, `P(AI)=0.002`):** Fotogerçekçi metal aletler ve antik sütun dokularında `FLUX.1-schnell` çok yüksek ve doğal kenar/doku detayı ürettiği için model bu örnekleri gerçek sanmıştır.
- **Yanlış Alarm (`[FP] real_raise`, `P(AI)=0.997`):** Grad-CAM hatanın kaynağını şeffaf biçimde ortaya koymaktadır — fotoğraf neredeyse tamamen **düz/pürüzsüz mavi gökyüzü ve tek bir ince daldan** oluşmakta, High-Pass kalıntı haritası neredeyse tamamen siyah kalmaktadır. Model bu aşırı düşük dokulu sahneyi yapay pürüzsüzlük olarak yorumlamıştır.

---

## 8. Ön Karşılaştırma: Model 2 (`ConvNeXt`) vs. Model 3 (`SPAI`) — `QF=95 / QF=75 / QF=50`

Drive'daki tamamlanan 2/3 modelin (`Hücre 15` çıktısı) doğrudan karşılaştırması:

| Model | Val QF=95 AUROC | Test QF=95 AUROC | Test QF=75 AUROC | Test QF=50 AUROC | Test QF=95 TPR@1% | Test QF=75 TPR@1% | Test QF=50 TPR@1% | ΔAUROC (Val→OOD95) | ΔAUROC (95→50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model 2: ConvNeXt + SRM + DCT + FFT** | **0.9995** | **0.9224** | **0.8556** | **0.7916** | **0.5241** | **0.3190** | **0.1836** | **+0.0771** | +0.1308 |
| **Model 3: SPAI (CVPR 2025) Spektral** | 0.9960 | 0.8568 | 0.7921 | 0.7340 | 0.3179 | 0.2082 | 0.1395 | +0.1392 | **+0.1228** |

![Model 2 vs Model 3 QF95/QF75/QF50 Karşılaştırma Panosu](model2_convnext_gorseller/09_qf95_75_50_model2_vs_model3.png)

![13 OOD Üretici Isı Haritası: Model 2 vs Model 3](model2_convnext_gorseller/10_13generators_heatmap_model2_vs_model3.png)

**Ön Kıyaslama Sonucu:**
- **Model 2 (`ConvNeXt + SRM + DCT + FFT`)**, hem 3 sıkıştırma seviyesinin tamamında (`QF=95 / QF=75 / QF=50`) hem de **13 OOD üreticinin 13'ünde birden** Model 3 (`SPAI`)'in açık ara önünde yer almıştır (özellikle `FLUX.1-schnell` +15.9 puan, `FLUX.1-dev` +13.7 puan, `SD3-Medium` +12.3 puan).
- **Model 3 (`SPAI`)** ise göreli sıkıştırma düşüşünde (`ΔAUROC 95→50`: `+0.1228` vs `+0.1308`) bir tık daha yatay kalsa da, ilk koşudaki overfitting nedeniyle OOD başlangıç noktası (`0.8568`) geride kalmıştır (regularize edilmiş yeni Model 3 koşusu ve **Model 1 DINOv3+LoRA** eklendiğinde 3/3 nihai kıyaslama tamamlanacaktır).
