# Veri Seti Hazırlama, Temizleme, Sızıntı Kontrolü ve EDA Raporu (Dataset 1: Train/Val & Dataset 2: OOD Test)

> **Kaynak Notebook:** `notebooks/01_prepare_train_dataset.ipynb` (ve çalışmış çıktı arşivi `notebooks/01_prepare_train_dataset_executed_outputs.ipynb`)  
> **Kalıcı Arşivler (Google Drive):**  
> - `deepshield_data/train_256/train_256_pack.tar` (`1.15 GB`) — **29.870** görsel (`Train: 24.891`, `Val: 4.979`)  
> - `deepshield_data/test_256/test_256_pack.tar` (`0.13 GB`) — **1.950** görsel × 3 sıkıştırma seviyesi (`QF=95`, `QF=75`, `QF=50`)  
> **Ortak Çözünürlük ve Format:** Tamamı **`256×256` RGB**, **`Resize` kullanılmadan `CenterCrop(256)`**, **`JPEG quality=95, subsampling=0 (4:4:4)`**.

---

## 1. Veri Kümeleri Nelerdir ve Neden İki Ayrı Veri Kümesi Kullanıldı?

AI görsel tespiti çalışmalarında en büyük metodolojik hata, aynı veri kümesini rastgele `train / test` diye bölmektir. Bu durumda model eğitimde gördüğü üretici ailesini ve veri kaynağının (ör. ImageNet) arka plan/sıkıştırma istatistiklerini ezberleyip yapay olarak `%99+` başarı gösterir; ancak gerçek dünyada yeni bir üreticiyle (ör. `FLUX`, `DALL·E 3`, `Imagen 3`) karşılaştığında çöker.

Bu nedenle projede **sıfır train–test split** prensibi uygulanarak **birbirinden tamamen bağımsız iki veri kümesi** oluşturulmuştur:

| Özellik | Dataset 1 — Eğitim + Doğrulama (`train_256`) | Dataset 2 — Tamamen Ayrı OOD Test (`test_256`) |
|---|---|---|
| **Veri Kaynağı** | `TheKernel01/Tiny-GenImage` (ImageNet + 5 difüzyon/VQ üretici) + `sheng2004/CNNDetection-ProGan-4cls` (LSUN + ProGAN GAN) | `marco-willi/synthbuster-plus` (**RAISE-1k** sıkıştırılmamış gerçek DSLR fotoğrafları + **13 modern OOD üretici**) |
| **Gerçek (0_real) Kaynağı** | ImageNet + LSUN | RAISE-1k (tamamen ayrı gerçek fotoğraf kaynağı) |
| **Yapay Zeka (1_fake) Üreticileri** | **6 üretici:** `ADM`, `GLIDE`, `Midjourney`, `ProGAN` *(GAN)*, `SD v1.5`, `VQDM` *(BigGAN 128×128 `<256 px` olduğu için dışlandı)* | **13 modern OOD üretici (her biri 75 adet):** `dalle2`, `dalle3`, `firefly`, `flux_1-dev`, `flux_1-schnell`, `glide`, `imagen3`, `midjourney-v5`, `sd3-medium`, `stable-diffusion-1-3`, `stable-diffusion-1-4`, `stable-diffusion-2`, `stable-diffusion-xl` |
| **Ham Geçerli Görsel** | `33.462` (`18.463` Real / `14.999` Fake) | `6.200` (`1.000` Real / `5.200` Fake) |
| **Nihai Temiz & Dengeli Hacim** | **`29.870`** (`Train: 24.891`, `Val: 4.979` — **Tam %50 / %50**) | **`1.950`** (`975` Real / `975` Fake — **Tam %50 / %50**) × **3 sıkıştırma** (`QF=95`, `QF=75`, `QF=50`) |
| **Kullanım Amacı** | 3 hibrit mimariyi eğitme, hiperparametre/early-stop seçimi ve Temperature Scaling kalibrasyonu | Görmediği modern üreticilerde **OOD genelleme** ve **JPEG sıkıştırma dayanıklılığı** ölçümü |

---

## 2. Her Ön İşleme ve Temizleme Adımı Neden Yapıldı?

| İşlem Adımı | Ne Yapıldı? | Neden Yapıldı? (Bilimsel Gerekçe) |
|---|---|---|
| **1. Null / Bozuk / Boş Görsel Filtresi** | Açılmayan (`null`/`corrupt`), eksik/bozuk (`LOAD_TRUNCATED_IMAGES=False`) ve düz/boş (`std < 1.0`) görseller elendi. | Bozuk/tek renkli görseller eğitimde `NaN` loss'a, frekans analizinde ise `log(0)` spektral bozulmasına yol açar. |
| **2. `<256 px` Eleme + `CenterCrop(256)` (Sıfır `Resize`)** | Kısa kenarı `<256 px` olan tüm görseller atıldı; `≥256 px` olanlar `EXIF` yönü düzeltilip ortadan `256×256` kırpıldı. | `Resize` (bilinear/bicubic) interpolasyonu tüm pikselleri yeniden hesaplayarak **AI'ın yüksek frekanslı parmak izini siler** ve yeniden boyutlandırma oranı üzerinden sahte bir kısayol yaratır. |
| **3. `RGB` + `JPEG q=95, subsampling=0 (4:4:4)` Eşitleme** | Tüm görseller 3 kanallı `RGB`'ye çevrilip EXIF'siz olarak aynı `JPEG q=95 (4:4:4)` formatında yeniden kodlandı. | Ham Train verisinde Real'ler ağırlıklı `JPEG` + `EXIF` + `L` (gri), AI'lar **%100 `PNG`** + `RGBA` idi. Eşitleme yapılmazsa model AI'ı değil *"PNG mi JPEG mi?"* kısayolunu ezberler. `q=95` ve `4:4:4` (chroma subsampling kapalı) seçilmesi sayesinde format kısayolu silinirken **AI'ın yüksek frekans izi korunur**. |
| **4. 3 Katmanlı Tekilleştirme (`SHA-256` + `pHash ≤ 6` + `DINOv2 ≥ 0.90`)** | Tam kopyalar (`SHA-256`), yakın kopyalar (`64-bit pHash`) ve aynı sahnenin farklı açı/kadraj versiyonları (`DINOv2 ViT-S/14` kosinüs `≥ 0.90`) tespit edilip her kümeden **yalnızca 1 temsilci** bırakıldı; hem Real hem Fake içeren sızıntılı gruplar tamamen silindi. | Aynı sahnenin farklı açılarından biri `train`'de diğeri `val`'de kalırsa **veri sızıntısı (data leakage)** oluşur ve doğrulama skorları yapay şişer. |
| **5. Train ↔ Test Çapraz Sızıntı Kontrolü** | Dataset 2 (`Test`) görselleri, Dataset 1 (`Train+Val`) `metadata.parquet` içindeki tüm `SHA-256` ve `pHash` değerleriyle tarandı. | Test setinin Train/Val ile **sıfır çakışma (`0`)** içerdiğini kanıtlamak için zorunludur. |
| **6. Tam 1:1 (%50 / %50) Sınıf Dengeleme** | Tekilleştirme sonrası her üretici grubunda fazla olan sınıf aşağı örneklenerek birebir `Real = Fake` eşitlendi. | Sınıf dengesizliğinin karar eşiğini ve `AP / F1` metriklerini kaydırmasını önler. |
| **7. `StratifiedGroupKFold` (`N=6`, ~%16.7 Val)** | Dataset 1 yalnızca `train` ve `val` olarak bölündü; `assert` ile `train ∩ val` `group_id = 0` ve `phash = 0` doğrulandı. | Grup sızıntısı olmadan tüm üreticilerin `train` ve `val`'de eşit temsil edilmesini sağlar (`~2.490` Real val örneği `TPR@FPR=%1` eşiği için kararlıdır). |
| **8. Kısayol-Kırıcı Eğitim Artırması (Sadece `Train`)** | Diskteki dosyalar temiz `QF=95` bırakıldı; eğitim sırasında **hem Real hem AI'a simetrik** `RandomHorizontalFlip`, `RandomJPEG(60–95)`, `RandomBlur` ve `RandomGaussianNoise` uygulandı. | Bazı AI üreticilerinin (`GLIDE`, `Midjourney`) doğal olarak daha pürüzsüz (düşük `laplacian_var` / düşük bayt) olması nedeniyle modellerin "bulanık = AI" kolaycılığına kaçmasını engeller. |
| **9. Test Dayanıklılık Alt-Setleri (`QF=95`, `QF=75`, `QF=50`)** | Test setinde rastgele artırma uygulanmadı; bunun yerine birebir aynı `1.950` görselden sabit `QF=75` ve `QF=50` sınav klasörleri üretildi. | Tüm modellerin sosyal medya/web (`QF=75`) ve ağır sıkıştırma (`QF=50`) altında adil biçimde kıyaslanmasını sağlar. |

---

## 3. BÖLÜM A — Dataset 1 (Train / Val) Detaylı Temizleme, İstatistikler ve Görseller

### 3.1. Eleme, Null / Bozuk ve Tekilleştirme Özeti (Dataset 1)

| Aşama | Elenen / Değişim | Kalan Görsel | Açıklama |
|---|---:|---:|---|
| **Null / Bozuk Görsel** | `0` | — | Açılmayan veya bozuk dosya çıkmadı |
| **`<256 px` Küçük Görsel** | **`1.537`** | — | `Resize` yapılmadan elendi |
| **Boş / Düz Görsel (`std < 1.0`)** | **`1`** | `33.462` | Tek renkli/bilgisiz görsel elendi |
| **`SHA-256` Tam Kopya** | **`2`** | `33.460` | Birebir aynı bayt dizisine sahip kopyalar |
| **Çapraz-Sınıf Sızıntılı Grup (Real + Fake)** | **`18` grup** | — | Hem gerçek hem sahte içeren sahne kümeleri tamamen silindi |
| **`pHash` + `DINOv2 (≥0.90)` Aynı Sahne / Farklı Açı** | **`158`** *(181 kenar, maks küme=6)* | `33.302` | Her aynı-sahne kümesinden yalnızca 1 temsilci bırakıldı |
| **1:1 (%50 / %50) Sınıf Dengeleme** | `3.432` fazla Real | **`29.870`** | **14.935 Real + 14.935 Fake** (her üreticide birebir eşit) |
| **`StratifiedGroupKFold` (`N=6`)** | `0` sızıntı (`assert` geçti) | **Train: `24.891` \| Val: `4.979`** | `Train: 12.447 R / 12.444 F` — `Val: 2.488 R / 2.491 F` |

![Dataset 1 Veri Kalitesi ve Eleme Raporu](veri_seti_gorseller/01_train_veri_kalitesi_eleme.png)

### 3.2. Ham Verideki Kısayol Kanıtları ve Sayısal Özellikler (Dataset 1)

| Özellik | `0_real` (Ham `18.463`) | `1_fake` (Ham `14.999`) | Kısayol Riski / Yorum |
|---|---:|---:|---|
| **Orijinal Format (`JPEG` / `PNG`)** | `15.963 JPEG` / `2.500 PNG` | **`0 JPEG` / `14.999 PNG`** | **Kritik kısayol:** AI %100 PNG idi! `JPEG q=95` eşitlemesiyle kırıldı. |
| **Renk Modu (`L` / `RGB` / `RGBA`)** | `258 L` / `18.205 RGB` / `0 RGBA` | `0 L` / `12.499 RGB` / **`2.500 RGBA`** | Alfa kanalı (`RGBA`) yalnızca AI'da, gri (`L`) yalnızca Real'deydi → Hepsi `RGB` yapıldı. |
| **EXIF Metadata Oranı** | **`%5.20`** | `%0.00` | EXIF yalnızca gerçeklerde vardı → Yeniden kodlamayla sıfırlandı. |
| **Orijinal Genişlik / Yükseklik (Medyan)** | `500 × 375 px` (Oran `1.33`) | `256 × 256 px` (Oran `1.00`) | En-boy oranı kısayolu `CenterCrop(256)` ile `1.00` eşitlendi. |
| **Ham Dosya Boyutu (Ort.)** | `123.2 KB` | `355.0 KB` | PNG/JPEG kaynaklı 3 kat fark eşitlemeyle giderildi. |
| **Keskinlik (`laplacian_var`, Medyan)** | `1472.6` | `575.5` | Eski difüzyonlar daha pürüzsüz → Eğitimde `RandomJPEG+Blur+Noise` ile kırıldı. |
| **Doku Karmaşıklığı (`shannon_entropy`, Medyan)** | `7.41` | `7.28` | Benzer dağılım. |

![Dataset 1 8 Panelli EDA Dağılımları](veri_seti_gorseller/02_train_eda_8panel_dagilimlar.png)

### 3.3. Dataset 1 Frekans Analizi (2B FFT, Alçak/Yüksek Bantlar ve Rastgele 5+5)

| Grup (Dataset 1) | Alçak Frekans (`r<32`) | Orta Frekans (`32–64`) | Yüksek Frekans (`r≥64`) | `HF - LF` Farkı |
|---|---:|---:|---:|---:|
| **`0_real` (Tümü)** | `9.222 ± 0.645` | `5.971 ± 0.860` | **`4.258 ± 1.073`** | `-4.964` |
| `1_fake (progan)` | `9.386 ± 0.522` | `6.001 ± 0.713` | `3.942 ± 0.859` | `-5.445` |
| `1_fake (sd15)` | `9.357 ± 0.772` | `6.042 ± 0.904` | `3.691 ± 1.013` | `-5.665` |
| `1_fake (vqdm)` | `8.485 ± 0.883` | `5.333 ± 1.269` | `3.311 ± 1.597` | `-5.174` |
| `1_fake (adm)` | `9.006 ± 0.729` | `5.385 ± 0.952` | `3.098 ± 1.282` | `-5.908` |
| `1_fake (midjourney)` | `8.498 ± 1.066` | `4.704 ± 1.332` | `2.396 ± 1.702` | `-6.102` |
| `1_fake (glide)` | `8.945 ± 0.842` | `4.511 ± 1.064` | **`0.535 ± 1.133`** | `-8.411` |

![Dataset 1 Üretici Bazlı 2B FFT ve High-Pass AI İzi](veri_seti_gorseller/03_train_uretici_fft_ve_ai_izi.png)

![Dataset 1 Rastgele 5 AI vs 5 Gerçek Frekans Analizi](veri_seti_gorseller/04_train_rastgele5_ai_vs_real_frekans.png)

![Dataset 1 Rastgele 5+5 Radyal Frekans Eğrileri](veri_seti_gorseller/05_train_rastgele5_radyal_egri.png)

![Dataset 1 Üretici Bazlı Radyal FFT Profilleri](veri_seti_gorseller/06_train_radyal_fft_profilleri.png)

![Dataset 1 Alçak ve Yüksek Frekans Bileşenleri + 2B Spektral Fark](veri_seti_gorseller/07_train_alcak_yuksek_frekans_2b_fark.png)

### 3.4. Dataset 1 Tekilleştirme, Bölme Dengesi, Kör Kısayol ve DataLoader Doğrulama

| Üretici Kaynağı (`source_pair`) | Train Real | Train Fake | Train Toplam | Val Real | Val Fake | Val Toplam |
|---|---:|---:|---:|---:|---:|---:|
| `adm` | 2.054 | 2.072 | 4.126 | 437 | 419 | 856 |
| `glide` | 2.073 | 2.074 | 4.147 | 415 | 414 | 829 |
| `midjourney` | 2.097 | 2.062 | 4.159 | 396 | 431 | 827 |
| `progan` *(GAN)* | 2.070 | 2.075 | 4.145 | 417 | 412 | 829 |
| `sd15` | 2.046 | 2.077 | 4.123 | 431 | 400 | 831 |
| `vqdm` | 2.107 | 2.084 | 4.191 | 392 | 415 | 807 |
| **TOPLAM** | **12.447** | **12.444** | **24.891** | **2.488** | **2.491** | **4.979** |

- **Kör Kısayol Testi (Dataset 1):** Renk/Parlaklık AUROC = **`0.5351`** *(hedef ~0.50 — renk kısayolu yok!)*; Bayt+Renk AUROC = `0.7051` (LogReg) / `0.7108` (RF) *(GLIDE/Midjourney pürüzsüzlüğünden kaynaklı — eğitimde `RandomJPEG+Blur+Noise` ile kırılır)*.
- **CPU 2B FFT Tabanı (Val):** **`AUROC = 0.8476 | AP = 0.8453`** (`JPEG q=95 4:4:4` sonrası AI'ın frekans izinin korunduğunun kanıtı).

![Dataset 1 Tekilleştirme ve Eşitleme Sonrası Boyut](veri_seti_gorseller/08_train_tekillestirme_ve_esitleme.png)

![Dataset 1 Train vs Val Sınıf ve Üretici Dengesi](veri_seti_gorseller/09_train_val_sinif_dengesi.png)

![Dataset 1 Kör Kısayol vs CPU 2B FFT ROC](veri_seti_gorseller/10_train_kor_kisayol_ve_fft_roc.png)

![Dataset 1 Nihai Özet Pano](veri_seti_gorseller/11_train_nihai_ozet_pano.png)

![Dataset 1 PyTorch DataLoader Batch Önizleme](veri_seti_gorseller/12_train_dataloader_batch_onizleme.png)

---

## 4. BÖLÜM B — Dataset 2 (Tamamen Ayrı OOD Test) Detaylı Temizleme, İstatistikler ve Görseller

### 4.1. Eleme, Tekilleştirme ve Çapraz Sızıntı Kontrolü (Dataset 2)

| Aşama | Elenen / Değişim | Kalan Görsel | Açıklama |
|---|---:|---:|---|
| **Ham İndirilen (`marco-willi/synthbuster-plus`)** | `0` null / `0` `<256 px` / `0` boş | `6.200` | `1.000` Real (`RAISE-1k`) + `5.200` Fake (13 üretici × 400) |
| **`SHA-256` Tam Kopya** | **`8`** | `6.192` | Birebir aynı kopyalar elendi |
| **Çapraz-Sınıf Sızıntılı Grup (Real + Fake)** | **`3` grup** | — | Hem Real hem Fake içeren kümeler tamamen silindi |
| **`pHash` + `DINOv2 (≥0.90)` Aynı Sahne / Farklı Açı** | **`110`** *(31 DINOv2 kenarı)* | `6.082` | Her aynı-sahne kümesinden yalnızca 1 temsilci bırakıldı |
| **Train+Val ↔ Test Çapraz Sızıntı Kontrolü** | **`0` çakışma!** | `6.082` | Dataset 1 ile **0 SHA-256 / pHash** çakışması doğrulandı |
| **1:1 (%50 / %50) Dengeli OOD Test** | `4.132` fazla Fake | **`1.950`** | **`975` Real (`RAISE-1k`) + `975` Fake (`13` üretici × `75` adet)** |
| **Dayanıklılık Sınav Setleri** | Birebir aynı 1.950 görsel | `3 × 1.950` | `test/` (`QF=95`), `robustness_qf75/` (`QF=75`), `robustness_qf50/` (`QF=50`) |

![Dataset 2 Test Veri Kalitesi ve Eleme](veri_seti_gorseller/13_test_veri_kalitesi_eleme.png)

### 4.2. Ham Test Verisi Özellikleri (Dataset 2)

- **Ham Format:** `0_real` (`RAISE-1k`): `1.000 PNG` (`%0` EXIF), `1_fake`: `400 JPEG` + `4.800 PNG` (`400 RGBA`, `%7.69` EXIF) → Tümü `RGB + CenterCrop(256) + JPEG q=95 (4:4:4)` ile eşitlendi.
- **Ham Boyut (Medyan):** `0_real`: `1024 × 678 px` (Oran `1.51`), `1_fake`: `1024 × 896 px` (Oran `1.00`).
- **Keskinlik (`laplacian_var`, Medyan):** `0_real`: `1014.7`, `1_fake`: **`1246.3`** — dikkat çekici biçimde modern 2024–2025 AI üreticileri (Train'deki eski üreticilerin aksine!) artık gerçek fotoğraflardan **daha yüksek** keskinlik ve doku üretmektedir!

![Dataset 2 Test 8 Panelli EDA Dağılımları](veri_seti_gorseller/14_test_eda_8panel_dagilimlar.png)

### 4.3. Dataset 2 Frekans Analizi ve Kritik Bilimsel Bulgu (Neden Basit 2B FFT OOD'de Çöküyor?)

Dataset 1'de (eski difüzyonlar) AI görselleri yüksek frekansta **enerji kaybederken** (`Mean(AI) - Mean(Real)` haritası **mavi**), Dataset 2'deki modern 2024–2025 üreticileri (`DALL·E 3: 4.294`, `FLUX.1-dev: 4.021`, `SD3-Medium`, `Imagen 3`) en dış yüksek frekansta (2B spektral fark haritasının köşelerinde **kırmızı**) gerçek `RAISE` fotoğraflarından (`3.704`) **daha fazla** yüksek frekans enerjisi bırakmaktadır!

Bunun doğrudan deneysel sonucu:
- Train'de `AUROC = 0.8476` alan basit **`CPU 2B FFT`** tabanı, OOD Test'e çıktığında spektral işaret tersine döndüğü için **`AUROC = 0.4604`'e çökmüştür** (`DALL·E 3: 0.23`, `DALL·E 2: 0.24`, `FLUX.1-schnell: 0.25`, `SD3-Medium: 0.28`, `Imagen 3: 0.36`).
- Bu bulgu, yalnızca frekans kullanan basit yöntemlerin modern üreticilerde yetersiz kaldığını ve **uzamsal/anlamsal + frekans/kalıntı hibrit mimarilerimizin (`DINOv3+SRM/FFT`, `ConvNeXt+SRM/DCT/FFT`, `SPAI`) bilimsel zorunluluğunu** doğrudan kanıtlamaktadır.

![Dataset 2 OOD Üretici Bazlı 2B FFT ve AI İzi](veri_seti_gorseller/15_test_uretici_fft_ve_ai_izi.png)

![Dataset 2 Rastgele 5 OOD AI vs 5 Gerçek RAISE Frekans Analizi](veri_seti_gorseller/16_test_rastgele5_ai_vs_real_frekans.png)

![Dataset 2 Rastgele 5+5 Radyal Frekans Eğrileri](veri_seti_gorseller/17_test_rastgele5_radyal_egri.png)

![Dataset 2 OOD Üretici Bazlı Radyal FFT Profilleri](veri_seti_gorseller/18_test_radyal_fft_profilleri.png)

![Dataset 2 Alçak/Yüksek Frekans Bileşenleri + 2B Spektral Fark](veri_seti_gorseller/19_test_alcak_yuksek_frekans_2b_fark.png)

### 4.4. Test Tekilleştirme, Kör Kısayol ve `QF=95 / QF=75 / QF=50` Bayt Eşitliği Kanıtı

| Test Seti | Toplam Görsel | Real Ort. Boyut (KB) | Fake Ort. Boyut (KB) | Bayt Kısayol AUROC *(Hedef ~0.50)* |
|---|---:|---:|---:|---:|
| **`QF=95` (Ana OOD Test)** | `1.950` (`975 R / 975 F`) | `39.09 KB` | `38.00 KB` | **`0.5182`** *(Kısayol Yok!)* |
| **`QF=75` (Orta Sıkıştırma)** | `1.950` (`975 R / 975 F`) | `13.03 KB` | `13.42 KB` | **`0.5242`** *(Kısayol Yok!)* |
| **`QF=50` (Ağır Sıkıştırma)** | `1.950` (`975 R / 975 F`) | `8.88 KB` | `9.08 KB` | **`0.5179`** *(Kısayol Yok!)* |

![Dataset 2 Tekilleştirme ve Çapraz Sızıntı Kontrolü](veri_seti_gorseller/20_test_tekillestirme_ve_capraz_sizinti.png)

![Dataset 2 Kör Kısayol vs OOD CPU 2B FFT ROC](veri_seti_gorseller/21_test_kor_kisayol_ve_ood_fft_roc.png)

![Dataset 2 Nihai Özet Pano](veri_seti_gorseller/22_test_nihai_ozet_pano.png)

![Dataset 2 PyTorch DataLoader Batch Önizleme](veri_seti_gorseller/23_test_dataloader_batch_onizleme.png)

![Dataset 2 QF=95 vs QF=75 vs QF=50 Bayt KDE ve Kısayol AUROC](veri_seti_gorseller/24_test_qf95_75_50_bayt_kde.png)

![Dataset 2 Aynı Görsellerde QF=95 vs QF=75 vs QF=50 ve 2B FFT Etkisi](veri_seti_gorseller/25_test_qf95_75_50_gorsel_fft.png)
