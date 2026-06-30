# 🛢️ ROGII Wellbore Geology Prediction Pipeline

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-orange.svg)](https://www.kaggle.com/)
[![ML Frameworks](https://img.shields.io/badge/ML-LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-success.svg)](#)

Yatay kuyu (horizontal wellbore) log verilerini analiz ederek yeraltı jeolojik yapısını (`TVT` - True Vertical Thickness / Gerçek Dikey Kalınlık) yüksek doğrulukla tahmin eden, hız ve performans odaklı makine öğrenmesi boru hattı (pipeline). Bu proje, **ROGII Wellbore Geology Prediction** Kaggle yarışması için özel olarak geliştirilmiştir.

---

## 📌 Proje Genel Bakışı

Yönlü sondaj ve jeoyönlendirme (geosteering) süreçlerinde, yatay kuyunun formasyon içindeki konumunu bilmek hayati önem taşır. Bu proje; kuyu içi Gamma Ray (`GR`) ölçümleri, Ölçülen Derinlik (`MD`), Elevasyon (`Z`) ve referans dikey kuyuları (`Typewell`) kullanarak kuyu yörüngesindeki yapısal eğimi (dip) ve TVT değişimlerini tahmin eder.

Geliştirilen nihai çözüm, Kaggle'ın kısıtlı CPU ortamında **5-15 dakika içinde** sıfırdan eğitilip kararlı tahmin üretecek şekilde optimize edilmiş olup, karmaşık sinyal işleme yöntemlerini modern gradyan artırıcı (gradient boosting) algoritmalarla birleştirir.

---

## ⚙️ Pipeline Mimarisi ve İş Akışı

Pipeline'ın çalışma mantığı ve veri akışı aşağıdaki Mermaid diyagramında görselleştirilmiştir:

```mermaid
graph TD
    A[Kuyu Log Verileri: MD, GR, Z] --> B[Sinyal Önişleme & GR Despike]
    B --> C[Rejim Sınıflandırma: Tırmanış/Düşüş/Düz]
    C --> D[Sağlam Eğim Analizi: Huber Regressor]
    D --> E[Korelasyon Motoru: NCC & DTW Alignment]
    E --> F[Öznitelik Mühendisliği: Feature Engineering]
    F --> G[Ensemble Modeller: LGBM + XGBoost + CatBoost]
    G --> H[Model Tahminleri]
    H --> I[V3 Baseline Blending: 70/30 Hibrit Karışım]
    I --> J[Nihai submission.csv]
```

### 🧠 Öne Çıkan Teknik Detaylar

1. **GR Despiking (Sinyal Temizleme)**: Gamma Ray sinyalindeki gürültüleri ve aşırı uç değerleri (spikes) median filtresi ve çeyreklikler arası açıklık (IQR) yöntemiyle temizler, eksik verileri doğrusal enterpolasyonla doldurur.
2. **Rejim Sınıflandırma (Regime Classification)**: Kuyunun gidiş yönünü (yukarı, aşağı veya düz) son bilinen yapısal eğimleri analiz ederek dinamik olarak sınıflandırır.
3. **Huber Regressor ile Robust Eğim Tahmini**: Formasyon kırıklıklarından veya gürültülerden etkilenmeyen sağlam eğim parametreleri çıkarmak için L1 ve L2 normlarını birleştiren Huber kaybı (Huber Loss) kullanır.
4. **NCC (Normalized Cross-Correlation) ve DTW (Dynamic Time Warping)**: Yapısal benzerlikleri yakalamak adına horizontal kuyu ile typewell verilerini farklı pencere boyutlarında kaydırarak hizalar ve korelasyon öznitelikleri üretir.
5. **Kaggle Dostu Zaman Yönetimi**: Eğitim verileri üzerinde çapraz doğrulama (CV) süreçlerini akıllıca yöneterek veya atlayarak, çıkarım (inference) hızını artırır ve offline submission kurallarına tam uyum sağlar.

---

## 📂 Dosya Yapısı

Gereksiz ara dosyalar temizlenerek proje yapısı sade ve temiz hale getirilmiştir:

*   **`pipeline_v3.py`**: Modelin genel performansını test etmek için 5-Fold Cross-Validation barındıran kararlı baseline sürümü.
*   **`pipeline_v4_1_submit_fast_final.py`**: Kaggle platformuna yüklenmeye hazır, nihai ve en hızlı çalışan ana üretim scripti. CV aşamalarını atlar, test kuyuları üzerinde DTW/NCC çalıştırır, baseline ile 70/30 oranında blending uygular.
*   **`kernel-metadata-v4.json` / `kernel-metadata.json`**: Kaggle CLI entegrasyonu için meta veri ayarları.

---

## 🚀 Hızlı Başlangıç

### 📋 Gereksinimler

Gerekli Python paketlerini yüklemek için aşağıdaki komutu çalıştırabilirsiniz:

```bash
pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost matplotlib
```

### ⚙️ Ortam ve Yol Ayarları (Config)

Kod tabanı, çalıştırıldığı ortamı otomatik olarak tespit eder (`Config.IS_KAGGLE`). Lokal çalışmalarda veri yollarınızı güncellemeniz yeterlidir:

```python
class Config:
    IS_KAGGLE = os.path.exists("/kaggle/input")
    
    if IS_KAGGLE:
        # Kaggle üzerindeki veri yolu ayarlaması
        base_dir = "/kaggle/input/rogii-wellbore-geology-prediction"
        TRAIN_DIR  = os.path.join(base_dir, "train")
        TEST_DIR   = os.path.join(base_dir, "test")
        OUTPUT_DIR = "/kaggle/working"
    else:
        # Kendi bilgisayarınızdaki veri yolu tanımları
        TRAIN_DIR   = r"C:\Verileriniz\train"
        TEST_DIR    = r"C:\Verileriniz\test"
        OUTPUT_DIR  = r"C:\Verileriniz\working"
```

### 🏃 Çalıştırma

Pipeline'ı başlatmak ve nihai tahmin dosyasını (`submission.csv`) üretmek için:

```bash
python pipeline_v4_1_submit_fast_final.py
```

---

## 🔒 Güvenlik ve GitHub Uyumluluğu

> [!IMPORTANT]
> **Kimlik Bilgisi ve API Anahtarı Barındırmaz**:
> Bu proje tamamen yerel veri yapıları (CSV dosyaları) üzerinde çalışır. Hiçbir harici bulut servisine bağlanmaz, API anahtarı, şifre ya da kullanıcı kimlik bilgisi (credentials) içermez. GitHub üzerinde herkese açık (public) olarak paylaşılması tamamen güvenlidir.
