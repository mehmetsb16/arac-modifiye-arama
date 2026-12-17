# Araç Modifiye ve Akıllı Parça Arama Stüdyosu

Modifiye yaptırmadan önce **jant seçimi, spoiler uyumu ve cam filmi koyuluk derecesi** konusunda kararsız kalan araç sahipleri için geliştirilmiş görüntü işleme tabanlı sanal modifiye ve parça öneri uygulaması.

## Özellikler
- **Arka Plan Temizleme (`src/bg_remover.py`):** Ham parça görsellerini GrabCut ile şeffaf PNG (BGRA) formatına dönüştürür.
- **Akıllı Parça Arama Motoru (`src/search_engine.py`):** Parçalardan HSV renk/parlaklık ve Canny kenar yoğunluğu özellikleri çıkararak kullanıcının sportiflik ve kontrast tercihine göre puanlama yapar.
- **Çoklu Açı ve Çoklu Modifiye (`src/virtual_tuner.py`):** Sağ/sol profil ile ön/arka çapraz açılarda jant, spoiler ve HSV maskeli cam filmi koyuluğu uygular.
- **Etkileşimli Arayüz (`app.py`):** Streamlit ile hazır katalog veya kullanıcı yüklemesi üzerinden gerçek zamanlı önizleme ve ince ayar imkânı sunar.

## Kurulum ve Çalıştırma
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py