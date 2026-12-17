import json
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.search_engine import build_index, recommend_parts
from src.virtual_tuner import ANGLE_PRESETS, tune_vehicle

st.set_page_config(page_title="Sanal Araç Modifiye Stüdyosu", layout="wide")

st.title("🚗 Sanal Araç Modifiye & Akıllı Parça Arama")
st.caption(
    "Modifiye kararında kararsız kalan araç sahipleri için: Jant, spoiler ve cam filmi "
    "koyuluğunu aracınızın sağ, sol, ön ve arka açılarından gerçek zamanlı test edin."
)

# İndeks dosyasını yükle (yoksa otomatik oluştur)
index_path = Path("data/parts_index.json")
if not index_path.exists():
    parts_index = build_index()
else:
    parts_index = json.loads(index_path.read_text(encoding="utf-8"))

# --- Yan Panel (Kontroller) ---
st.sidebar.header("1. Araç ve Açı Seçimi")

cars_dir = Path("data/cars")
car_files = sorted([p for p in cars_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])

uploaded_car = st.sidebar.file_uploader("Kendi aracını yükle (İsteğe bağlı)", type=["png", "jpg", "jpeg"])
selected_car_path = None
if uploaded_car is None and car_files:
    selected_car_name = st.sidebar.selectbox("Hazır araç seç:", [p.name for p in car_files])
    selected_car_path = cars_dir / selected_car_name

angle_labels = {k: v["label"] for k, v in ANGLE_PRESETS.items()}
selected_angle_label = st.sidebar.selectbox("Görünüm açısı:", list(angle_labels.values()))
selected_angle_key = [k for k, v in angle_labels.items() if v == selected_angle_label][0]

st.sidebar.header("2. Akıllı Arama ve Modifiye")
sport_weight = st.sidebar.slider("Sportiflik / Keskin Hat Tercihi", 0.0, 1.0, 0.7, 0.05)
contrast_mode = st.sidebar.checkbox("Kontrast renkleri öne çıkar", value=True)
tint_percent = st.sidebar.slider("Cam Filmi Koyuluğu (%)", 0, 85, 35, 5)

# Jant ve spoiler önerilerini puanla
jant_recs = recommend_parts(parts_index, category="jant", car_hue=0.0, sport_weight=sport_weight, contrast_mode=contrast_mode)
spoiler_recs = recommend_parts(parts_index, category="spoiler", car_hue=0.0, sport_weight=sport_weight, contrast_mode=contrast_mode)

jant_options = {"Yok": None}
for item in jant_recs:
    jant_options[f"{item['name']} (Skor: {item['score']})"] = item["path"]

spoiler_options = {"Yok": None}
for item in spoiler_recs:
    spoiler_options[f"{item['name']} (Skor: {item['score']})"] = item["path"]

selected_jant_label = st.sidebar.selectbox("Jant Seç (Skora göre sıralı):", list(jant_options.keys()))
selected_spoiler_label = st.sidebar.selectbox("Spoiler Seç (Skora göre sıralı):", list(spoiler_options.keys()))

st.sidebar.header("3. Jant Konum İnce Ayar")
dx = st.sidebar.slider("Yatay Kaydırma (X)", -0.15, 0.15, 0.0, 0.005)
dy = st.sidebar.slider("Dikey Kaydırma (Y)", -0.15, 0.15, 0.0, 0.005)
scale = st.sidebar.slider("Jant Ölçeği", 0.6, 1.5, 1.0, 0.05)

# --- Araç Görselini Yükle ---
car_bgr = None
if uploaded_car is not None:
    file_bytes = np.asarray(bytearray(uploaded_car.read()), dtype=np.uint8)
    car_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
elif selected_car_path is not None and selected_car_path.exists():
    car_bgr = cv2.imread(str(selected_car_path), cv2.IMREAD_COLOR)

# --- Ana Ekran ---
col1, col2 = st.columns(2)

if car_bgr is not None:
    tuned_bgr = tune_vehicle(
        car_bgr,
        angle_key=selected_angle_key,
        wheel_path=jant_options[selected_jant_label],
        spoiler_path=spoiler_options[selected_spoiler_label],
        tint_percent=tint_percent,
        custom_wheel_offset=(dx, dy, scale),
    )

    with col1:
        st.subheader("Orijinal Araç")
        st.image(cv2.cvtColor(car_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col2:
        st.subheader(f"Modifiye Önizleme ({selected_angle_label})")
        st.image(cv2.cvtColor(tuned_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
else:
    st.info(
        "Başlamak için sol menüden kendi aracınızın fotoğrafını yükleyin veya "
        "`data/cars/` klasörüne araç fotoğrafları ekleyin."
    )

# Alt bölüm: Puanlanmış Jant Kataloğu
if jant_recs:
    st.divider()
    st.subheader("Zevkinize Göre Puanlanan Jantlar")
    cols = st.columns(min(4, len(jant_recs)))
    for i, item in enumerate(jant_recs[:4]):
        with cols[i]:
            p = Path(item["path"])
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    if len(img.shape) == 3 and img.shape[2] == 4:
                        st.image(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA), caption=f"{item['name']}\nSkor: {item['score']}")
                    else:
                        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"{item['name']}\nSkor: {item['score']}")