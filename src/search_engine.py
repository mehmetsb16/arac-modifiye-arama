from pathlib import Path
import json
import cv2
import numpy as np


def detect_category(filename: str) -> str:
    """Dosya adindan parca kategorisini (jant, spoiler vb.) belirler."""
    lower = filename.lower()
    if "spoiler" in lower or "kanat" in lower:
        return "spoiler"
    return "jant"


def extract_part_features(image_path: Path) -> dict:
    """Temizlenmis (BGRA) parca gorselinden kategori, renk, parlaklik ve kenar yogunlugu cikarir."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return {}

    if len(img.shape) == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        mask = alpha > 20
    else:
        bgr = img
        mask = np.ones(bgr.shape[:2], dtype=bool)

    if not np.any(mask):
        mask = np.ones(bgr.shape[:2], dtype=bool)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    h_vals = hsv[:, :, 0][mask]
    s_vals = hsv[:, :, 1][mask]
    v_vals = hsv[:, :, 2][mask]

    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.mean(edges[mask] > 0))

    return {
        "name": image_path.stem,
        "category": detect_category(image_path.stem),
        "path": str(image_path).replace("\\", "/"),
        "mean_h": float(np.mean(h_vals)),
        "mean_s": float(np.mean(s_vals)),
        "mean_v": float(np.mean(v_vals)),
        "edge_density": round(edge_density, 4),
    }


def build_index(clean_dir: str = "data/clean_parts", out_json: str = "data/parts_index.json") -> list[dict]:
    """clean_parts klasorundeki tum PNG parcalari tarayip ozellik indeksini JSON'a kaydeder."""
    clean_path = Path(clean_dir)
    files = sorted(clean_path.glob("*.png"))
    index = []

    for f in files:
        feat = extract_part_features(f)
        if feat:
            index.append(feat)

    out_file = Path(out_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return index


def recommend_parts(
    index: list[dict],
    category: str = "jant",
    car_hue: float = 0.0,
    sport_weight: float = 0.5,
    contrast_mode: bool = True,
) -> list[dict]:
    """Secilen kategorideki parcalari kullanicinin sportiflik ve renk uyum/kontrast zevkine gore puanlar."""
    filtered = [item for item in index if item.get("category", "jant") == category]
    if not filtered:
        return []

    max_edge = max(item.get("edge_density", 0.0) for item in filtered) or 1.0
    scored = []

    for item in filtered:
        norm_edge = item.get("edge_density", 0.0) / max_edge
        style_score = 1.0 - abs(sport_weight - norm_edge)

        raw_diff = abs(item.get("mean_h", 0.0) - car_hue)
        hue_diff = min(raw_diff, 180.0 - raw_diff) / 90.0

        if item.get("mean_s", 0.0) < 35:
            color_score = abs(0.5 - (item.get("mean_v", 128.0) / 255.0)) * 2.0
        else:
            color_score = hue_diff if contrast_mode else (1.0 - hue_diff)

        total_score = round(0.55 * style_score + 0.45 * min(1.0, max(0.0, color_score)), 4)
        enriched = dict(item)
        enriched["score"] = total_score
        scored.append(enriched)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


if __name__ == "__main__":
    data = build_index()
    print(f"Indekslenen parca sayisi: {len(data)}")
    top = recommend_parts(data, category="jant", car_hue=0.0, sport_weight=0.75, contrast_mode=True)
    for rank, part in enumerate(top[:5], start=1):
        print(f"{rank}. [{part['category']}] {part['name']} -> Skor: {part['score']} (Kenar: {part['edge_density']})")