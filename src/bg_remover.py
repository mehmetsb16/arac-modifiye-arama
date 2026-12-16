from pathlib import Path
import cv2
import numpy as np


def remove_background_grabcut(image_path: Path, output_path: Path, iterations: int = 5) -> bool:
    """Parça görselinin arka planını GrabCut ile ayırıp şeffaf (BGRA) PNG olarak kaydeder."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return False

    h, w = img.shape[:2]
    if h < 20 or w < 20:
        return False

    margin_x = max(1, int(w * 0.04))
    margin_y = max(1, int(h * 0.04))
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0)
    b, g, r = cv2.split(img)
    bgra = cv2.merge([b, g, r, alpha])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(output_path), bgra)


def process_directory(raw_dir: str = "data/raw_parts", clean_dir: str = "data/clean_parts") -> None:
    """raw_parts klasöründeki tüm görselleri işleyip clean_parts içine PNG olarak aktarır."""
    raw_path = Path(raw_dir)
    clean_path = Path(clean_dir)
    supported_exts = {".jpg", ".jpeg", ".png", ".webp"}

    images = [p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in supported_exts]
    if not images:
        print(f"'{raw_dir}' klasöründe işlenecek görsel bulunamadı.")
        return

    success_count = 0
    for img_path in images:
        out_file = clean_path / f"{img_path.stem}.png"
        if remove_background_grabcut(img_path, out_file):
            success_count += 1
            print(f"[OK] {img_path.name} -> {out_file.name}")
        else:
            print(f"[HATA] {img_path.name} işlenemedi.")

    print(f"Tamamlandı: {success_count}/{len(images)} görsel temizlendi.")


if __name__ == "__main__":
    process_directory()