from pathlib import Path
import cv2
import numpy as np


ANGLE_PRESETS = {
    "sag_profil": {
        "label": "Sağ Profil",
        "wheels": [
            {"cx": 0.245, "cy": 0.705, "rx": 0.064, "ry": 0.112, "angle": 0.0},
            {"cx": 0.755, "cy": 0.705, "rx": 0.064, "ry": 0.112, "angle": 0.0},
        ],
        "spoiler": {"cx": 0.855, "cy": 0.455, "width_ratio": 0.11, "tilt": -6.0},
        "window_poly": [
            (0.35, 0.47),
            (0.47, 0.34),
            (0.67, 0.35),
            (0.75, 0.47),
        ],
    },
    "sol_profil": {
        "label": "Sol Profil",
        "wheels": [
            {"cx": 0.245, "cy": 0.705, "rx": 0.064, "ry": 0.112, "angle": 0.0},
            {"cx": 0.755, "cy": 0.705, "rx": 0.064, "ry": 0.112, "angle": 0.0},
        ],
        "spoiler": {"cx": 0.855, "cy": 0.455, "width_ratio": 0.11, "tilt": -6.0},
        "window_poly": [
            (0.25, 0.47),
            (0.33, 0.35),
            (0.53, 0.34),
            (0.65, 0.47),
        ],
    },
    "on_capraz": {
        "label": "Ön Çapraz",
        "wheels": [
            {"cx": 0.275, "cy": 0.715, "rx": 0.056, "ry": 0.102, "angle": -6.0},
            {"cx": 0.765, "cy": 0.675, "rx": 0.043, "ry": 0.080, "angle": -5.0},
        ],
        "spoiler": {"cx": 0.86, "cy": 0.44, "width_ratio": 0.10, "tilt": -5.0},
        "window_poly": [
            (0.30, 0.47),
            (0.42, 0.34),
            (0.64, 0.34),
            (0.73, 0.47),
        ],
    },
    "arka_capraz": {
        "label": "Arka Çapraz",
        "wheels": [
            {"cx": 0.235, "cy": 0.675, "rx": 0.043, "ry": 0.080, "angle": 5.0},
            {"cx": 0.725, "cy": 0.715, "rx": 0.056, "ry": 0.102, "angle": 6.0},
        ],
        "spoiler": {"cx": 0.50, "cy": 0.40, "width_ratio": 0.24, "tilt": 0.0},
        "window_poly": [
            (0.28, 0.47),
            (0.38, 0.34),
            (0.62, 0.34),
            (0.72, 0.47),
        ],
    },
}


def _read_rgba_safe(path_str: str) -> np.ndarray | None:
    """Türkçe karakter içeren yollarda da BGRA/BGR görseli güvenli okur."""
    try:
        raw = np.fromfile(path_str, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def _clean_wheel_alpha(wheel_img: np.ndarray) -> np.ndarray:
    """Jant dışındaki beyaz/açık zemin artıklarını temizler ve kenarları yumuşatır."""
    h, w = wheel_img.shape[:2]
    if len(wheel_img.shape) == 3 and wheel_img.shape[2] == 4:
        bgr = wheel_img[:, :, :3].copy()
        alpha = wheel_img[:, :, 3].copy()
    else:
        bgr = wheel_img[:, :, :3].copy() if len(wheel_img.shape) == 3 else cv2.cvtColor(wheel_img, cv2.COLOR_GRAY2BGR)
        alpha = np.full((h, w), 255, dtype=np.uint8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist_norm = np.sqrt(((xx - cx) / max(1.0, w / 2.0)) ** 2 + ((yy - cy) / max(1.0, h / 2.0)) ** 2)

    bright_bg = (dist_norm > 0.72) & (gray > 195)
    alpha[bright_bg] = 0

    circle_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_mask, (int(cx), int(cy)), int(min(cx, cy) * 0.96), 255, -1)
    circle_mask = cv2.GaussianBlur(circle_mask, (11, 11), 0)

    final_alpha = np.minimum(alpha, circle_mask)
    final_alpha = cv2.GaussianBlur(final_alpha, (3, 3), 0)
    return np.dstack([bgr, final_alpha])


def apply_wheel_to_car(car_bgr: np.ndarray, wheel_img: np.ndarray, wheel_cfg: dict) -> np.ndarray:
    """Jant görselini temiz maske ve açıya uygun boyutla aracın tekerlek merkezine yerleştirir."""
    if wheel_img is None or wheel_cfg is None:
        return car_bgr.copy()

    cleaned = _clean_wheel_alpha(wheel_img)
    h, w = car_bgr.shape[:2]
    cx = int(wheel_cfg["cx"] * w)
    cy = int(wheel_cfg["cy"] * h)
    target_w = max(16, int(wheel_cfg["rx"] * 2 * w))
    target_h = max(16, int(wheel_cfg["ry"] * 2 * h))

    resized = cv2.resize(cleaned, (target_w, target_h), interpolation=cv2.INTER_AREA)

    tilt = wheel_cfg.get("angle", 0.0)
    if abs(tilt) > 0.1:
        rot_mat = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), tilt, 1.0)
        resized = cv2.warpAffine(
            resized,
            rot_mat,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    x1 = cx - target_w // 2
    y1 = cy - target_h // 2

    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = target_w - max(0, (x1 + target_w) - w)
    src_y2 = target_h - max(0, (y1 + target_h) - h)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(w, x1 + target_w)
    dst_y2 = min(h, y1 + target_h)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2 or src_x1 >= src_x2 or src_y1 >= src_y2:
        return car_bgr.copy()

    out = car_bgr.copy()
    patch = resized[src_y1:src_y2, src_x1:src_x2]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * 0.95
    fg = patch[:, :, :3].astype(np.float32)
    bg = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)

    blended = fg * alpha + bg * (1.0 - alpha)
    out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def apply_spoiler_to_car(car_bgr: np.ndarray, spoiler_img: np.ndarray, spoiler_cfg: dict | None) -> np.ndarray:
    """Spoiler görselini aktif açıdaki bagaj/tavan hattına orantılı yerleştirir."""
    if spoiler_img is None or spoiler_cfg is None:
        return car_bgr.copy()

    cleaned = _clean_wheel_alpha(spoiler_img)
    h, w = car_bgr.shape[:2]
    target_w = max(20, int(spoiler_cfg["width_ratio"] * w))
    src_h, src_w = cleaned.shape[:2]
    aspect = src_h / max(1, src_w)
    target_h = max(10, int(target_w * aspect))

    resized = cv2.resize(cleaned, (target_w, target_h), interpolation=cv2.INTER_AREA)
    tilt = spoiler_cfg.get("tilt", 0.0)
    if abs(tilt) > 0.1:
        rot_mat = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), tilt, 1.0)
        resized = cv2.warpAffine(
            resized,
            rot_mat,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    cx = int(spoiler_cfg["cx"] * w)
    cy = int(spoiler_cfg["cy"] * h)
    x1 = cx - target_w // 2
    y1 = cy - target_h // 2

    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = target_w - max(0, (x1 + target_w) - w)
    src_y2 = target_h - max(0, (y1 + target_h) - h)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(w, x1 + target_w)
    dst_y2 = min(h, y1 + target_h)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2 or src_x1 >= src_x2 or src_y1 >= src_y2:
        return car_bgr.copy()

    out = car_bgr.copy()
    patch = resized[src_y1:src_y2, src_x1:src_x2]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * 0.92
    fg = patch[:, :, :3].astype(np.float32)
    bg = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)

    blended = fg * alpha + bg * (1.0 - alpha)
    out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def apply_window_tint(
    car_bgr: np.ndarray,
    tint_percent: int,
    window_poly: list[tuple[float, float]] | None,
) -> np.ndarray:
    """Cam çokgeni içindeki cam alanını yumuşak geçişle belirgin şekilde karartır."""
    if tint_percent <= 0 or not window_poly:
        return car_bgr.copy()

    h, w = car_bgr.shape[:2]
    poly_pts = np.array([[(int(px * w), int(py * h)) for px, py in window_poly]], dtype=np.int32)

    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, poly_pts, 255)
    poly_mask = cv2.GaussianBlur(poly_mask, (15, 15), 0)

    gray = cv2.cvtColor(car_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(car_bgr, cv2.COLOR_BGR2HSV)
    glass_region = (poly_mask > 20) & (gray < 235) & (hsv[:, :, 1] < 160)

    mask_f = np.zeros((h, w), dtype=np.float32)
    mask_f[glass_region] = poly_mask[glass_region].astype(np.float32) / 255.0
    mask_f = cv2.GaussianBlur(mask_f, (11, 11), 0)

    ratio = min(1.0, max(0.0, tint_percent / 100.0))
    dark_factor = max(0.14, 1.0 - (ratio * 0.78))

    out = car_bgr.astype(np.float32)
    darkened = out * dark_factor
    alpha_3c = (mask_f * min(0.92, ratio * 0.95))[:, :, None]

    blended = darkened * alpha_3c + out * (1.0 - alpha_3c)
    return np.clip(blended, 0, 255).astype(np.uint8)


def tune_vehicle(
    car_bgr: np.ndarray,
    angle_key: str = "sag_profil",
    wheel_path: str | None = None,
    spoiler_path: str | None = None,
    tint_percent: int = 0,
    custom_wheel_offset: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Seçilen açı ve modifiye ayarlarına göre cam filmi, spoiler ve jant uygular."""
    preset = ANGLE_PRESETS.get(angle_key, ANGLE_PRESETS["sag_profil"])
    result = car_bgr.copy()

    result = apply_window_tint(result, tint_percent=tint_percent, window_poly=preset.get("window_poly"))

    if spoiler_path and Path(spoiler_path).exists():
        spoiler_img = _read_rgba_safe(spoiler_path)
        result = apply_spoiler_to_car(result, spoiler_img, preset.get("spoiler"))

    if wheel_path and Path(wheel_path).exists():
        wheel_img = _read_rgba_safe(wheel_path)
        dx, dy, scale = custom_wheel_offset
        for w_cfg in preset.get("wheels", []):
            adjusted_cfg = dict(w_cfg)
            adjusted_cfg["cx"] = adjusted_cfg["cx"] + dx
            adjusted_cfg["cy"] = adjusted_cfg["cy"] + dy
            adjusted_cfg["rx"] = adjusted_cfg["rx"] * scale
            adjusted_cfg["ry"] = adjusted_cfg["ry"] * scale
            result = apply_wheel_to_car(result, wheel_img, adjusted_cfg)

    return result