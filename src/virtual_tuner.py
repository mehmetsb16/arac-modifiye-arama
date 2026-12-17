from pathlib import Path
import cv2
import numpy as np


ANGLE_PRESETS = {
    "sag_profil": {
        "label": "Sağ Profil",
        "wheels": [
            {"cx": 0.24, "cy": 0.72, "rx": 0.085, "ry": 0.145, "angle": 0.0},
            {"cx": 0.75, "cy": 0.72, "rx": 0.085, "ry": 0.145, "angle": 0.0},
        ],
        "spoiler": {"cx": 0.84, "cy": 0.37, "width_ratio": 0.18, "tilt": -12.0},
        "window_roi": (0.30, 0.28, 0.72, 0.52),
    },
    "sol_profil": {
        "label": "Sol Profil",
        "wheels": [
            {"cx": 0.25, "cy": 0.72, "rx": 0.085, "ry": 0.145, "angle": 0.0},
            {"cx": 0.76, "cy": 0.72, "rx": 0.085, "ry": 0.145, "angle": 0.0},
        ],
        "spoiler": {"cx": 0.16, "cy": 0.37, "width_ratio": 0.18, "tilt": 12.0},
        "window_roi": (0.28, 0.28, 0.70, 0.52),
    },
    "on_capraz": {
        "label": "Ön Çapraz",
        "wheels": [
            {"cx": 0.28, "cy": 0.73, "rx": 0.072, "ry": 0.130, "angle": -10.0},
            {"cx": 0.78, "cy": 0.69, "rx": 0.055, "ry": 0.105, "angle": -8.0},
        ],
        "spoiler": None,
        "window_roi": (0.26, 0.30, 0.76, 0.54),
    },
    "arka_capraz": {
        "label": "Arka Çapraz",
        "wheels": [
            {"cx": 0.22, "cy": 0.69, "rx": 0.055, "ry": 0.105, "angle": 8.0},
            {"cx": 0.72, "cy": 0.73, "rx": 0.072, "ry": 0.130, "angle": 10.0},
        ],
        "spoiler": {"cx": 0.50, "cy": 0.34, "width_ratio": 0.38, "tilt": 0.0},
        "window_roi": (0.25, 0.28, 0.75, 0.52),
    },
}


def apply_wheel_to_car(car_bgr: np.ndarray, wheel_bgra: np.ndarray, wheel_cfg: dict) -> np.ndarray:
    """BGRA jant gorselini secilen acinin elips boyut ve egimine gore araca yerlestirir."""
    if wheel_bgra is None or wheel_cfg is None:
        return car_bgr.copy()

    h, w = car_bgr.shape[:2]
    cx = int(wheel_cfg["cx"] * w)
    cy = int(wheel_cfg["cy"] * h)
    target_w = max(16, int(wheel_cfg["rx"] * 2 * w))
    target_h = max(16, int(wheel_cfg["ry"] * 2 * h))

    resized = cv2.resize(wheel_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)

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
    x2 = x1 + target_w
    y2 = y1 + target_h

    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = target_w - max(0, x2 - w)
    src_y2 = target_h - max(0, y2 - h)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(w, x2)
    dst_y2 = min(h, y2)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2 or src_x1 >= src_x2 or src_y1 >= src_y2:
        return car_bgr.copy()

    out = car_bgr.copy()
    patch = resized[src_y1:src_y2, src_x1:src_x2]
    if patch.shape[2] == 4:
        alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0)
        fg = patch[:, :, :3].astype(np.float32)
        bg = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
        blended = fg * alpha + bg * (1.0 - alpha)
        out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        out[dst_y1:dst_y2, dst_x1:dst_x2] = patch[:, :, :3]

    return out


def apply_spoiler_to_car(car_bgr: np.ndarray, spoiler_bgra: np.ndarray, spoiler_cfg: dict | None) -> np.ndarray:
    """Spoiler gorselini aktif acida uygun konuma ve genislige gore yerlestirir."""
    if spoiler_bgra is None or spoiler_cfg is None:
        return car_bgr.copy()

    h, w = car_bgr.shape[:2]
    target_w = max(24, int(spoiler_cfg["width_ratio"] * w))
    src_h, src_w = spoiler_bgra.shape[:2]
    aspect = src_h / max(1, src_w)
    target_h = max(12, int(target_w * aspect))

    resized = cv2.resize(spoiler_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)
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
    src_x2 = target_w - max(0, x1 + target_w - w)
    src_y2 = target_h - max(0, y1 + target_h - h)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(w, x1 + target_w)
    dst_y2 = min(h, y1 + target_h)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2 or src_x1 >= src_x2 or src_y1 >= src_y2:
        return car_bgr.copy()

    out = car_bgr.copy()
    patch = resized[src_y1:src_y2, src_x1:src_x2]
    if patch.shape[2] == 4:
        alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * 0.92
        fg = patch[:, :, :3].astype(np.float32)
        bg = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
        blended = fg * alpha + bg * (1.0 - alpha)
        out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        out[dst_y1:dst_y2, dst_x1:dst_x2] = patch[:, :, :3]

    return out


def apply_window_tint(car_bgr: np.ndarray, tint_percent: int, window_roi: tuple[float, float, float, float] | None) -> np.ndarray:
    """Cam bolgesi adaylarini HSV parlaklik/doygunluk maskesiyle secip cam filmi koyulugu uygular."""
    if tint_percent <= 0 or window_roi is None:
        return car_bgr.copy()

    strength = min(0.85, max(0.0, tint_percent / 100.0))
    h, w = car_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = window_roi
    x1, y1 = max(0, int(rx1 * w)), max(0, int(ry1 * h))
    x2, y2 = min(w, int(rx2 * w)), min(h, int(ry2 * h))

    if x1 >= x2 or y1 >= y2:
        return car_bgr.copy()

    out = car_bgr.copy()
    roi = out[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Cam yansimalarini ve koyu cam tonlarini yakalayan maske
    mask = (hsv[:, :, 2] > 65) & (hsv[:, :, 1] < 140)
    mask_u8 = mask.astype(np.uint8) * 255
    mask_u8 = cv2.medianBlur(mask_u8, 5)

    darkened = (roi.astype(np.float32) * (1.0 - 0.65 * strength)).astype(np.uint8)
    alpha_3c = ((mask_u8.astype(np.float32) / 255.0) * strength)[:, :, None]
    blended = darkened.astype(np.float32) * alpha_3c + roi.astype(np.float32) * (1.0 - alpha_3c)
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def tune_vehicle(
    car_bgr: np.ndarray,
    angle_key: str = "sag_profil",
    wheel_path: str | None = None,
    spoiler_path: str | None = None,
    tint_percent: int = 0,
    custom_wheel_offset: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Secilen aci ve modifiye ayarlarina gore jant, spoiler ve cam filmi uygular."""
    preset = ANGLE_PRESETS.get(angle_key, ANGLE_PRESETS["sag_profil"])
    result = car_bgr.copy()

    # 1. Cam filmi uygulaması
    result = apply_window_tint(result, tint_percent=tint_percent, window_roi=preset.get("window_roi"))

    # 2. Spoiler uygulaması
    if spoiler_path and Path(spoiler_path).exists():
        spoiler_img = cv2.imread(spoiler_path, cv2.IMREAD_UNCHANGED)
        result = apply_spoiler_to_car(result, spoiler_img, preset.get("spoiler"))

    # 3. Jant uygulaması
    if wheel_path and Path(wheel_path).exists():
        wheel_img = cv2.imread(wheel_path, cv2.IMREAD_UNCHANGED)
        dx, dy, scale = custom_wheel_offset
        for w_cfg in preset.get("wheels", []):
            adjusted_cfg = dict(w_cfg)
            adjusted_cfg["cx"] = adjusted_cfg["cx"] + dx
            adjusted_cfg["cy"] = adjusted_cfg["cy"] + dy
            adjusted_cfg["rx"] = adjusted_cfg["rx"] * scale
            adjusted_cfg["ry"] = adjusted_cfg["ry"] * scale
            result = apply_wheel_to_car(result, wheel_img, adjusted_cfg)

    return result


if __name__ == "__main__":
    sample_car = np.full((600, 1000, 3), (210, 210, 210), dtype=np.uint8)
    sample_wheel = Path("data/clean_parts/jant_01_dy_gunmetal.png")
    out_img = tune_vehicle(
        sample_car,
        angle_key="sag_profil",
        wheel_path=str(sample_wheel) if sample_wheel.exists() else None,
        tint_percent=50,
    )
    print("Virtual tuner test çıktısı boyutu:", out_img.shape)