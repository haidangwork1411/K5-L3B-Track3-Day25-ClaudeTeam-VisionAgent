"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    return [round(x1 * img_w / 1000), round(y1 * img_h / 1000),
            round(x2 * img_w / 1000), round(y2 * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    line = max(3, round(max(w, h) / 250))
    font_size = max(12, round(max(w, h) / 50))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 không nhận size
        font = ImageFont.load_default()

    def text_with_background(x, y, text, background):
        left, top, right, bottom = draw.textbbox((x, y), text, font=font)
        draw.rectangle([left - 2, top - 2, right + 2, bottom + 2], fill=background)
        draw.text((x, y), text, fill=(255, 255, 255), font=font)

    # GOLD ghi phía trên box, PRED ghi phía dưới để hai nhãn không đè nhau khi box trùng
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        same_box = label == "PRED" and gold_box and [x1, y1, x2, y2] == norm1000_to_pixels(gold_box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=1 if same_box else line)
        label_y = y1 - font_size - 4 if label == "GOLD" else y2 + 4
        text_with_background(x1 + 2, min(max(label_y, 0), h - font_size - 4), label, color)

    if caption:
        text_with_background(4, 4, caption, (0, 0, 0))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path
