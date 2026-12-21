"""
make_thumbnail.py — 한강 노을 도트/아스키아트 쇼츠·릴스 썸네일 생성기 (1080x1920)
  - Style A : 중앙 정렬 시네마틱 포스터형 (참고 이미지 1 스타일)
  - Style B : 좌측 정렬 볼드 타이포 + 하단 코드 노출형 (참고 이미지 2 스타일)

사용 예시:
  python make_thumbnail.py --spot lotte --style a --title "개발자가 그린 서울"
  python make_thumbnail.py --spot lotte --style b --title "코드로 그린" --title2 "서울의 노을"
  python make_thumbnail.py --spot yeouido --style a --title "개발자가 그린 서울" --sub "노들섬 · 여의도 한강 노을"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import ascii_3d_engine as a3d
import christmas_reveal as cr
import hangang_sunset as hs
import snowglobe_3d_ascii as sg


FONT_VF = Path(r"C:\Windows\Fonts\NotoSansKR-VF.ttf")
FONT_FALLBACK_BOLD = Path(r"C:\Windows\Fonts\malgunbd.ttf")
FONT_MONO = Path(r"C:\Windows\Fonts\consola.ttf")


def load_kr_font(size: int, weight: int = 900) -> ImageFont.FreeTypeFont:
    if FONT_VF.exists():
        font = ImageFont.truetype(str(FONT_VF), size)
        try:
            font.set_variation_by_axes([weight])
        except Exception:
            pass
        return font
    return ImageFont.truetype(str(FONT_FALLBACK_BOLD), size)


def load_mono_font(size: int) -> ImageFont.FreeTypeFont:
    for p in (
        Path(r"C:\Windows\Fonts\CascadiaMono.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
        FONT_FALLBACK_BOLD,
    ):
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def render_base_reels_frame(spot: str, t: float, winter: bool = False, drop_t: float = 5.0) -> Image.Image:
    if spot == "snowglobe":
        app = sg.SnowGlobe3DApp(drop_t=drop_t, show_code=True, reels_hd=True)
    elif spot == "christmas3d":
        app = a3d.Ascii3DApp(drop_t=drop_t, show_code=True, reels_hd=True)
    elif spot == "christmas":
        app = cr.ChristmasDotApp(drop_t=drop_t, show_code=True, reels_hd=True)
    else:
        app = hs.DotBloomApp(spot=spot, show_code=True, winter_mode=winter, reels_hd=True)
    surf = app.render_frame(t)
    raw = pygame.image.tobytes(surf, "RGB")
    img = Image.frombytes("RGB", surf.get_size(), raw)
    pygame.quit()
    return img


def apply_vertical_gradient(img: Image.Image, y_start: int, y_end: int, max_alpha: int, color=(6, 5, 13)) -> Image.Image:
    w, h = img.size
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, 0] = color[0]
    arr[:, :, 1] = color[1]
    arr[:, :, 2] = color[2]

    ys = np.arange(h, dtype=np.float32)
    f = np.clip((ys - y_start) / max(1.0, float(y_end - y_start)), 0.0, 1.0)
    # 부드러운 S-커브 페이드
    f = f * f * (3.0 - 2.0 * f)
    arr[:, :, 3] = (f * max_alpha).astype(np.uint8)[:, None]
    grad = Image.fromarray(arr, mode="RGBA")
    return Image.alpha_composite(img.convert("RGBA"), grad)


def draw_text_with_glow(
    base: Image.Image,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    glow_color: tuple[int, int, int, int] = (255, 185, 130, 95),
    shadow_offset: tuple[int, int] = (0, 8),
    shadow_alpha: int = 195,
    anchor: str = "mm",
    blur_radius: int = 16,
) -> Image.Image:
    w, h = base.size

    # 1) 부드러운 다크 드롭 섀도우 (작은 썸네일에서도 가독성 극대화)
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sd.text((pos[0] + shadow_offset[0], pos[1] + shadow_offset[1]), text, font=font, fill=(5, 4, 12, shadow_alpha), anchor=anchor)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))

    # 2) 은은한 노을빛 아우라 글로우
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.text(pos, text, font=font, fill=glow_color, anchor=anchor)
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 3) 선명한 본문 텍스트
    txt_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_layer)
    td.text(pos, text, font=font, fill=fill, anchor=anchor)

    out = Image.alpha_composite(base, shadow_layer)
    out = Image.alpha_composite(out, glow_layer)
    out = Image.alpha_composite(out, txt_layer)
    return out


def draw_top_badge(base: Image.Image, spot: str) -> Image.Image:
    """참고 이미지 1 스타일의 상단 미니멀 Python 코드 아트 배지 (1080p / 2K 자동 스케일)."""
    w, h = base.size
    sc = w / 1080.0
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    font_tag = load_kr_font(int(round(26 * sc)), weight=700)
    font_py = load_mono_font(int(round(24 * sc)))

    pill_y = int(round(54 * sc))
    left_txt = "PY"
    right_txt = "코드 아트 · Python"

    l_box = d.textbbox((0, 0), left_txt, font=font_py)
    r_box = d.textbbox((0, 0), right_txt, font=font_tag)
    lw = (l_box[2] - l_box[0]) + int(round(34 * sc))
    rw = (r_box[2] - r_box[0]) + int(round(44 * sc))
    gap = int(round(12 * sc))
    total_w = lw + gap + rw
    x0 = (w - total_w) // 2
    ph = int(round(50 * sc))
    rad = ph // 2

    d.rounded_rectangle([x0, pill_y, x0 + lw, pill_y + ph], radius=rad, fill=(134, 152, 232, 225))
    d.text((x0 + lw // 2, pill_y + ph // 2), left_txt, font=font_py, fill=(12, 10, 24, 255), anchor="mm")

    rx0 = x0 + lw + gap
    d.rounded_rectangle([rx0, pill_y, rx0 + rw, pill_y + ph], radius=rad, fill=(246, 242, 250, 232))
    d.text((rx0 + rw // 2, pill_y + ph // 2 - 1), right_txt, font=font_tag, fill=(22, 16, 36, 255), anchor="mm")

    return Image.alpha_composite(base, overlay)


def make_style_a(
    base_rgb: Image.Image,
    spot: str,
    eyebrow: str,
    title: str,
    title2: str,
    sub: str,
) -> Image.Image:
    """Style A: 중앙 정렬 시네마틱 포스터형 (1080p / 2K 자동 스케일)."""
    w, h = base_rgb.size
    sc = w / 1080.0
    img = apply_vertical_gradient(base_rgb, y_start=int(round(1130 * sc)), y_end=int(round(1340 * sc)), max_alpha=246, color=(6, 5, 13))
    img = apply_vertical_gradient(img, y_start=int(round(1340 * sc)), y_end=h, max_alpha=250, color=(5, 4, 11))

    top_arr = np.zeros((h, w, 4), dtype=np.uint8)
    top_arr[:, :, :3] = (8, 6, 18)
    ys = np.arange(h, dtype=np.float32)
    tf = 1.0 - np.clip(ys / (165.0 * sc), 0.0, 1.0)
    top_arr[:, :, 3] = (tf * tf * 135).astype(np.uint8)[:, None]
    img = Image.alpha_composite(img, Image.fromarray(top_arr, mode="RGBA"))

    img = draw_top_badge(img, spot)

    font_eye = load_kr_font(int(round(42 * sc)), weight=700)
    font_sub = load_kr_font(int(round(34 * sc)), weight=500)
    eye_col = (138, 244, 222, 255) if spot == "snowglobe" else (255, 210, 176, 255)
    eye_glow = (60, 215, 195, 95) if spot == "snowglobe" else (255, 160, 120, 90)
    main_glow = (120, 232, 224, 95) if spot == "snowglobe" else (255, 195, 145, 95)

    if title2:
        font_main = load_kr_font(int(round(106 * sc)), weight=900)
        img = draw_text_with_glow(
            img, (w // 2, int(round(1315 * sc))), eyebrow, font_eye,
            fill=eye_col, glow_color=eye_glow, blur_radius=int(round(12 * sc)), shadow_offset=(0, int(round(8 * sc))),
        )
        img = draw_text_with_glow(
            img, (w // 2, int(round(1425 * sc))), title, font_main,
            fill=(255, 253, 250, 255), glow_color=main_glow, blur_radius=int(round(18 * sc)), shadow_offset=(0, int(round(8 * sc))),
        )
        img = draw_text_with_glow(
            img, (w // 2, int(round(1545 * sc))), title2, font_main,
            fill=(255, 240, 214, 255), glow_color=main_glow, blur_radius=int(round(20 * sc)), shadow_offset=(0, int(round(8 * sc))),
        )
        if sub:
            img = draw_text_with_glow(
                img, (w // 2, int(round(1648 * sc))), sub, font_sub,
                fill=(178, 194, 214, 240), glow_color=(80, 145, 165, 50), blur_radius=int(round(8 * sc)), shadow_offset=(0, int(round(4 * sc))),
            )
    else:
        main_size = int(round((106 if len(title) >= 9 else 120) * sc))
        font_main = load_kr_font(main_size, weight=900)
        img = draw_text_with_glow(
            img, (w // 2, int(round(1358 * sc))), eyebrow, font_eye,
            fill=eye_col, glow_color=eye_glow, blur_radius=int(round(12 * sc)), shadow_offset=(0, int(round(8 * sc))),
        )
        img = draw_text_with_glow(
            img, (w // 2, int(round(1482 * sc))), title, font_main,
            fill=(255, 253, 250, 255), glow_color=main_glow, blur_radius=int(round(20 * sc)), shadow_offset=(0, int(round(8 * sc))),
        )
        if sub:
            img = draw_text_with_glow(
                img, (w // 2, int(round(1604 * sc))), sub, font_sub,
                fill=(178, 194, 214, 240), glow_color=(80, 145, 165, 50), blur_radius=int(round(8 * sc)), shadow_offset=(0, int(round(4 * sc))),
            )

    return img.convert("RGB")


def make_style_b(
    base_rgb: Image.Image,
    spot: str,
    eyebrow: str,
    title: str,
    title2: str,
    sub: str,
) -> Image.Image:
    """Style B: 좌측 정렬 볼드 2줄 타이포 + 하단 상태바·코드 무겹침 노출형 (1080p / 2K 자동 스케일)."""
    w, h = base_rgb.size
    sc = w / 1080.0
    img = base_rgb.convert("RGBA")

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y_mask = np.clip((yy - 950.0 * sc) / (230.0 * sc), 0.0, 1.0) * (yy < 1244.0 * sc).astype(np.float32)
    x_mask = 1.0 - np.clip((xx - 440.0 * sc) / (360.0 * sc), 0.0, 1.0)
    corner_alpha = (y_mask * (0.45 + 0.55 * x_mask) * 190.0).astype(np.uint8)
    vig = np.zeros((h, w, 4), dtype=np.uint8)
    vig[:, :, :3] = (7, 6, 15)
    vig[:, :, 3] = corner_alpha
    img = Image.alpha_composite(img, Image.fromarray(vig, mode="RGBA"))

    font_meta = load_mono_font(int(round(22 * sc)))
    if spot == "lotte":
        meta_txt = "seoul · 18:14   |   lotte tower · yunseul"
    elif spot == "yeouido":
        meta_txt = "seoul · 18:14   |   yeouido 63 · yunseul"
    elif spot == "christmas3d":
        meta_txt = "ascii 3d · 360°   |   180 lights · python"
    elif spot == "snowglobe":
        meta_txt = "aurora 3d · 2K   |   52,992 ascii · python"
    else:
        meta_txt = "dec · 23:59   |   winter window · lights on"
    img = draw_text_with_glow(
        img, (int(round(52 * sc)), int(round(62 * sc))), meta_txt, font_meta,
        fill=(186, 232, 236, 220) if spot == "snowglobe" else (216, 198, 228, 215), glow_color=(0, 0, 0, 0),
        shadow_offset=(0, int(round(3 * sc))), shadow_alpha=150, anchor="lm", blur_radius=int(round(4 * sc)),
    )

    left_x = int(round(56 * sc))
    font_main1 = load_kr_font(int(round(96 * sc)), weight=900)
    font_main2 = load_kr_font(int(round(106 * sc)), weight=900)

    line1 = title
    line2 = title2 if title2 else "서울의 노을"
    g_col2 = (92, 238, 216, 95) if spot == "snowglobe" else (255, 180, 125, 90)
    f_col2 = (182, 250, 236, 255) if spot == "snowglobe" else (255, 238, 208, 255)
    img = draw_text_with_glow(
        img, (left_x, int(round(1068 * sc))), line1, font_main1,
        fill=(255, 253, 250, 255), glow_color=(140, 228, 230, 75) if spot == "snowglobe" else (255, 195, 145, 70),
        shadow_offset=(0, int(round(7 * sc))), shadow_alpha=220, anchor="lm", blur_radius=int(round(14 * sc)),
    )
    img = draw_text_with_glow(
        img, (left_x, int(round(1184 * sc))), line2, font_main2,
        fill=f_col2, glow_color=g_col2,
        shadow_offset=(0, int(round(7 * sc))), shadow_alpha=225, anchor="lm", blur_radius=int(round(16 * sc)),
    )

    if sub:
        font_sub = load_kr_font(int(round(28 * sc)), weight=700)
        img = draw_text_with_glow(
            img, (w // 2, int(round(1842 * sc))), sub, font_sub,
            fill=(232, 238, 246, 228), glow_color=(0, 0, 0, 0),
            shadow_offset=(0, int(round(3 * sc))), shadow_alpha=190, anchor="mm", blur_radius=int(round(6 * sc)),
        )

    return img.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="도트/아스키아트 쇼츠·릴스 썸네일 생성기 (1080x1920)")
    parser.add_argument("--spot", choices=("lotte", "yeouido", "christmas", "christmas3d", "snowglobe"), default="lotte")
    parser.add_argument("--style", choices=("a", "b"), default="a", help="a: 중앙 포스터형 / b: 좌측 볼드 코드형")
    parser.add_argument("--time", type=float, default=None, help="배경 프레임 시각(초). 미지정 시 피크 시각 자동 선택")
    parser.add_argument("--drop", type=float, default=None, help="리빌 스팟 드롭 시각(초, 미지정 시 스팟 기본값)")
    parser.add_argument("--eyebrow", type=str, default="파이썬 아스키아트")
    parser.add_argument("--title", type=str, default=None, help="메인 타이틀 1줄 (미지정 시 스타일·스팟별 기본 문구)")
    parser.add_argument("--title2", type=str, default=None, help="메인 타이틀 2줄 (Style B 미지정 시 스팟별 기본 문구)")
    parser.add_argument("--sub", type=str, default=None, help="서브 문구/워터마크 (미지정 시 스타일·스팟별 자동 적용, '' 입력 시 숨김)")
    parser.add_argument("--winter", action="store_true")
    parser.add_argument("--out", type=str, default="output/thumbnail.png")
    args = parser.parse_args()

    drop_t = args.drop if args.drop is not None else 5.0

    if args.style == "a":
        if args.spot == "snowglobe":
            default_title = "3D 오로라 스노우볼"
            default_sub = "파이썬 2K 북극 오로라 · 소용돌이 눈보라"
        elif args.spot in ("christmas", "christmas3d"):
            default_title = "3D ASCII 트리" if args.spot == "christmas3d" else "코드로 켠 크리스마스"
            default_sub = "파이썬 3D 포인트 클라우드 · 360° 회전" if args.spot == "christmas3d" else "눈 오는 겨울밤 창가 · Python"
        else:
            default_title = "개발자가 그린 서울"
            default_sub = "뚝섬 한강 노을 · 롯데월드타워" if args.spot == "lotte" else "노들섬 · 여의도 한강 노을"
        title = args.title if args.title is not None else default_title
        title2 = args.title2 if args.title2 is not None else ""
    else:
        if args.spot == "snowglobe":
            default_title = "AURORA GLOBE"
            default_title2 = "IN PYTHON"
            default_sub = "PYTHON | 코드로 만든 2K 오로라 스노우볼"
        elif args.spot == "christmas3d":
            default_title = "3D ASCII TREE"
            default_title2 = "IN PYTHON"
            default_sub = "PYTHON | 코드로 만든 3D 크리스마스 트리"
        elif args.spot == "christmas":
            default_title = "CHRISTMAS"
            default_title2 = "IN PYTHON"
            default_sub = "PYTHON | 코드로 켜는 크리스마스 트리"
        elif args.spot == "lotte":
            default_title = "코드로 그린"
            default_title2 = "서울의 노을"
            default_sub = "PYTHON | SEOUL SUNSET"
        else:
            default_title = "코드로 그린"
            default_title2 = "한강의 윤슬"
            default_sub = "PYTHON | YEOUIDO SUNSET"
        title = args.title if args.title is not None else default_title
        title2 = args.title2 if args.title2 is not None else default_title2

    sub = args.sub if args.sub is not None else default_sub

    # 각 스팟별 가장 화려한 피크 시점 자동 적용
    if args.time is not None:
        peak_t = args.time
    elif args.spot == "lotte":
        peak_t = 14.0
    elif args.spot == "yeouido":
        peak_t = 16.7
    elif args.spot == "christmas3d":
        peak_t = drop_t + 0.35
    elif args.spot == "snowglobe":
        peak_t = drop_t + 0.25
    else:
        peak_t = drop_t + 0.25

    base_rgb = render_base_reels_frame(args.spot, peak_t, winter=args.winter, drop_t=drop_t)

    if args.style == "a":
        result = make_style_a(base_rgb, args.spot, args.eyebrow, title, title2, sub)
    else:
        result = make_style_b(base_rgb, args.spot, args.eyebrow, title, title2, sub)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path, quality=96)
    print(f"Thumbnail saved: {out_path} (spot={args.spot}, style={args.style}, t={peak_t:.1f}s)")


if __name__ == "__main__":
    main()
