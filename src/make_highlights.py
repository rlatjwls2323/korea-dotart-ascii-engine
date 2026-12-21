"""
make_highlights.py — @k_dotart_ (김서울) 인스타그램 스토리 하이라이트 커버 3종 (1080x1080)
  - highlight_1_seoul.png   : Seoul   (롯데월드타워 테이퍼 실루엣 + 노을 태양 + 한강 윤슬)
  - highlight_2_code.png    : Code    (완벽 대칭 </> 개발자 코드 브래킷)
  - highlight_3_picture.png : Picture (완벽 대칭 레트로 미니멀 카메라 + 노을 골드 렌즈)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def render_highlight_grid(
    grid_hdr: np.ndarray,
    out_size: int = 1080,
    dot_radius_ratio: float = 0.42,
    bloom_threshold: float = 0.48,
) -> Image.Image:
    gh, gw, _ = grid_hdr.shape
    cell = out_size / float(gw)

    base = Image.new("RGB", (out_size, out_size), (10, 8, 18))
    shine = Image.new("RGB", (out_size, out_size), (0, 0, 0))

    # 버건디-바이올렛 은은한 중심 글로우 (김서울 버건디 니트 프사와 100% 톤 통일)
    yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
    r2 = ((xx - out_size * 0.5) / (out_size * 0.36)) ** 2 + ((yy - out_size * 0.5) / (out_size * 0.36)) ** 2
    bg_arr = np.array(base, dtype=np.float32)
    bg_arr += np.array([36.0, 12.0, 28.0], np.float32) * np.exp(-r2 * 1.15)[..., None]
    base = Image.fromarray(np.clip(bg_arr, 0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(base)
    sdraw = ImageDraw.Draw(shine)

    rad = cell * dot_radius_ratio
    for y in range(gh):
        cy = (y + 0.5) * cell
        for x in range(gw):
            cx = (x + 0.5) * cell
            col = grid_hdr[y, x]
            lum = float(0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2])

            nr = math.hypot((x - (gw - 1) * 0.5) / (gw * 0.5), (y - (gh - 1) * 0.5) / (gh * 0.5))
            if lum < 0.05:
                if nr < 0.92:
                    s_rad = cell * 0.14
                    fade = max(0.0, 1.0 - nr * 0.78)
                    sc = (int(18 + 20 * fade), int(13 + 10 * fade), int(28 + 18 * fade))
                    draw.ellipse([cx - s_rad, cy - s_rad, cx + s_rad, cy + s_rad], fill=sc)
                continue

            c_u8 = tuple(int(np.clip(v, 0.0, 1.0) * 255) for v in col)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=c_u8)

            if lum > 0.45:
                ir = rad * 0.52
                core = tuple(int(np.clip(v * 1.16, 0.0, 1.0) * 255) for v in col)
                draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=core)

            sh = np.clip((col - bloom_threshold) * 1.4, 0.0, 1.0)
            if float(sh.max()) > 0.02:
                s_u8 = tuple(int(v * 255) for v in sh)
                srad = rad * 1.18
                sdraw.ellipse([cx - srad, cy - srad, cx + srad, cy + srad], fill=s_u8)

    b1 = shine.filter(ImageFilter.GaussianBlur(radius=max(7, int(cell * 0.55))))
    b2 = shine.filter(ImageFilter.GaussianBlur(radius=max(22, int(cell * 1.80))))

    final = np.clip(
        np.array(base, np.float32) + np.array(b1, np.float32) * 0.55 + np.array(b2, np.float32) * 0.42,
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(final)


def stamp_pattern(grid: np.ndarray, pattern: list[str], palette: dict[str, tuple[float, float, float]]) -> None:
    gh, gw, _ = grid.shape
    ph, pw = len(pattern), len(pattern[0])
    ox = (gw - pw) // 2
    oy = (gh - ph) // 2
    for ry, row in enumerate(pattern):
        for rx, ch in enumerate(row):
            if ch in palette:
                grid[oy + ry, ox + rx] = np.array(palette[ch], dtype=np.float32)


def build_all_highlights(out_dir: Path) -> list[Path]:
    PAL = {
        "W": (1.18, 1.16, 1.22),
        "G": (1.28, 0.96, 0.52),
        "C": (1.28, 0.56, 0.46),
        "B": (0.86, 0.32, 0.46),
    }

    # 1) Seoul — 매끄럽게 좁아지는 롯데월드타워 + 노을 태양 + 윤슬 (25x25 중앙 17x15)
    g_seoul = np.zeros((25, 25, 3), dtype=np.float32)
    p_seoul = [
        "...........C.....",
        "...........W.....",
        "..........WWW....",
        "..........WWW....",
        "..........WGW....",
        "..........WWW....",
        "...GG....WWWWW...",
        "..GGGG...WWWWW...",
        "..GGGG...WWGWW...",
        "...GG...WWWWWWW..",
        "........WWWWWWW..",
        "BBBBBBBBBBBBBBBBB",
        "..GG.GGG...B.....",
        "...GGG....B......",
        "....G............",
    ]
    stamp_pattern(g_seoul, p_seoul, PAL)
    out1 = out_dir / "highlight_1_seoul.png"
    render_highlight_grid(g_seoul).save(out1, quality=96)

    # 2) Code — 완벽 좌우 대칭 </> 브래킷 (23x23 중앙 15x11)
    g_code = np.zeros((23, 23, 3), dtype=np.float32)
    p_code = [
        ".........C.....",
        ".........G.....",
        "...W....G..W...",
        "..WW....G..WW..",
        ".WW....G....WW.",
        "WW.....G.....WW",
        ".WW....G....WW.",
        "..WW..G....WW..",
        "...W..G....W...",
        ".....G.........",
        ".....C.........",
    ]
    stamp_pattern(g_code, p_code, PAL)
    out2 = out_dir / "highlight_2_code.png"
    render_highlight_grid(g_code).save(out2, quality=96)

    # 3) Picture — 완벽 중앙 대칭 레트로 도트 카메라 + 노을 렌즈 (23x23 중앙 15x11)
    g_pic = np.zeros((23, 23, 3), dtype=np.float32)
    p_pic = [
        ".....WWWWW.....",
        "....W.....W....",
        ".WWWWWWWWWWWWW.",
        "W...........C.W",
        "W.....GGG.....W",
        "W....G.W.G....W",
        "W....GW.WG....W",
        "W....G.W.G....W",
        "W.....GGG.....W",
        "W.............W",
        ".WWWWWWWWWWWWW.",
    ]
    stamp_pattern(g_pic, p_pic, PAL)
    out3 = out_dir / "highlight_3_picture.png"
    render_highlight_grid(g_pic).save(out3, quality=96)

    return [out1, out2, out3]


if __name__ == "__main__":
    paths = build_all_highlights(Path(__file__).parent)
    for p in paths:
        print("Saved:", p)

