"""
midnight_snow_express_3d.py — 「눈 내리는 12월의 심야 서울 기차 (Midnight Snow Express · v3 High-Detail)」
  - PS1 레트로 로우폴리 3D OpenGL(moderngl · RTX 5070 GPU 가속) + 2K QHD(1440x2560) 릴스 엔진
  - 고밀도 레트로 픽셀 해상도 480x552 -> 3x 크립 정수 업스케일(1440x1656) + 시네마틱 광학 블룸
  - 18종 고밀도 128x128 프로시저럴 PS1 픽셀 텍스처(Texture2DArray, GL_NEAREST) · 12채널 동적 포인트 라이트
  - 6컷 시네마틱 스토리보드 (총 22.0초 · 30fps) & 하단 컷별 실시간 파이썬 코드 연동 타이핑:
      * Shot 1 (0.0~3.6s · the snow express)  : 살바퀴·피스톤·헤드라이트 광선·석탄차 디테일 증기기관차
      * Shot 2 (3.6~7.2s · the warm cabin)    : 크리스마스 트리·솔잎 가랜드·다색 꼬마전구·리스로 가득한 원목 객실
      * Shot 3 (7.2~10.8s · cocoa & the cat)  : 지팡이 사탕·마시멜로 코코아 & 볼살·수염·빨간 줄무늬 목도리 고양이
      * Shot 4 (10.8~14.4s · han river bridge): 창밖 한강 철교 너머 곡면 유리 커튼월·V자 크라운 롯데타워 & 서울 야경
      * Shot 5 (14.4~18.2s · midnight fireworks): 자정(00:00) 서울 상공 3D 오로라 & 방사형 신년 불꽃놀이
      * Shot 6 (18.2~22.0s · welcome 2027)    : 한강을 건너는 심야 기차 위로 빛나는 3D 골드 '2027' 피날레
  - 100% 순수 파이썬 오리지널 (저작권 리스크 ZERO · GitHub 포트폴리오 공개 가능)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import moderngl
import numpy as np

if any(flag in sys.argv for flag in ("--preview", "--mp4", "--sample", "--sheet")):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ---------------------------------------------------------------------------
# 2K QHD (1440x2560) & 고밀도 레트로 PS1 내부 해상도 상수 (3x 크립 정수 스케일!)
# ---------------------------------------------------------------------------
TAU = 2.0 * math.pi
FPS = 30

RETRO_W, RETRO_H = 480, 552               # 3x integer upscale -> 1440 x 1656 (1.78x sharper detail!)
ART_W, ART_H = RETRO_W * 3, RETRO_H * 3   # 1440 x 1656
BAR_H = 84
CODE_H = 2560 - ART_H - BAR_H             # 820 (total 2560 = exact 9:16 2K QHD)
SAFE_PAD_X = 148
SAFE_CODE_CHARS = 60
TOTAL_SECONDS = 23.0

SHOTS: list[tuple[float, float, str, str]] = [
    (0.0, 3.6, "the snow express", "def build_locomotive"),
    (3.6, 7.2, "christmas cabin", "def build_cabin_interior"),
    (7.2, 10.8, "cocoa & the cat", "def build_cat_and_cocoa"),
    (10.8, 14.4, "han river bridge", "def build_seoul_skyline"),
    (14.4, 18.2, "midnight fireworks", "def build_fireworks_aurora"),
    (18.2, 23.0, "goodbye 2026 -> 2027", "def build_finale_2027"),
]

# Texture IDs in Texture2DArray (18 layers x 128x128)
TEX_PLAIN = 0
TEX_WOOD_DARK = 1
TEX_WOOD_FLOOR = 2
TEX_VELVET_RED = 3
TEX_CARPET = 4
TEX_WALLPAPER = 5
TEX_CURTAIN = 6
TEX_BRASS = 7
TEX_STEEL = 8
TEX_SNOW = 9
TEX_TRUSS = 10
TEX_SKY = 11
TEX_COCOA = 12
TEX_CAT_FUR = 13
TEX_LED = 14
TEX_FROST = 15
TEX_TOWER_GLASS = 16
TEX_PINE = 17


# ---------------------------------------------------------------------------
# 3D 수학 및 카메라 행렬 헬퍼
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp01((x - e0) / (e1 - e0 + 1e-6))
    return t * t * (3.0 - 2.0 * t)


def lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def perspective_mat(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_mat(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    e = np.array(eye, dtype=np.float32)
    t = np.array(target, dtype=np.float32)
    u = np.array(up, dtype=np.float32)
    f = t - e
    f /= np.linalg.norm(f) + 1e-8
    s = np.cross(f, u)
    s /= np.linalg.norm(s) + 1e-8
    un = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = un
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, e))
    m[1, 3] = -float(np.dot(un, e))
    m[2, 3] = float(np.dot(f, e))
    return m


def rot_matrix(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (mz @ my @ mx).astype(np.float32)


# ---------------------------------------------------------------------------
# 18종 고밀도 128x128 순수 프로시저럴 PS1 픽셀 텍스처 생성기
# ---------------------------------------------------------------------------
def build_ps1_textures() -> np.ndarray:
    """18 x 128 x 128 x 3 uint8 배열 생성 (GL_NEAREST 타일링 완벽 대응)."""
    n_tex, S = 18, 128
    atlas = np.zeros((n_tex, S, S, 3), dtype=np.uint8)
    rng = np.random.default_rng(20261231)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    def put(idx: int, arr: np.ndarray) -> None:
        atlas[idx] = np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    # 0: plain (subtle film grain)
    put(TEX_PLAIN, np.ones((S, S, 3)) * 0.96 + rng.uniform(-0.025, 0.025, (S, S, 1)))

    # 1: wood_dark (rich walnut panels with beveled molding & fine grain)
    grain = np.sin(yy * 0.34 + np.sin(xx * 0.12) * 2.1) * 0.065 + rng.uniform(-0.03, 0.03, (S, S))
    plank = ((xx.astype(np.int32) % 24) == 0).astype(np.float32) * -0.18
    bevel = ((xx.astype(np.int32) % 24) == 1).astype(np.float32) * 0.06
    put(TEX_WOOD_DARK, np.stack([0.38 + grain + plank + bevel, 0.23 + grain * 0.72 + plank, 0.14 + grain * 0.5 + plank], axis=-1))

    # 2: wood_floor (warm oak floorboards with staggered joints)
    grain2 = np.sin(xx * 0.28 + np.sin(yy * 0.16) * 1.6) * 0.055 + rng.uniform(-0.028, 0.028, (S, S))
    seam_y = ((yy.astype(np.int32) % 24) == 0).astype(np.float32) * -0.15
    seam_x = (((xx.astype(np.int32) + (yy.astype(np.int32) // 24) * 37) % 64) == 0).astype(np.float32) * -0.12
    put(TEX_WOOD_FLOOR, np.stack([0.52 + grain2 + seam_y + seam_x, 0.34 + grain2 * 0.8 + seam_y, 0.20 + grain2 * 0.6 + seam_y], axis=-1))

    # 3: velvet_red (deep quilted crimson plush + stitched diamond seams)
    tuft = np.exp(-((((xx % 24) - 12.0) ** 2 + ((yy % 24) - 12.0) ** 2) / 18.0)) * -0.18
    stitch = (np.abs(((xx + yy) % 24) - 12) < 1.0).astype(np.float32) * -0.06
    weave = (((xx.astype(np.int32) + yy.astype(np.int32)) % 2) * 0.03 - 0.015)
    put(TEX_VELVET_RED, np.stack([0.62 + tuft + stitch + weave, 0.12 + tuft * 0.4 + weave, 0.15 + tuft * 0.4 + weave], axis=-1))

    # 4: carpet_runner (ornate burgundy + antique gold Christmas Persian runner)
    c4 = np.zeros((S, S, 3), dtype=np.float32)
    c4[:, :] = (0.48, 0.10, 0.14)
    border = (xx < 12) | (xx >= S - 12)
    gold_line = ((xx >= 12) & (xx < 17)) | ((xx >= S - 17) & (xx < S - 12))
    green_in = ((xx >= 17) & (xx < 22)) | ((xx >= S - 22) & (xx < S - 17))
    diamond = (np.abs((xx % 24) - 12) + np.abs((yy % 24) - 12)) <= 6
    c4[border] = (0.26, 0.06, 0.09)
    c4[gold_line] = (0.86, 0.70, 0.30)
    c4[green_in] = (0.14, 0.30, 0.18)
    c4[diamond & (~border) & (~gold_line) & (~green_in)] = (0.78, 0.58, 0.24)
    c4 += rng.uniform(-0.03, 0.03, (S, S, 1))
    put(TEX_CARPET, c4)

    # 5: wallpaper_gold (Victorian cream-and-gold stripes with tiny holly motif)
    stripe = ((xx.astype(np.int32) % 16) < 4).astype(np.float32)
    c5 = np.stack([0.78 + stripe * 0.09, 0.70 + stripe * 0.06, 0.54 + stripe * 0.02], axis=-1)
    holly = ((xx.astype(np.int32) % 32 == 16) & (yy.astype(np.int32) % 32 == 16))
    c5[holly] = (0.78, 0.16, 0.18)
    c5 += rng.uniform(-0.02, 0.02, (S, S, 1))
    put(TEX_WALLPAPER, c5)

    # 6: curtain_plaid (festive Christmas red/forest-green/gold tartan plaid!)
    c6 = np.zeros((S, S, 3), dtype=np.float32)
    c6[:, :] = (0.12, 0.28, 0.18)
    band_r = ((xx.astype(np.int32) % 32) < 10) | ((yy.astype(np.int32) % 32) < 10)
    band_g = ((xx.astype(np.int32) % 32) == 16) | ((yy.astype(np.int32) % 32) == 16)
    band_w = ((xx.astype(np.int32) % 32) == 4) | ((yy.astype(np.int32) % 32) == 4)
    c6[band_r] = c6[band_r] * 0.35 + np.array([0.56, 0.08, 0.10])
    c6[band_g] = (0.90, 0.76, 0.32)
    c6[band_w] = (0.86, 0.84, 0.76)
    put(TEX_CURTAIN, c6)

    # 7: brass_gold (brushed antique brass with subtle metallic sheen)
    br = np.sin(xx * 0.35) * 0.07 + np.cos(yy * 0.18) * 0.04 + rng.uniform(-0.03, 0.03, (S, S))
    put(TEX_BRASS, np.stack([0.88 + br, 0.68 + br * 0.85, 0.26 + br * 0.5], axis=-1))

    # 8: steel_dark (riveted midnight-blue locomotive iron plates with bolts!)
    c8 = np.zeros((S, S, 3), dtype=np.float32)
    c8[:, :] = (0.13, 0.18, 0.28)
    panel = ((xx.astype(np.int32) % 32) == 0) | ((yy.astype(np.int32) % 32) == 0)
    hi_edge = ((xx.astype(np.int32) % 32) == 1) | ((yy.astype(np.int32) % 32) == 1)
    rivet = (((xx.astype(np.int32) % 32) == 4) | ((xx.astype(np.int32) % 32) == 28)) & ((yy.astype(np.int32) % 8) == 4)
    c8[panel] *= 0.48
    c8[hi_edge] *= 1.25
    c8[rivet] = (0.42, 0.52, 0.68)
    c8 += rng.uniform(-0.025, 0.025, (S, S, 1))
    put(TEX_STEEL, c8)

    # 9: snow (powdery moonlit snow with crisp icy sparkles)
    sp = (rng.random((S, S)) > 0.965).astype(np.float32) * 0.24
    n9 = rng.uniform(-0.045, 0.045, (S, S))
    put(TEX_SNOW, np.stack([0.84 + n9 + sp, 0.90 + n9 + sp, 0.98 + n9 + sp], axis=-1))

    # 10: bridge_truss (riveted dark iron girder with frosted snow edge)
    c10 = np.zeros((S, S, 3), dtype=np.float32)
    c10[:, :] = (0.15, 0.19, 0.26)
    riv10 = ((xx.astype(np.int32) % 16) == 8) & ((yy.astype(np.int32) % 16) == 8)
    c10[riv10] = (0.34, 0.40, 0.50)
    c10[yy < 14] = (0.74, 0.84, 0.96)
    c10 += rng.uniform(-0.03, 0.03, (S, S, 1))
    put(TEX_TRUSS, c10)

    # 11: sky_night
    t_sky = (yy / float(S))[:, :, None]
    c11 = np.array([0.02, 0.04, 0.11]) * (1.0 - t_sky) + np.array([0.07, 0.11, 0.24]) * t_sky
    stars = rng.random((S, S)) > 0.988
    c11[stars] = rng.uniform(0.75, 1.0, (int(stars.sum()), 3))
    put(TEX_SKY, c11)

    # 12: cocoa_foam (rich dark chocolate swirl + cocoa dust)
    r_c = np.sqrt(((xx - 64.0) / 60.0) ** 2 + ((yy - 64.0) / 60.0) ** 2)
    swirl = np.sin(r_c * 16.0 + np.arctan2(yy - 64.0, xx - 64.0) * 2.0) * 0.055
    c12 = np.stack([0.32 + swirl, 0.15 + swirl * 0.7, 0.08 + swirl * 0.5], axis=-1)
    put(TEX_COCOA, c12)

    # 13: cat_fur (soft finely detailed ginger tabby fur with delicate stripes!)
    fine_hair = rng.uniform(-0.04, 0.04, (S, S))
    tabby = np.clip(np.sin(yy * 0.24 + np.sin(xx * 0.08) * 1.4), 0.0, 1.0) ** 2.2
    c13 = np.stack([0.92 - tabby * 0.24 + fine_hair, 0.58 - tabby * 0.22 + fine_hair * 0.8, 0.26 - tabby * 0.12 + fine_hair * 0.5], axis=-1)
    put(TEX_CAT_FUR, c13)

    # 14: led_display
    c14 = np.zeros((S, S, 3), dtype=np.float32)
    c14[:, :] = (0.05, 0.04, 0.06)
    dots = ((xx.astype(np.int32) % 4) == 1) & ((yy.astype(np.int32) % 4) == 1)
    c14[dots] = (0.14, 0.10, 0.08)
    put(TEX_LED, c14)

    # 15: window_frost
    edge_d = np.minimum(np.minimum(xx, S - 1 - xx), np.minimum(yy, S - 1 - yy))
    fr = np.clip(1.0 - edge_d / 22.0, 0.0, 1.0)
    put(TEX_FROST, np.stack([0.74 + fr * 0.22, 0.86 + fr * 0.12, np.full_like(fr, 0.98)], axis=-1))

    # 16: tower_glass (Lotte World Tower sleek curtain-wall glass + fine glowing interior office cells!)
    c16 = np.zeros((S, S, 3), dtype=np.float32)
    c16[:, :] = (0.10, 0.16, 0.28)
    # Crisp vertical mullions & horizontal spandrel mullions
    v_mul = (xx.astype(np.int32) % 8) == 0
    h_mul = (yy.astype(np.int32) % 6) == 0
    # Individual office window cells lit randomly in warm gold or crisp ice-blue!
    cell_x = xx.astype(np.int32) // 8
    cell_y = yy.astype(np.int32) // 6
    cell_hash = ((cell_x * 73 + cell_y * 151 + cell_x * cell_y * 17) % 100)
    lit_warm = (cell_hash < 24) & (~v_mul) & (~h_mul)
    lit_cool = (cell_hash >= 24) & (cell_hash < 54) & (~v_mul) & (~h_mul)
    c16[lit_warm] = (0.98, 0.82, 0.46)
    c16[lit_cool] = (0.52, 0.80, 1.00)
    c16[v_mul] = (0.28, 0.42, 0.62)
    c16[h_mul] = (0.16, 0.24, 0.38)
    put(TEX_TOWER_GLASS, c16)

    # 17: pine (rich dark evergreen Christmas pine needles with frost tips!)
    needle = np.sin(xx * 0.8 + yy * 0.5) * 0.08 + rng.uniform(-0.06, 0.06, (S, S))
    frost_tip = (rng.random((S, S)) > 0.92).astype(np.float32) * 0.28
    put(TEX_PINE, np.stack([0.09 + needle * 0.5 + frost_tip, 0.32 + needle + frost_tip, 0.17 + needle * 0.6 + frost_tip], axis=-1))

    return atlas


# ---------------------------------------------------------------------------
# 초고속 3D 로우폴리 메쉬 빌더 (MeshBuilder)
# ---------------------------------------------------------------------------
FONT_5X7: dict[str, list[str]] = {
    "0": [" ### ", "#  ##", "# # #", "##  #", " ### "],
    "1": ["  #  ", " ##  ", "  #  ", "  #  ", " ### "],
    "2": [" ### ", "#   #", "  ## ", " #   ", "#####"],
    "3": ["#### ", "    #", " ### ", "    #", "#### "],
    "4": ["#  # ", "#  # ", "#####", "   # ", "   # "],
    "5": ["#####", "#    ", "#### ", "    #", "#### "],
    "6": [" ### ", "#    ", "#### ", "#   #", " ### "],
    "7": ["#####", "   # ", "  #  ", " #   ", " #   "],
    "8": [" ### ", "#   #", " ### ", "#   #", " ### "],
    "9": [" ### ", "#   #", " ####", "    #", " ### "],
    ":": ["  ", " #", "  ", " #", "  "],
    " ": ["  ", "  ", "  ", "  ", "  "],
    "G": [" ####", "#    ", "# ###", "#   #", " ####"],
    "O": [" ### ", "#   #", "#   #", "#   #", " ### "],
    "D": ["#### ", "#   #", "#   #", "#   #", "#### "],
    "B": ["#### ", "#   #", "#### ", "#   #", "#### "],
    "Y": ["#   #", " # # ", "  #  ", "  #  ", "  #  "],
    "E": ["#####", "#    ", "#### ", "#    ", "#####"],
}


class MeshBuilder:
    """각 정점 13 float: [x,y,z, nx,ny,nz, u,v, r,g,b, tex_id, emissive]."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self.tri_count = 0

    def pack(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros((0, 13), dtype=np.float32)
        return np.concatenate(self._chunks, axis=0).astype(np.float32, copy=False)

    def quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        col: tuple[float, float, float] = (1.0, 1.0, 1.0),
        tex: int = TEX_PLAIN,
        uv: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        emissive: float = 0.0,
    ) -> None:
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        c = np.array(p2, dtype=np.float32)
        d = np.array(p3, dtype=np.float32)
        n = np.cross(b - a, c - a)
        nl = float(np.linalg.norm(n))
        n = (n / nl) if nl > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if uv is None:
            uv = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        pts = (a, b, c, a, c, d)
        uvs = (uv[0], uv[1], uv[2], uv[0], uv[2], uv[3])
        out = np.empty((6, 13), dtype=np.float32)
        for i in range(6):
            out[i, 0:3] = pts[i]
            out[i, 3:6] = n
            out[i, 6:8] = uvs[i]
            out[i, 8:11] = col
            out[i, 11] = float(tex)
            out[i, 12] = float(emissive)
        self._chunks.append(out)
        self.tri_count += 2

    def box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        col: tuple[float, float, float] = (1.0, 1.0, 1.0),
        tex: int = TEX_PLAIN,
        uv_tile: float = 1.0,
        emissive: float = 0.0,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        skip: tuple[str, ...] = (),
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        R = rot_matrix(*rot) if (rot[0] != 0.0 or rot[1] != 0.0 or rot[2] != 0.0) else None
        c = np.array(center, dtype=np.float32)
        faces = [
            ("pz", [(hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (-hx, -hy, hz)], (0, 0, 1), (size[0], size[1])),
            ("nz", [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)], (0, 0, -1), (size[0], size[1])),
            ("px", [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)], (1, 0, 0), (size[2], size[1])),
            ("nx", [(-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz)], (-1, 0, 0), (size[2], size[1])),
            ("py", [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (0, 1, 0), (size[0], size[2])),
            ("ny", [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0, -1, 0), (size[0], size[2])),
        ]
        rows_list: list[np.ndarray] = []
        for name, corners, norm, (us, vs) in faces:
            if name in skip:
                continue
            p = np.array(corners, dtype=np.float32)
            n = np.array(norm, dtype=np.float32)
            if R is not None:
                p = p @ R.T
                n = n @ R.T
            p = p + c[None, :]
            u1, v1 = us * uv_tile, vs * uv_tile
            uv_c = ((0.0, 0.0), (0.0, v1), (u1, v1), (u1, 0.0))
            out = np.empty((6, 13), dtype=np.float32)
            for k, idx in enumerate((0, 1, 2, 0, 2, 3)):
                out[k, 0:3] = p[idx]
                out[k, 3:6] = n
                out[k, 6:8] = uv_c[idx]
                out[k, 8:11] = col
                out[k, 11] = float(tex)
                out[k, 12] = float(emissive)
            rows_list.append(out)
        if rows_list:
            arr = np.concatenate(rows_list, axis=0)
            self._chunks.append(arr)
            self.tri_count += arr.shape[0] // 3

    def cylinder(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float | None = None,
        sides: int = 12,
        col: tuple[float, float, float] = (1.0, 1.0, 1.0),
        tex: int = TEX_PLAIN,
        emissive: float = 0.0,
        caps: bool = True,
        uv_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        if r1 is None:
            r1 = r0
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        axis = b - a
        length = float(np.linalg.norm(axis))
        if length < 1e-6:
            return
        w = axis / length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(w[1])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_ax = np.cross(w, ref)
        u_ax /= np.linalg.norm(u_ax) + 1e-8
        v_ax = np.cross(w, u_ax)

        ang = np.linspace(0.0, TAU, sides + 1, dtype=np.float32)
        ca, sa = np.cos(ang), np.sin(ang)
        dirs = ca[:, None] * u_ax[None, :] + sa[:, None] * v_ax[None, :]
        ring0 = a[None, :] + dirs * r0
        ring1 = b[None, :] + dirs * r1

        tris: list[np.ndarray] = []
        us, vs = uv_scale
        for i in range(sides):
            q = np.empty((6, 13), dtype=np.float32)
            p_list = (ring0[i], ring0[i + 1], ring1[i + 1], ring0[i], ring1[i + 1], ring1[i])
            n_list = (dirs[i], dirs[i + 1], dirs[i + 1], dirs[i], dirs[i + 1], dirs[i])
            u0_t, u1_t = (i / float(sides)) * us, ((i + 1) / float(sides)) * us
            uv_l = ((u0_t, 0.0), (u1_t, 0.0), (u1_t, vs), (u0_t, 0.0), (u1_t, vs), (u0_t, vs))
            for k in range(6):
                q[k, 0:3] = p_list[k]
                q[k, 3:6] = n_list[k]
                q[k, 6:8] = uv_l[k]
                q[k, 8:11] = col
                q[k, 11] = float(tex)
                q[k, 12] = float(emissive)
            tris.append(q)
            if caps:
                if r0 > 1e-4:
                    c0 = np.empty((3, 13), dtype=np.float32)
                    for k, pt in enumerate((a, ring0[i + 1], ring0[i])):
                        c0[k, 0:3] = pt
                        c0[k, 3:6] = -w
                        c0[k, 6:8] = (0.5, 0.5)
                        c0[k, 8:11] = col
                        c0[k, 11] = float(tex)
                        c0[k, 12] = float(emissive)
                    tris.append(c0)
                if r1 > 1e-4:
                    c1 = np.empty((3, 13), dtype=np.float32)
                    for k, pt in enumerate((b, ring1[i], ring1[i + 1])):
                        c1[k, 0:3] = pt
                        c1[k, 3:6] = w
                        c1[k, 6:8] = (0.5, 0.5)
                        c1[k, 8:11] = col
                        c1[k, 11] = float(tex)
                        c1[k, 12] = float(emissive)
                    tris.append(c1)
        arr = np.concatenate(tris, axis=0)
        self._chunks.append(arr)
        self.tri_count += arr.shape[0] // 3

    def sphere(
        self,
        center: tuple[float, float, float],
        radius: float,
        stacks: int = 8,
        slices: int = 12,
        col: tuple[float, float, float] = (1.0, 1.0, 1.0),
        tex: int = TEX_PLAIN,
        emissive: float = 0.0,
        scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        c = np.array(center, dtype=np.float32)
        sc = np.array(scale_xyz, dtype=np.float32) * radius
        tris: list[np.ndarray] = []
        for i in range(stacks):
            p0 = -math.pi * 0.5 + math.pi * (i / float(stacks))
            p1 = -math.pi * 0.5 + math.pi * ((i + 1) / float(stacks))
            cp0, sp0 = math.cos(p0), math.sin(p0)
            cp1, sp1 = math.cos(p1), math.sin(p1)
            for j in range(slices):
                t0 = TAU * (j / float(slices))
                t1 = TAU * ((j + 1) / float(slices))
                n00 = np.array([cp0 * math.cos(t0), sp0, cp0 * math.sin(t0)], dtype=np.float32)
                n10 = np.array([cp0 * math.cos(t1), sp0, cp0 * math.sin(t1)], dtype=np.float32)
                n11 = np.array([cp1 * math.cos(t1), sp1, cp1 * math.sin(t1)], dtype=np.float32)
                n01 = np.array([cp1 * math.cos(t0), sp1, cp1 * math.sin(t0)], dtype=np.float32)
                q = np.empty((6, 13), dtype=np.float32)
                for k, nn in enumerate((n00, n10, n11, n00, n11, n01)):
                    q[k, 0:3] = c + nn * sc
                    q[k, 3:6] = nn
                    q[k, 6:8] = (j / float(slices), i / float(stacks))
                    q[k, 8:11] = col
                    q[k, 11] = float(tex)
                    q[k, 12] = float(emissive)
                tris.append(q)
        arr = np.concatenate(tris, axis=0)
        self._chunks.append(arr)
        self.tri_count += arr.shape[0] // 3

    def voxel_text_3d(
        self,
        text: str,
        center: tuple[float, float, float],
        voxel: float,
        depth: float,
        col: tuple[float, float, float],
        emissive: float = 1.6,
        rot_y: float = 0.0,
        scatter: float = 0.0,
        scale_in: float = 1.0,
    ) -> None:
        if scale_in <= 0.02 or scatter >= 0.99:
            return
        glyphs = [FONT_5X7.get(ch, FONT_5X7[" "]) for ch in text]
        total_w = sum(len(g[0]) for g in glyphs) + max(0, len(glyphs) - 1)
        total_h = 5
        R = rot_matrix(0.0, rot_y, 0.0) if abs(rot_y) > 1e-5 else None
        cx0, cy0, cz0 = center
        x_cur = 0
        v_idx = 0
        for g in glyphs:
            gw = len(g[0])
            for ry, row in enumerate(g):
                for rx, ch in enumerate(row):
                    if ch != "#":
                        continue
                    v_idx += 1
                    lx = ((x_cur + rx) - total_w * 0.5 + 0.5) * voxel
                    ly = ((total_h - 1 - ry) - total_h * 0.5 + 0.5) * voxel
                    lz = 0.0
                    # Smooth starlight scatter dissolve when scatter > 0
                    if scatter > 0.0:
                        h1 = math.sin(v_idx * 12.9898 + 1.3)
                        h2 = math.cos(v_idx * 78.233 + 2.7)
                        h3 = math.sin(v_idx * 45.164 + 0.9)
                        s_ease = scatter * scatter
                        lx += h1 * 3.2 * s_ease
                        ly += (1.8 + abs(h2) * 3.4) * s_ease
                        lz += h3 * 2.6 * s_ease
                    off = np.array([lx, ly, lz], dtype=np.float32)
                    if R is not None:
                        off = off @ R.T
                    v_scale = scale_in * (1.0 - scatter * 0.85)
                    v_emis = emissive * (1.0 - scatter * 0.88)
                    self.box(
                        (cx0 + float(off[0]), cy0 + float(off[1]), cz0 + float(off[2])),
                        (voxel * 0.92 * v_scale, voxel * 0.92 * v_scale, depth * v_scale),
                        col=col,
                        tex=TEX_PLAIN,
                        emissive=v_emis,
                        rot=(0.0, rot_y, 0.0),
                    )
            x_cur += gw + 1


# ---------------------------------------------------------------------------
# 6컷 고밀도 3D 씬 빌더 (살바퀴 증기기관차 · 크리스마스 객실 · 디테일 고양이 · 롯데타워)
# ---------------------------------------------------------------------------
def _spoked_wheel(M: MeshBuilder, sx: float, wy: float, wz: float, r: float, ang: float) -> None:
    """High-detail spoked locomotive wheel with iron tire, crimson hub & 8 rotating spokes."""
    # Outer metallic tire rim + crimson inner ring + brass axle hub
    M.cylinder((sx - 0.055, wy, wz), (sx + 0.055, wy, wz), r, r, 14, (0.72, 0.78, 0.88), TEX_STEEL)
    M.cylinder((sx - 0.062, wy, wz), (sx + 0.062, wy, wz), r * 0.86, r * 0.86, 14, (0.64, 0.14, 0.16), TEX_PLAIN)
    M.cylinder((sx - 0.072, wy, wz), (sx + 0.072, wy, wz), r * 0.74, r * 0.74, 12, (0.12, 0.14, 0.20), TEX_PLAIN)
    M.cylinder((sx - 0.082, wy, wz), (sx + 0.082, wy, wz), r * 0.26, r * 0.26, 10, (1.0, 0.86, 0.48), TEX_BRASS)
    # 8 rotating metallic spokes!
    out_x = sx + (-0.075 if sx < 0 else 0.075)
    for k in range(4):
        a = ang + k * (math.pi * 0.25)
        dy, dz = math.sin(a) * r * 0.80, math.cos(a) * r * 0.80
        M.cylinder((out_x, wy - dy, wz - dz), (out_x, wy + dy, wz + dz), 0.022, 0.022, 4, (0.86, 0.24, 0.22), TEX_PLAIN)


def build_locomotive(M: MeshBuilder, t: float, z_off: float = 0.0) -> None:
    """Shot 1, 5, 6: High-detail midnight-blue & brass steam locomotive with spoked wheels & festive wreaths."""
    bob = math.sin(t * 9.5) * 0.020
    y0 = 0.54 + bob
    # Heavy chassis, crimson front buffer beam, brass buffers & detailed slatted cowcatcher
    M.box((0.0, y0 + 0.16, z_off - 0.55), (1.76, 0.30, 6.25), (0.82, 0.88, 0.98), TEX_STEEL, 0.8)
    M.box((0.0, y0 + 0.14, z_off - 3.74), (1.98, 0.34, 0.22), (0.76, 0.14, 0.16), TEX_PLAIN)
    for bx in (-0.64, 0.64):
        M.cylinder((bx, y0 + 0.14, z_off - 3.85), (bx, y0 + 0.14, z_off - 4.08), 0.07, 0.13, 8, (0.94, 0.82, 0.48), TEX_BRASS)
        # Dual warm brass front marker lanterns!
        M.cylinder((bx * 1.15, y0 + 0.32, z_off - 3.74), (bx * 1.15, y0 + 0.52, z_off - 3.74), 0.075, 0.075, 6, (1.0, 0.88, 0.52), TEX_BRASS)
        M.sphere((bx * 1.15, y0 + 0.42, z_off - 3.80), 0.06, 4, 6, (1.0, 0.84, 0.38), TEX_PLAIN, emissive=2.0)
    # Slatted iron cowcatcher bars
    for k in range(-4, 5):
        kx = k * 0.18
        M.cylinder((kx, y0 - 0.06, z_off - 3.72), (kx * 0.16, y0 - 0.34, z_off - 4.46), 0.032, 0.025, 4, (0.64, 0.70, 0.80), TEX_STEEL)
    M.box((0.0, y0 - 0.32, z_off - 4.08), (1.62, 0.06, 0.10), (0.70, 0.76, 0.86), TEX_STEEL)
    # Running boards + gleaming side brass boiler handrails
    for sx in (-1.02, 1.02):
        M.box((sx, y0 + 0.62, z_off - 0.8), (0.24, 0.07, 5.6), (0.70, 0.76, 0.86), TEX_STEEL, 1.0)
        M.box((sx, y0 + 0.67, z_off - 0.8), (0.20, 0.04, 5.5), (0.64, 0.74, 0.90), TEX_SNOW, 1.0)
        M.cylinder((sx * 0.88, y0 + 1.38, z_off - 3.45), (sx * 0.88, y0 + 1.38, z_off + 0.60), 0.026, 0.026, 6, (1.0, 0.88, 0.52), TEX_BRASS)
    # Cylindrical riveted boiler + raised dark smokebox + 5 brass boiler bands + front smokebox door!
    M.cylinder((0.0, y0 + 1.08, z_off - 2.35), (0.0, y0 + 1.08, z_off + 0.68), 0.74, 0.74, 18, (0.86, 0.94, 1.08), TEX_STEEL, uv_scale=(2.0, 2.0))
    M.cylinder((0.0, y0 + 1.08, z_off - 3.62), (0.0, y0 + 1.08, z_off - 2.35), 0.76, 0.76, 18, (0.58, 0.64, 0.76), TEX_STEEL, uv_scale=(2.0, 1.0))
    M.cylinder((0.0, y0 + 1.08, z_off - 3.70), (0.0, y0 + 1.08, z_off - 3.62), 0.56, 0.68, 14, (0.48, 0.54, 0.64), TEX_STEEL)
    # Festive Christmas pine wreath & red bow right on the front smokebox door!
    for wi in range(12):
        wa = wi * (TAU / 12.0)
        M.sphere((math.cos(wa) * 0.34, y0 + 1.08 + math.sin(wa) * 0.34, z_off - 3.74), 0.09, 4, 6, (0.14, 0.44, 0.22), TEX_PINE)
    M.box((0.0, y0 + 0.74, z_off - 3.78), (0.22, 0.14, 0.06), (0.94, 0.16, 0.18), TEX_PLAIN, emissive=0.25)
    for bz in (-2.35, -1.65, -0.85, -0.05, 0.58):
        M.cylinder((0.0, y0 + 1.08, z_off + bz - 0.045), (0.0, y0 + 1.08, z_off + bz + 0.045), 0.78, 0.78, 18, (1.0, 0.88, 0.54), TEX_BRASS)
    # Flared vintage smokestack, brass bell yoke, sand dome & steam whistle
    M.cylinder((0.0, y0 + 1.72, z_off - 2.98), (0.0, y0 + 2.58, z_off - 2.98), 0.20, 0.32, 12, (0.54, 0.60, 0.72), TEX_STEEL)
    M.cylinder((0.0, y0 + 2.52, z_off - 2.98), (0.0, y0 + 2.66, z_off - 2.98), 0.34, 0.36, 12, (1.0, 0.88, 0.54), TEX_BRASS)
    M.cylinder((0.0, y0 + 1.78, z_off - 2.02), (0.0, y0 + 2.10, z_off - 2.02), 0.14, 0.06, 10, (1.0, 0.88, 0.48), TEX_BRASS)
    M.sphere((0.0, y0 + 1.82, z_off - 1.15), 0.34, 8, 12, (1.0, 0.88, 0.56), TEX_BRASS)
    M.cylinder((0.18, y0 + 1.82, z_off - 0.35), (0.18, y0 + 2.18, z_off - 0.35), 0.045, 0.045, 6, (1.0, 0.90, 0.52), TEX_BRASS)
    # Giant vintage brass headlamp + glowing frosted lens!
    M.box((0.0, y0 + 1.66, z_off - 3.55), (0.44, 0.44, 0.44), (0.94, 0.80, 0.46), TEX_BRASS)
    M.sphere((0.0, y0 + 1.66, z_off - 3.79), 0.20, 6, 10, (1.0, 0.94, 0.72), TEX_PLAIN, emissive=2.4)
    # Detailed engineer cab with recessed mullions, brass handrails & snow-draped overhanging roof
    M.box((0.0, y0 + 1.48, z_off + 1.58), (1.92, 2.08, 2.02), (0.80, 0.88, 1.02), TEX_STEEL, 0.9)
    M.box((0.0, y0 + 2.58, z_off + 1.58), (2.14, 0.14, 2.34), (0.72, 0.16, 0.18), TEX_PLAIN)
    M.box((0.0, y0 + 2.68, z_off + 1.58), (2.12, 0.12, 2.30), (0.64, 0.74, 0.90), TEX_SNOW, 0.8)
    for sx in (-0.98, 0.98):
        M.box((sx, y0 + 1.72, z_off + 1.58), (0.05, 0.82, 1.12), (0.98, 0.76, 0.34), TEX_PLAIN, emissive=1.45)
        # Crisp dark window cross-mullions so windows look architectural, NOT flat yellow squares!
        M.box((sx + (-0.025 if sx < 0 else 0.025), y0 + 1.72, z_off + 1.58), (0.03, 0.84, 0.06), (0.28, 0.20, 0.14), TEX_WOOD_DARK)
        M.box((sx + (-0.025 if sx < 0 else 0.025), y0 + 1.72, z_off + 1.58), (0.03, 0.06, 1.14), (0.28, 0.20, 0.14), TEX_WOOD_DARK)
    # Steam piston cylinders + 5 pairs of detailed rotating spoked wheels + reciprocating connecting rods!
    w_ang = t * 5.2
    for sx in (-1.02, 1.02):
        M.cylinder((sx, y0 + 0.12, z_off - 3.30), (sx, y0 + 0.12, z_off - 2.30), 0.26, 0.26, 10, (0.68, 0.74, 0.86), TEX_STEEL)
    for wz, wr in ((-2.85, 0.34), (-1.65, 0.56), (-0.40, 0.56), (0.85, 0.56), (2.05, 0.40)):
        for sx in (-0.90, 0.90):
            _spoked_wheel(M, sx, wr + 0.03, z_off + wz, wr, w_ang)
    rod_y = 0.59 + math.sin(w_ang) * 0.17
    rod_z = math.cos(w_ang) * 0.17
    for sx in (-1.00, 1.00):
        M.box((sx, rod_y, z_off - 0.40 + rod_z), (0.055, 0.085, 2.95), (1.0, 0.88, 0.54), TEX_BRASS)
        M.cylinder((sx, y0 + 0.12, z_off - 2.35), (sx, rod_y, z_off - 1.65 + rod_z), 0.04, 0.04, 6, (0.86, 0.90, 0.96), TEX_STEEL)
    # Coal tender piled with sculpted coal chunks + 2 festive illuminated Victorian passenger carriages!
    for ci, cz in enumerate((5.5, 12.4, 19.5)):
        clen = 3.8 if ci == 0 else 6.1
        cheight = 1.55 if ci == 0 else 2.32
        body_col = (0.76, 0.84, 0.96) if ci == 0 else (0.72, 0.16, 0.18)
        body_tex = TEX_STEEL if ci == 0 else TEX_WOOD_DARK
        M.box((0.0, y0 + cheight * 0.5 + 0.15, z_off + cz), (1.94, cheight, clen), body_col, body_tex, 0.8)
        if ci == 0:
            # Sculpted dark coal heap on tender
            for ck in range(7):
                M.sphere(((ck % 3 - 1) * 0.42, y0 + 1.72 + (ck % 2) * 0.14, z_off + cz - 1.1 + ck * 0.36), 0.36, 4, 6, (0.14, 0.14, 0.18), TEX_PLAIN)
        else:
            # Arched clerestory snow-dusted carriage roof + brass trim + mullioned glowing windows + icicles!
            M.box((0.0, y0 + cheight + 0.22, z_off + cz), (2.12, 0.16, clen + 0.25), (0.64, 0.74, 0.90), TEX_SNOW, 0.8)
            M.box((0.0, y0 + cheight + 0.36, z_off + cz), (1.16, 0.18, clen - 0.6), (0.60, 0.70, 0.86), TEX_SNOW, 0.8)
            for sx in (-0.99, 0.99):
                M.box((sx, y0 + 0.92, z_off + cz), (0.045, 0.08, clen), (1.0, 0.86, 0.48), TEX_BRASS)
                M.box((sx, y0 + 2.24, z_off + cz), (0.045, 0.07, clen), (1.0, 0.86, 0.48), TEX_BRASS)
                for wz in (-2.05, -0.68, 0.68, 2.05):
                    M.box((sx, y0 + 1.60, z_off + cz + wz), (0.05, 0.84, 0.94), (1.0, 0.76, 0.36), TEX_PLAIN, emissive=1.45)
                    M.box((sx + (-0.025 if sx < 0 else 0.025), y0 + 1.60, z_off + cz + wz), (0.03, 0.86, 0.05), (0.34, 0.22, 0.14), TEX_WOOD_DARK)
                    M.box((sx + (-0.025 if sx < 0 else 0.025), y0 + 1.68, z_off + cz + wz), (0.03, 0.05, 0.96), (0.34, 0.22, 0.14), TEX_WOOD_DARK)
        for wz in (-clen * 0.34, clen * 0.34):
            for sx in (-0.88, 0.88):
                _spoked_wheel(M, sx, 0.40, z_off + cz + wz, 0.38, w_ang)
    # Soft moonlit steam wisps billowing from the smokestack
    for k in range(14):
        age = (t * 1.55 + k / 14.0) % 1.0
        sy = y0 + 2.74 + age * 1.75 + math.sin(age * 7.0 + k) * 0.12
        sz = z_off - 2.98 + age * 7.2
        sx = math.sin(age * 5.0 + k * 1.7) * (0.10 + age * 0.32)
        sr = 0.14 + age * 0.34
        fade = 1.0 - age * 0.72
        M.sphere((sx, sy, sz), sr, 5, 8, (0.48 * fade, 0.56 * fade, 0.74 * fade), TEX_SNOW, emissive=0.07 * fade)


def _christmas_wreath(M: MeshBuilder, cx: float, cy: float, cz: float, radius: float, normal_axis: str = "z") -> None:
    """Detailed evergreen Christmas wreath with berries & crimson ribbon bow."""
    n_seg = 12
    for i in range(n_seg):
        a = i * (TAU / n_seg)
        if normal_axis == "z":
            p = (cx + math.cos(a) * radius, cy + math.sin(a) * radius, cz)
        else:
            p = (cx, cy + math.sin(a) * radius, cz + math.cos(a) * radius)
        M.sphere(p, radius * 0.32, 4, 6, (0.14, 0.46, 0.22), TEX_PINE)
        if i % 3 == 0:
            M.sphere(p, radius * 0.14, 3, 5, (0.98, 0.18, 0.20), TEX_PLAIN, emissive=0.6)
    # Red bow at bottom of wreath
    if normal_axis == "z":
        M.box((cx, cy - radius, cz + 0.03), (radius * 0.7, radius * 0.34, 0.05), (0.94, 0.14, 0.18), TEX_PLAIN, emissive=0.22)
    else:
        M.box((cx, cy - radius, cz), (0.05, radius * 0.34, radius * 0.7), (0.94, 0.14, 0.18), TEX_PLAIN, emissive=0.22)


def build_cabin_interior(M: MeshBuilder, t: float) -> None:
    """Shot 2 & 3: Festive Christmas vintage cabin — pine garlands, fairy lights, cabin tree, wreaths & stockings!"""
    L = 14.0
    zc = -2.0
    # Warm oak floorboards + ornate burgundy/gold/green Christmas aisle carpet runner
    M.box((0.0, -0.05, zc), (3.70, 0.10, L), (0.86, 0.80, 0.74), TEX_WOOD_FLOOR, 0.65)
    M.box((0.0, 0.015, zc), (1.14, 0.03, L - 0.4), (0.92, 0.86, 0.82), TEX_CARPET, 0.55)
    # Arched timber ceiling + dark walnut ribs
    M.box((0.0, 3.05, zc), (3.75, 0.14, L), (0.72, 0.64, 0.58), TEX_WOOD_DARK, 0.6)
    for rz in np.linspace(-8.2, 4.2, 8):
        M.box((0.0, 2.94, float(rz)), (3.65, 0.14, 0.16), (0.58, 0.46, 0.38), TEX_WOOD_DARK, 0.8)

    # Festive twinkling bulb palette (warm gold, ruby red, emerald green, ice cyan)
    bulb_cols = ((1.0, 0.82, 0.32), (1.0, 0.24, 0.28), (0.28, 0.96, 0.56), (0.42, 0.88, 1.0))

    # Side walls, windows, tartan curtains, garlands & twinkling fairy lights!
    for sx in (-1.85, 1.85):
        inward = -1.0 if sx > 0 else 1.0
        M.box((sx, 0.48, zc), (0.14, 0.96, L), (0.80, 0.72, 0.66), TEX_WOOD_DARK, 0.7)
        M.box((sx, 2.66, zc), (0.14, 0.68, L), (0.86, 0.80, 0.72), TEX_WALLPAPER, 0.7)
        M.box((sx + inward * 0.10, 0.96, zc), (0.24, 0.07, L), (0.82, 0.72, 0.60), TEX_WOOD_DARK, 0.9)
        M.cylinder((sx + inward * 0.34, 2.38, -8.6), (sx + inward * 0.34, 2.38, 4.4), 0.025, 0.025, 6, (0.92, 0.80, 0.52), TEX_BRASS)
        for p_idx, pz in enumerate((-8.6, -5.6, -2.6, 0.4, 3.4)):
            M.box((sx, 1.68, pz), (0.18, 1.48, 0.46), (0.78, 0.68, 0.60), TEX_WOOD_DARK, 0.8)
            # Christmas pine wreath with red bow on cabin wall pillars!
            if pz in (-5.6, -2.6, 0.4):
                _christmas_wreath(M, sx + inward * 0.12, 1.84, pz, 0.17, normal_axis="x")
                # Red knitted Christmas stocking hanging below the pillar wreath!
                M.box((sx + inward * 0.12, 1.38, pz), (0.04, 0.24, 0.11), (0.88, 0.14, 0.18), TEX_VELVET_RED)
                M.box((sx + inward * 0.12, 1.50, pz), (0.05, 0.06, 0.13), (0.96, 0.94, 0.90), TEX_PLAIN)
                M.box((sx + inward * 0.12, 1.26, pz + 0.05), (0.04, 0.09, 0.17), (0.88, 0.14, 0.18), TEX_VELVET_RED)
            # Festive red/green/gold tartan plaid curtains flanking each window
            for c_off in (-0.34, 0.34):
                if -8.5 < pz + c_off < 4.2:
                    M.box((sx + inward * 0.12, 1.68, pz + c_off), (0.08, 1.38, 0.28), (0.92, 0.86, 0.82), TEX_CURTAIN, 1.0)
            # Draped evergreen pine garland swags + twinkling multicolored Christmas fairy lights above every window bay!
            if p_idx < 4:
                z_a, z_b = pz, pz + 3.0
                for g_i in range(9):
                    gu = g_i / 8.0
                    gz = z_a + (z_b - z_a) * gu
                    gy = 2.46 - math.sin(gu * math.pi) * 0.16
                    gx = sx + inward * 0.14
                    M.sphere((gx, gy, gz), 0.10, 4, 6, (0.14, 0.44, 0.22), TEX_PINE)
                    if g_i % 2 == 1:
                        bc = bulb_cols[(p_idx * 5 + g_i) % len(bulb_cols)]
                        tw = 0.65 + 0.35 * math.sin(t * 4.2 + p_idx * 1.7 + g_i * 1.1)
                        M.sphere((gx + inward * 0.06, gy - 0.06, gz), 0.036, 4, 6, bc, TEX_PLAIN, emissive=2.1 * tw)
            # Brass luggage rack brackets & vintage suitcases
            M.box((sx + inward * 0.20, 2.34, pz), (0.34, 0.04, 0.06), (0.92, 0.80, 0.52), TEX_BRASS)
            if pz in (-5.6, -2.6, 0.4):
                M.box((sx + inward * 0.26, 2.52, pz + 0.95), (0.36, 0.28, 0.62), (0.50, 0.30, 0.18), TEX_WOOD_DARK, 1.2)
                M.box((sx + inward * 0.26, 2.52, pz + 0.95), (0.38, 0.05, 0.64), (0.92, 0.80, 0.48), TEX_BRASS)

    # Overhead ceiling criss-cross fairy light garlands stretching across the aisle!
    for idx_s, sz in enumerate((-7.4, -4.6, -1.8, 1.0)):
        for k in range(11):
            gu = k / 10.0
            gx = -1.72 + gu * 3.44
            gy = 2.84 - math.sin(gu * math.pi) * 0.22
            if k % 2 == 0:
                M.sphere((gx, gy, sz), 0.07, 4, 6, (0.14, 0.42, 0.22), TEX_PINE)
            else:
                bc = bulb_cols[(idx_s * 3 + k) % len(bulb_cols)]
                tw = 0.68 + 0.32 * math.sin(t * 4.5 + k * 0.9 + idx_s)
                M.sphere((gx, gy - 0.05, sz), 0.034, 4, 6, bc, TEX_PLAIN, emissive=2.1 * tw)

    # Facing plush crimson velvet booths + wooden window tables + warm lamps & mini candles
    for bz in (-7.1, -4.1, -1.1, 1.9):
        for sx in (-1.22, 1.22):
            if bz == -7.1 and sx < 0:
                continue  # Reserve front-left corner for the glowing Cabin Christmas Tree & gifts!
            M.box((sx, 0.82, bz), (0.82, 0.06, 0.72), (0.80, 0.68, 0.56), TEX_WOOD_FLOOR, 1.0)
            M.cylinder((sx, 0.0, bz), (sx, 0.80, bz), 0.05, 0.05, 6, (0.86, 0.72, 0.44), TEX_BRASS)
            lx = sx + (-0.28 if sx < 0 else 0.28)
            M.cylinder((lx, 0.85, bz - 0.16), (lx, 1.10, bz - 0.16), 0.05, 0.025, 8, (0.90, 0.78, 0.46), TEX_BRASS)
            M.cylinder((lx, 1.08, bz - 0.16), (lx, 1.26, bz - 0.16), 0.13, 0.08, 8, (1.0, 0.80, 0.42), TEX_PLAIN, emissive=1.15)
            # Tiny festive red Christmas candle on each booth table
            if not (bz == -1.1 and sx > 0):
                M.cylinder((sx + 0.08, 0.85, bz + 0.12), (sx + 0.08, 0.96, bz + 0.12), 0.03, 0.03, 6, (0.88, 0.14, 0.16), TEX_PLAIN)
                M.sphere((sx + 0.08, 0.99, bz + 0.12), 0.022, 4, 6, (1.0, 0.88, 0.38), TEX_PLAIN, emissive=2.2)
            for sdir in (-1.0, 1.0):
                sz = bz + sdir * 0.78
                M.box((sx, 0.42, sz), (1.08, 0.22, 0.58), (0.76, 0.68, 0.68), TEX_VELVET_RED, 1.2)
                M.box((sx, 0.94, sz + sdir * 0.24), (1.08, 0.96, 0.18), (0.72, 0.64, 0.64), TEX_VELVET_RED, 1.1)
                M.box((sx, 1.22, sz + sdir * 0.13), (0.76, 0.24, 0.04), (0.76, 0.72, 0.64), TEX_PLAIN)

    # Decorated 3D Cabin Christmas Tree & ribbon-wrapped gift boxes in the front-left corner!
    tx, tz = -1.16, -7.85
    M.cylinder((tx, 0.0, tz), (tx, 0.36, tz), 0.10, 0.08, 8, (0.38, 0.22, 0.12), TEX_WOOD_DARK)
    for ti, (ty0, r0, th) in enumerate(((0.32, 0.58, 0.68), (0.78, 0.48, 0.62), (1.20, 0.36, 0.56), (1.58, 0.24, 0.46))):
        M.cylinder((tx, ty0, tz), (tx, ty0 + th, tz), r0, 0.03, 10, (0.14, 0.46, 0.22), TEX_PINE)
        for oi in range(6):
            oa = oi * (TAU / 6.0) + ti * 0.6
            obx = tx + math.cos(oa) * (r0 * 0.82)
            obz = tz + math.sin(oa) * (r0 * 0.82)
            oc = bulb_cols[(ti * 3 + oi) % len(bulb_cols)]
            tw = 0.65 + 0.35 * math.sin(t * 5.0 + ti + oi * 1.4)
            M.sphere((obx, ty0 + 0.14, obz), 0.045, 4, 6, oc, TEX_PLAIN, emissive=1.8 * tw)
    # Glowing golden topper star on the Cabin Christmas Tree!
    M.sphere((tx, 2.12, tz), 0.095, 5, 8, (1.0, 0.88, 0.34), TEX_PLAIN, emissive=2.6)
    # Wrapped Christmas presents under the tree
    for gx, gz, gsz, gc, rc in (
        (tx + 0.36, tz + 0.32, (0.28, 0.24, 0.28), (0.88, 0.14, 0.18), (1.0, 0.86, 0.36)),
        (tx - 0.16, tz + 0.48, (0.24, 0.20, 0.24), (0.16, 0.48, 0.28), (0.96, 0.20, 0.22)),
        (tx + 0.16, tz + 0.56, (0.20, 0.16, 0.20), (0.22, 0.46, 0.84), (1.0, 0.90, 0.44)),
    ):
        M.box((gx, gsz[1] * 0.5, gz), gsz, gc, TEX_PLAIN)
        M.box((gx, gsz[1] * 0.5, gz), (gsz[0] + 0.015, gsz[1] + 0.015, 0.04), rc, TEX_PLAIN)
        M.box((gx, gsz[1] * 0.5, gz), (0.04, gsz[1] + 0.015, gsz[2] + 0.015), rc, TEX_PLAIN)

    # Far cabin end-wall (Z = -9.0) with festive wreath on door & glowing amber "23:59" LED clock!
    M.box((0.0, 1.50, -9.0), (3.70, 3.05, 0.16), (0.76, 0.66, 0.58), TEX_WOOD_DARK, 0.7)
    M.box((0.0, 1.18, -8.90), (1.14, 2.30, 0.10), (0.58, 0.44, 0.34), TEX_WOOD_DARK, 0.8)
    M.box((0.0, 1.56, -8.84), (0.68, 0.86, 0.04), (0.14, 0.24, 0.42), TEX_FROST, emissive=0.35)
    _christmas_wreath(M, 0.0, 1.62, -8.79, 0.22, normal_axis="z")
    M.box((0.0, 2.58, -8.88), (1.58, 0.40, 0.08), (1.0, 1.0, 1.0), TEX_LED)
    clock_str = "00:00" if t >= 14.4 else "23:59"
    M.voxel_text_3d(clock_str, (0.0, 2.58, -8.82), voxel=0.052, depth=0.03, col=(1.0, 0.74, 0.24), emissive=1.75)

    # 3 Swinging antique brass chandeliers with pine accent rings
    sway = math.sin(t * 2.35) * 0.10
    for lz in (-6.6, -3.4, -0.2):
        px = math.sin(sway) * 0.56
        py = 3.00 - math.cos(sway) * 0.56
        M.cylinder((0.0, 3.00, lz), (px, py, lz), 0.025, 0.025, 6, (0.90, 0.78, 0.46), TEX_BRASS)
        M.cylinder((px, py + 0.08, lz), (px, py - 0.02, lz), 0.16, 0.24, 10, (0.90, 0.76, 0.44), TEX_BRASS)
        M.sphere((px, py - 0.12, lz), 0.14, 6, 10, (1.0, 0.84, 0.48), TEX_PLAIN, emissive=1.80)


def build_cat_and_cocoa(M: MeshBuilder, t: float) -> None:
    """Shot 3: Cozy ginger cat holding & sipping steaming hot cocoa with marshmallows and candy cane!"""
    tx, ty, tz = 1.22, 0.85, -1.10
    # Smooth cozy sipping cycle: 0.0 = holding mug warmly on table & gazing, 1.0 = lifting mug & happy sip!
    sip_wave = 0.5 - 0.5 * math.cos((t - 7.3) * 1.95)
    sip = smoothstep(0.18, 0.86, sip_wave)

    # 1) Open vintage travel journal + brass pocket watch on table foreground
    M.box((tx + 0.18, ty + 0.016, tz + 0.18), (0.26, 0.022, 0.20), (0.86, 0.80, 0.68), TEX_PLAIN, rot=(0.0, -0.25, 0.0))
    M.cylinder((tx - 0.20, ty + 0.012, tz + 0.14), (tx - 0.20, ty + 0.030, tz + 0.14), 0.058, 0.058, 12, (0.94, 0.78, 0.36), TEX_BRASS)
    M.cylinder((tx - 0.20, ty + 0.030, tz + 0.14), (tx - 0.20, ty + 0.034, tz + 0.14), 0.048, 0.048, 12, (0.96, 0.94, 0.88), TEX_PLAIN)
    M.box((tx - 0.20, ty + 0.036, tz + 0.13), (0.006, 0.004, 0.034), (0.12, 0.10, 0.14), TEX_PLAIN)
    M.box((tx - 0.19, ty + 0.036, tz + 0.14), (0.024, 0.004, 0.006), (0.12, 0.10, 0.14), TEX_PLAIN)

    # 2) Cozy ginger tabby cat seated close to table edge, hugging the cocoa mug & sipping through a striped bendy straw!
    cx, cy, cz = 1.30, 0.55, -1.66
    breath = math.sin(t * 2.6) * 0.010
    # Mug stays warmly hugged on table (tiny cozy squeeze lift when sipping)
    mx = cx - 0.01
    my = ty + sip * 0.010
    mz = cz + 0.345

    # Holiday ceramic mug with crimson band, rich cocoa & 5 floating marshmallows
    M.cylinder((mx, my, mz), (mx, my + 0.185, mz), 0.088, 0.098, 14, (0.86, 0.82, 0.76), TEX_PLAIN)
    M.cylinder((mx, my + 0.060, mz), (mx, my + 0.118, mz), 0.095, 0.097, 14, (0.84, 0.14, 0.16), TEX_VELVET_RED)
    M.cylinder((mx, my + 0.178, mz), (mx, my + 0.188, mz), 0.086, 0.086, 14, (0.92, 0.88, 0.84), TEX_COCOA)
    for mox, moz in ((-0.036, 0.018), (0.034, 0.014), (0.004, 0.042), (-0.024, -0.024), (0.032, -0.020)):
        M.cylinder((mx + mox, my + 0.184, mz + moz), (mx + mox, my + 0.204, mz + moz), 0.016, 0.016, 6, (0.98, 0.94, 0.86), TEX_PLAIN, emissive=0.14)
    M.box((mx - 0.102, my + 0.092, mz), (0.052, 0.096, 0.026), (0.86, 0.82, 0.76), TEX_PLAIN)

    # Festive red-and-white striped BENDY STRAW rising from the cocoa & angling cleanly into the cat's MOUTH (below nose & cheeks!)
    straw_base = np.array([mx, my + 0.175, mz - 0.015], dtype=np.float32)
    straw_elbow = np.array([mx, my + 0.226, mz - 0.022], dtype=np.float32)
    straw_tip = np.array([mx + 0.004, my + 0.210, mz - 0.102], dtype=np.float32)
    for si in range(5):
        u0, u1 = si / 5.0, (si + 1) / 5.0
        scol = (0.96, 0.14, 0.18) if si % 2 == 0 else (0.98, 0.96, 0.92)
        pa = straw_base * (1.0 - u0) + straw_elbow * u0
        pb = straw_base * (1.0 - u1) + straw_elbow * u1
        M.cylinder(tuple(pa), tuple(pb), 0.0095, 0.0095, 6, scol, TEX_PLAIN, emissive=0.12)
    # Flexible bend joint sphere + bent upper drinking tube toward cat's mouth!
    M.sphere(tuple(straw_elbow), 0.011, 5, 6, (0.98, 0.96, 0.92), TEX_PLAIN, emissive=0.12)
    for si in range(4):
        u0, u1 = si / 4.0, (si + 1) / 4.0
        scol = (0.96, 0.14, 0.18) if si % 2 == 1 else (0.98, 0.96, 0.92)
        pa = straw_elbow * (1.0 - u0) + straw_tip * u0
        pb = straw_elbow * (1.0 - u1) + straw_tip * u1
        M.cylinder(tuple(pa), tuple(pb), 0.0095, 0.0095, 6, scol, TEX_PLAIN, emissive=0.12)

    # Delicate rising steam wisps curling gently up from the cocoa
    for k in range(5):
        age = (t * 0.68 + k / 5.0) % 1.0
        sy = my + 0.21 + age * 0.28
        sx = mx + 0.025 + math.sin(t * 2.6 + k * 1.4 + age * 4.0) * 0.028
        sz = mz + 0.02 + math.cos(t * 2.1 + k) * 0.018
        sr = 0.010 + age * 0.011
        fade = (1.0 - age) * 0.80
        M.sphere((sx, sy, sz), sr, 4, 6, (0.95, 0.95, 0.98), TEX_PLAIN, emissive=0.45 * fade)

    # Cat seated torso + cream chest bib
    M.sphere((cx, cy + 0.24 + breath, cz), 0.23, 10, 14, (0.94, 0.84, 0.72), TEX_CAT_FUR, scale_xyz=(0.96, 1.08, 1.04))
    M.sphere((cx, cy + 0.23 + breath, cz + 0.14), 0.14, 8, 10, (0.98, 0.94, 0.86), TEX_PLAIN, scale_xyz=(0.88, 1.02, 0.65))
    # BOTH arms & cute white sock paws wrapped snugly around BOTH sides of the warm cocoa mug!
    for ps in (-1.0, 1.0):
        sh_p = (cx + ps * 0.16, cy + 0.34 + breath, cz + 0.06)
        paw_p = (mx + ps * 0.100, my + 0.095, mz - 0.01)
        M.cylinder(sh_p, paw_p, 0.048, 0.042, 8, (0.92, 0.76, 0.56), TEX_CAT_FUR)
        M.sphere(paw_p, 0.048, 6, 8, (0.98, 0.95, 0.90), TEX_PLAIN, scale_xyz=(0.88, 0.96, 1.12))
    # Chunky knitted red-and-cream Christmas scarf
    M.cylinder((cx, cy + 0.37 + breath, cz + 0.05), (cx, cy + 0.46 + breath, cz + 0.05), 0.175, 0.165, 14, (0.86, 0.12, 0.15), TEX_VELVET_RED)
    M.cylinder((cx, cy + 0.405 + breath, cz + 0.05), (cx, cy + 0.425 + breath, cz + 0.05), 0.180, 0.178, 14, (0.96, 0.92, 0.82), TEX_PLAIN)
    M.box((cx - 0.13, cy + 0.28, cz + 0.17), (0.085, 0.22, 0.042), (0.88, 0.14, 0.16), TEX_VELVET_RED, rot=(0.12, -0.25, -0.22))
    # Cat head leans gently forward so its mouth meets the striped straw tip (straw_tip z = cz + 0.247)!
    hx = cx - 0.005
    hy = cy + 0.605 + breath - sip * 0.018
    hz = cz + 0.032 + sip * 0.042  # mouth at hz + 0.178 reaches cz + 0.252 -> wraps right onto straw_tip!
    M.sphere((hx, hy, hz), 0.172, 10, 16, (0.94, 0.84, 0.72), TEX_CAT_FUR, scale_xyz=(1.08, 0.95, 1.00))
    for fs in (-0.045, 0.0, 0.045):
        M.box((hx + fs, hy + 0.098, hz + 0.134), (0.016, 0.062, 0.024), (0.58, 0.28, 0.12), TEX_PLAIN, rot=(-0.35, 0.0, fs * 3.0))
    # Puffy cream muzzle cheeks + pink nose + cute whiskers
    for ms in (-1.0, 1.0):
        M.sphere((hx + ms * 0.046, hy - 0.044, hz + 0.154), 0.049, 6, 8, (0.98, 0.94, 0.86), TEX_PLAIN, scale_xyz=(1.15, 0.86, 0.80))
        for wy_off in (-0.014, 0.0, 0.014):
            M.cylinder(
                (hx + ms * 0.078, hy - 0.042 + wy_off, hz + 0.163),
                (hx + ms * 0.205, hy - 0.048 + wy_off * 1.8, hz + 0.142),
                0.004, 0.002, 4, (0.98, 0.96, 0.92), TEX_PLAIN, emissive=0.22,
            )
    M.sphere((hx, hy - 0.018, hz + 0.182), 0.018, 5, 6, (0.96, 0.50, 0.56), TEX_PLAIN, scale_xyz=(1.2, 0.82, 0.78))
    if sip > 0.40:
        # Cute little 'o' sipping mouth right beneath the muzzle puffs where the straw enters!
        M.sphere((hx, hy - 0.062, hz + 0.168), 0.016, 5, 6, (0.52, 0.20, 0.24), TEX_PLAIN, scale_xyz=(1.0, 0.9, 0.7))
    else:
        M.cylinder((hx, hy - 0.032, hz + 0.180), (hx - 0.018, hy - 0.046, hz + 0.178), 0.005, 0.004, 4, (0.42, 0.24, 0.18), TEX_PLAIN)
        M.cylinder((hx, hy - 0.032, hz + 0.180), (hx + 0.018, hy - 0.046, hz + 0.178), 0.005, 0.004, 4, (0.42, 0.24, 0.18), TEX_PLAIN)
    # Sculpted ears with gentle happy tilt when sipping
    for es in (-1.0, 1.0):
        ear_tw = math.sin(t * 4.5) * 0.025 if (es > 0 and math.sin(t * 1.1) > 0.7) else 0.0
        M.cylinder((hx + es * 0.105, hy + 0.105, hz), (hx + es * (0.142 + sip * 0.018), hy + 0.248 + ear_tw - sip * 0.018, hz - 0.01), 0.062, 0.010, 6, (0.86, 0.50, 0.22), TEX_PLAIN)
        M.cylinder((hx + es * 0.105, hy + 0.115, hz + 0.026), (hx + es * (0.135 + sip * 0.016), hy + 0.210 + ear_tw - sip * 0.016, hz + 0.012), 0.034, 0.006, 5, (0.96, 0.62, 0.64), TEX_PLAIN)
    # Expressive eyes: gazing lovingly down at cocoa when holding -> blissful happy curved "^ ^" closed eyes when sipping!
    gaze_x, gaze_y = -0.004, -0.014  # straight down into the mug held right in front of its nose!
    happy_close = smoothstep(0.45, 0.85, sip)
    for es in (-1.0, 1.0):
        ex, ey, ez = hx + es * 0.068, hy + 0.022, hz + 0.145
        if happy_close > 0.55:
            # Blissful happy "^ ^" smiling eyes while sipping warm hot cocoa!
            M.cylinder((ex - 0.026, ey - 0.004, ez + 0.016), (ex, ey + 0.014, ez + 0.022), 0.0075, 0.0075, 5, (0.24, 0.13, 0.08), TEX_PLAIN)
            M.cylinder((ex, ey + 0.014, ez + 0.022), (ex + 0.026, ey - 0.004, ez + 0.016), 0.0075, 0.0075, 5, (0.24, 0.13, 0.08), TEX_PLAIN)
        else:
            open_s = 1.0 - happy_close * 0.85
            M.sphere((ex, ey, ez - 0.004), 0.035, 6, 8, (0.30, 0.18, 0.12), TEX_PLAIN, scale_xyz=(1.04, 0.90, 0.72))
            M.sphere((ex, ey, ez + 0.002), 0.032, 6, 10, (0.94, 0.68, 0.20), TEX_PLAIN, emissive=0.22, scale_xyz=(1.02, 0.88 * open_s, 0.78))
            M.sphere((ex + gaze_x, ey + gaze_y, ez + 0.016), 0.021, 6, 8, (0.04, 0.04, 0.07), TEX_PLAIN, scale_xyz=(0.76, 0.90 * open_s, 0.72))
            M.sphere((ex + gaze_x + 0.008, ey + gaze_y + 0.010, ez + 0.030), 0.0085, 4, 5, (1.0, 0.98, 0.90), TEX_PLAIN, emissive=1.85)
            M.sphere((ex + gaze_x - 0.007, ey + gaze_y - 0.007, ez + 0.028), 0.0045, 4, 5, (1.0, 0.88, 0.68), TEX_PLAIN, emissive=1.15)
            M.sphere((ex, ey + 0.022 - happy_close * 0.014, ez + 0.002), 0.034, 6, 8, (0.92, 0.60, 0.28), TEX_CAT_FUR, scale_xyz=(1.08, 0.42, 0.76))
        # Warm rosy blush cheeks (glowing even cozier during a hot sip!)
        M.sphere((ex + es * 0.022, ey - 0.034, ez + 0.006), 0.021 + sip * 0.005, 4, 6, (0.98, 0.52, 0.50), TEX_PLAIN, emissive=0.14 * sip, scale_xyz=(1.25, 0.68, 0.48))
    # Gently swaying curled tail behind cat
    tail_sw = math.sin(t * 2.2) * 0.14
    M.cylinder((cx - 0.18, cy + 0.10, cz - 0.12), (cx - 0.34, cy + 0.14, cz + 0.06 + tail_sw), 0.048, 0.042, 8, (0.88, 0.52, 0.22), TEX_CAT_FUR)
    M.cylinder((cx - 0.34, cy + 0.14, cz + 0.06 + tail_sw), (cx - 0.26, cy + 0.24, cz + 0.22 + tail_sw * 1.3), 0.042, 0.032, 8, (0.96, 0.90, 0.80), TEX_PLAIN)


def build_seoul_skyline(M: MeshBuilder, t: float, side_x: float = 28.0, z_scroll: float = 0.0, with_truss: bool = True) -> None:
    """Shot 4, 5, 6: Iconic curved-glass Lotte World Tower with split crown, Namsan Tower & Han River bridge."""
    # 1) Glossy icy Han River water surface
    M.box((side_x * 0.45, -4.6, z_scroll), (76.0, 0.15, 118.0), (0.04, 0.08, 0.17), TEX_PLAIN)
    # 2) Snow-dusted railbed + sleepers + passing iron Han River Railway Bridge trusses
    M.box((0.0, -0.35, 0.0), (4.8, 0.55, 86.0), (0.44, 0.52, 0.70), TEX_SNOW, 0.45)
    for rx in (-0.95, 0.95):
        M.box((rx, -0.02, 0.0), (0.12, 0.12, 86.0), (0.60, 0.66, 0.78), TEX_TRUSS)
    if with_truss:
        span = 6.5
        off_z = (t * 9.5) % span
        for k in range(-6, 8):
            gz = k * span + off_z
            for sx in (-2.45, 2.45):
                M.box((sx, 1.95, gz), (0.22, 4.4, 0.22), (0.62, 0.70, 0.82), TEX_TRUSS)
                M.box((sx, 4.15, gz + span * 0.5), (0.24, 0.24, span), (0.64, 0.72, 0.84), TEX_TRUSS)
                M.cylinder((sx, 0.0, gz), (sx, 4.05, gz + span * 0.5), 0.09, 0.09, 6, (0.58, 0.66, 0.78), TEX_TRUSS)
                M.cylinder((sx, 4.05, gz + span * 0.5), (sx, 0.0, gz + span), 0.09, 0.09, 6, (0.58, 0.66, 0.78), TEX_TRUSS)
            M.box((0.0, 4.22, gz), (5.1, 0.20, 0.22), (0.64, 0.72, 0.84), TEX_TRUSS)
    else:
        for sx in (-2.35, 2.35):
            M.box((sx, 0.12, 0.0), (0.22, 0.42, 86.0), (0.48, 0.54, 0.68), TEX_TRUSS)

    # 3) Far Namsan winter ridge + iconic N Seoul Tower silhouette!
    rng = np.random.default_rng(1231)
    for i in range(7):
        mz = -36.0 + i * 12.0 + z_scroll * 0.15
        mh = 5.5 + (i % 3) * 2.4
        M.cylinder((side_x + 15.0, -4.5, mz), (side_x + 15.0, -4.5 + mh, mz), 11.5, 2.2, 7, (0.06, 0.09, 0.18), TEX_PLAIN)
    # N Seoul Tower perched on Namsan ridge on the left horizon
    nt_x, nt_z = side_x + 12.5, -22.5 + z_scroll * 0.15
    M.cylinder((nt_x, 2.8, nt_z), (nt_x, 9.5, nt_z), 0.22, 0.18, 8, (0.45, 0.56, 0.76), TEX_PLAIN, emissive=0.35)
    M.cylinder((nt_x, 8.2, nt_z), (nt_x, 9.6, nt_z), 0.92, 0.86, 10, (0.58, 0.86, 1.0), TEX_PLAIN, emissive=1.15)
    M.cylinder((nt_x, 9.6, nt_z), (nt_x, 12.8, nt_z), 0.10, 0.03, 6, (1.0, 0.36, 0.42), TEX_PLAIN, emissive=1.4)

    # 4) Ultra-detailed Architectural Lotte World Tower (8 curved-taper glass segments + split V-crown + LED media show!)
    lt_x, lt_z = side_x + 2.5, -9.0 + z_scroll * 0.22
    n_seg = 10
    y_bot, y_top = -4.5, 19.2
    for s in range(n_seg):
        u0, u1 = s / float(n_seg), (s + 1) / float(n_seg)
        y0_s = y_bot + (y_top - y_bot) * u0
        y1_s = y_bot + (y_top - y_bot) * u1
        # Authentic gently convex Lotte World Tower taper curve!
        r0_s = 2.65 * ((1.0 - u0 * 0.86) ** 0.76)
        r1_s = 2.65 * ((1.0 - u1 * 0.86) ** 0.76)
        # Curtain-wall glass tower texture with emissive glowing office window cells!
        M.cylinder((lt_x, y0_s, lt_z), (lt_x, y1_s, lt_z), r0_s, r1_s, 14, (0.85, 0.92, 1.05), TEX_TOWER_GLASS, emissive=0.58, caps=False, uv_scale=(2.0, 1.2))
        # Subtle glowing silver architectural floor belt on structural setbacks
        if s in (2, 5, 7, 9):
            M.cylinder((lt_x, y1_s - 0.10, lt_z), (lt_x, y1_s + 0.10, lt_z), r1_s + 0.06, r1_s + 0.06, 14, (0.76, 0.90, 1.0), TEX_PLAIN, emissive=1.25)
    # 4 sleek illuminated vertical glass-seam corner fins hugging the curved profile
    for a_i in range(4):
        ang = a_i * (math.pi * 0.5) + 0.38
        ca, sa = math.cos(ang), math.sin(ang)
        for s in range(n_seg):
            u0, u1 = s / float(n_seg), (s + 1) / float(n_seg)
            y0_s = y_bot + (y_top - y_bot) * u0
            y1_s = y_bot + (y_top - y_bot) * u1
            r0_s = 2.65 * ((1.0 - u0 * 0.86) ** 0.76) + 0.05
            r1_s = 2.65 * ((1.0 - u1 * 0.86) ** 0.76) + 0.05
            M.cylinder((lt_x + ca * r0_s, y0_s, lt_z + sa * r0_s), (lt_x + ca * r1_s, y1_s, lt_z + sa * r1_s), 0.07, 0.055, 5, (0.68, 0.88, 1.0), TEX_PLAIN, emissive=1.10)
    # Signature Lotte World Tower diagonal split V-crown peaks + pulsing red beacon!
    M.cylinder((lt_x - 0.28, y_top, lt_z - 0.20), (lt_x - 0.18, y_top + 1.55, lt_z - 0.12), 0.32, 0.08, 6, (0.72, 0.90, 1.0), TEX_PLAIN, emissive=1.35)
    M.cylinder((lt_x + 0.28, y_top, lt_z + 0.20), (lt_x + 0.18, y_top + 1.25, lt_z + 0.12), 0.30, 0.08, 6, (0.72, 0.90, 1.0), TEX_PLAIN, emissive=1.20)
    pulse = 0.65 + 0.35 * math.sin(t * 4.5)
    M.sphere((lt_x - 0.18, y_top + 1.72, lt_z - 0.12), 0.36, 5, 8, (1.0, 0.24, 0.28), TEX_PLAIN, emissive=2.8 * pulse)
    # Shimmering reflection of Lotte World Tower on frozen Han River!
    for ry in range(8):
        M.box((lt_x - 3.6 - ry * 1.5, -4.46, lt_z), (1.1, 0.04, 1.6 - ry * 0.12), (0.66, 0.84, 1.0), TEX_PLAIN, emissive=0.58 * (1.0 - ry * 0.09))

    # 5) Surrounding Seoul riverside skyscrapers with curtain-wall window texture & sparkling river reflections!
    for bi in range(28):
        bz = -36.0 + bi * 2.65 + z_scroll * 0.22
        if abs(bz - lt_z) < 3.2:
            continue
        bx = side_x + float(rng.uniform(-1.5, 5.5))
        bw = float(rng.uniform(1.4, 2.7))
        bh = float(rng.uniform(4.4, 12.6))
        M.box((bx, -4.5 + bh * 0.5, bz), (bw, bh, bw * 0.9), (0.68, 0.76, 0.92), TEX_TOWER_GLASS, uv_tile=0.32, emissive=0.42)
        if bi % 3 == 0:
            # Rooftop accent spire or beacon
            M.sphere((bx, -4.5 + bh + 0.25, bz), 0.16, 4, 5, (1.0, 0.30, 0.32), TEX_PLAIN, emissive=1.8)
        if bi % 2 == 0:
            M.box((bx - 5.5, -4.46, bz), (4.2, 0.04, 0.52), (0.84, 0.76, 0.56), TEX_PLAIN, emissive=0.38)
    # Riverside highway warm & ruby car light streaks along Gangbyeonbuk-ro!
    for ci in range(18):
        cz = ((ci * 4.2 + t * 5.0) % 74.0) - 37.0
        col_car = (1.0, 0.88, 0.58) if ci % 2 == 0 else (1.0, 0.26, 0.28)
        M.box((side_x - 2.6, -4.18, cz), (0.28, 0.14, 0.85), col_car, TEX_PLAIN, emissive=1.6)
    # Winter crescent moon in upper sky
    M.sphere((side_x + 8.0, 18.2, -24.0), 1.35, 8, 12, (1.0, 0.94, 0.78), TEX_PLAIN, emissive=1.85)


def build_fireworks_aurora(M: MeshBuilder, t: float, side_x: float = 28.0) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Shot 5 & 6: 00:00 Aurora veil ribbons & grand 3D ray-burst New Year fireworks over Seoul."""
    dyn_lights: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for rib, (base_y, z_off, col_a, col_b, em_s) in enumerate((
        (17.5, -22.0, (0.14, 0.88, 0.68), (0.24, 0.54, 0.92), 0.78),
        (20.5, -26.0, (0.48, 0.28, 0.88), (0.18, 0.82, 0.74), 0.62),
    )):
        segs = 22
        pts_bot: list[tuple[float, float, float]] = []
        pts_top: list[tuple[float, float, float]] = []
        for s in range(segs + 1):
            u = s / float(segs)
            z = -38.0 + u * 54.0 + z_off * 0.2
            wave = math.sin(u * 8.0 + t * 1.15 + rib * 2.1) * 2.8 + math.cos(u * 4.5 - t * 0.8) * 1.4
            x = side_x + 5.0 + wave
            h = 3.8 + math.sin(u * 11.0 + t * 1.8) * 1.1
            pts_bot.append((x, base_y, z))
            pts_top.append((x + 0.8, base_y + h, z))
        for s in range(segs):
            u = s / float(segs)
            fade = math.sin(u * math.pi) ** 1.2
            col = lerp3(col_a, col_b, 0.5 + 0.5 * math.sin(u * 6.0 + t))
            c_use = (col[0] * fade * 0.75, col[1] * fade * 0.75, col[2] * fade * 0.75)
            M.quad(pts_bot[s], pts_bot[s + 1], pts_top[s + 1], pts_top[s], col=c_use, tex=TEX_PLAIN, emissive=em_s * fade)

    bursts = [
        (side_x - 1.5, 13.8, -17.5, 0.00, (1.00, 0.78, 0.28)),
        (side_x + 1.5, 15.5, -1.5, 0.55, (0.28, 0.94, 1.00)),
        (side_x - 2.0, 11.8, 5.5, 1.15, (1.00, 0.36, 0.64)),
        (side_x + 0.5, 16.5, -11.5, 1.70, (1.00, 0.88, 0.44)),
        (side_x - 1.0, 11.2, -23.5, 2.15, (0.68, 0.48, 1.00)),
    ]
    n_rays = 28
    ga = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n_rays):
        yy = 1.0 - (i / float(n_rays - 1)) * 2.0
        rr = math.sqrt(max(0.0, 1.0 - yy * yy))
        th = ga * i
        dirs.append((math.cos(th) * rr, yy, math.sin(th) * rr))

    for bi, (bx, by, bz, phase, bcol) in enumerate(bursts):
        cycle = 2.5
        age = ((t - 14.0 + phase) % cycle) / cycle
        if age < 0.12:
            u = age / 0.12
            ry = 2.5 + (by - 2.5) * u
            M.cylinder((bx, ry - 1.2, bz), (bx, ry, bz), 0.08, 0.20, 5, (1.0, 0.90, 0.60), TEX_PLAIN, emissive=2.4)
            continue
        u = (age - 0.12) / 0.88
        exp_r = 7.4 * (1.0 - (1.0 - u) ** 2.3)
        grav = 2.8 * (u * u)
        bright = max(0.0, (1.0 - u) ** 1.25)
        if bright > 0.08:
            if u < 0.25:
                M.sphere((bx, by, bz), 1.15 * (1.0 - u / 0.25), 5, 8, (1.0, 0.96, 0.82), TEX_PLAIN, emissive=2.8)
            dyn_lights.append(((bx - 12.0, by * 0.55, bz), bcol, 2.2 * bright))
            for di, (dx, dy, dz) in enumerate(dirs):
                spd = 0.82 + 0.32 * ((di * 7 + bi * 3) % 5) / 4.0
                p_tip = (bx + dx * exp_r * spd, by + dy * exp_r * spd - grav, bz + dz * exp_r * spd)
                p_tail = (bx + dx * exp_r * spd * 0.62, by + dy * exp_r * spd * 0.62 - grav * 0.52, bz + dz * exp_r * spd * 0.62)
                tw = 0.75 + 0.25 * math.sin(t * 22.0 + di * 1.9)
                M.cylinder(p_tail, p_tip, 0.085 * bright, 0.17 * bright, 4, bcol, TEX_PLAIN, emissive=2.5 * bright * tw, caps=False)
                M.sphere(p_tip, 0.28 * (0.45 + 0.55 * bright), 3, 5, (1.0, 0.95, 0.84), TEX_PLAIN, emissive=2.6 * bright * tw)
    return dyn_lights


def build_finale_2027(M: MeshBuilder, t: float) -> None:
    """Shot 6: 'GOODBYE 2026' dissolves into starlight dust -> radiant golden 3D '2027' emerges!"""
    local_t = max(0.0, t - 18.2)  # Shot 6 runs 18.2 -> 23.0 (4.8s)
    cx, cz, rot_y = 13.4, -9.8, -0.62

    # Phase A (0.0 -> 1.55s hold, 1.55 -> 2.45s scatter dissolve): Icy cyan-silver "GOODBYE 2026"
    if local_t < 2.50:
        intro = smoothstep(0.0, 0.35, local_t)
        dissolve = smoothstep(1.50, 2.45, local_t)
        y_base = 10.2 + math.sin(t * 2.0) * 0.14
        col_top = (0.72, 0.92, 1.00)
        col_yr = (0.58, 0.86, 1.00)
        M.voxel_text_3d(
            "GOODBYE", (cx, y_base + 1.85, cz), voxel=0.27, depth=0.30,
            col=col_top, emissive=1.35 * intro, rot_y=rot_y, scatter=dissolve, scale_in=intro,
        )
        M.voxel_text_3d(
            "2026", (cx, y_base - 0.55, cz), voxel=0.50, depth=0.44,
            col=col_yr, emissive=1.45 * intro, rot_y=rot_y, scatter=dissolve, scale_in=intro,
        )

    # Golden transition burst flash right as 2026 dissolves and 2027 ignites (local_t ~ 2.15..2.75s)
    if 2.05 <= local_t <= 2.95:
        fu = (local_t - 2.05) / 0.90
        flash_s = math.sin(fu * math.pi)
        M.sphere((cx, 10.4, cz), 0.45 + 1.65 * fu, 5, 8, (1.0, 0.88, 0.44), TEX_PLAIN, emissive=2.0 * flash_s)

    # Phase B (2.15s -> 4.8s): Radiant golden 3D "2027" materializes & ignites!
    if local_t >= 2.10:
        u27 = clamp01((local_t - 2.10) / 0.75)
        rise = smoothstep(0.0, 1.0, u27)
        glow = 0.70 + 0.90 * rise + 0.14 * math.sin(t * 5.5)
        y_pos = 9.4 + rise * 1.3 + math.sin(t * 2.0) * 0.16
        M.voxel_text_3d(
            "2027", (cx, y_pos, cz), voxel=0.58, depth=0.54,
            col=(1.0, 0.76, 0.22), emissive=glow, rot_y=rot_y,
            scatter=max(0.0, (1.0 - rise) * 0.45), scale_in=0.25 + 0.75 * rise,
        )
        for i in range(24):
            ang = t * 1.15 + i * (TAU / 24.0)
            rx = cx + math.cos(ang) * (6.2 + (i % 3) * 1.0)
            ry = y_pos + math.sin(ang * 2.0 + i) * 2.1
            rz = cz + math.sin(ang) * (4.8 + (i % 2) * 1.0)
            M.sphere((rx, ry, rz), 0.13 * rise, 3, 5, (1.0, 0.86, 0.42), TEX_PLAIN, emissive=1.9 * rise)


def build_snow_environment(M: MeshBuilder, t: float, *, dense_exterior: bool = True) -> None:
    """Moonlit snow embankment, frosted winter pines & 3D falling snowflakes."""
    if dense_exterior:
        M.box((-11.0, -1.6, 0.0), (16.0, 2.2, 86.0), (0.36, 0.44, 0.64), TEX_SNOW, 0.28)
        span = 7.5
        off_z = (t * 9.5) % span
        for k in range(-5, 7):
            tz = k * span + off_z
            tx = -5.6 - (abs(k * 7) % 4) * 1.6
            M.cylinder((tx, -0.6, tz), (tx, 0.8, tz), 0.22, 0.18, 6, (0.32, 0.22, 0.16), TEX_WOOD_DARK)
            for ty, tr, th in ((0.7, 1.55, 1.8), (1.8, 1.25, 1.6), (2.8, 0.88, 1.4)):
                M.cylinder((tx, ty, tz), (tx, ty + th, tz), tr, 0.08, 8, (0.12, 0.30, 0.20), TEX_PINE)
                M.cylinder((tx, ty + th * 0.55, tz), (tx, ty + th + 0.08, tz), tr * 0.62, 0.06, 8, (0.56, 0.66, 0.84), TEX_SNOW)
    rng = np.random.default_rng(777)
    n_snow = 140 if dense_exterior else 85
    sx0 = rng.uniform(-14.0, 24.0, n_snow)
    sy0 = rng.uniform(0.0, 16.0, n_snow)
    sz0 = rng.uniform(-22.0, 14.0, n_snow)
    spd = rng.uniform(1.6, 3.2, n_snow)
    for i in range(n_snow):
        sx = float(sx0[i]) + math.sin(t * 1.7 + i) * 0.65
        sy = (float(sy0[i]) - t * float(spd[i])) % 16.0 - 1.5
        sz = ((float(sz0[i]) + t * 8.5) % 36.0) - 22.0
        if not dense_exterior and abs(sx) < 2.2:
            sx += 4.2 if sx >= 0 else -4.2
        M.box((sx, sy, sz), (0.09, 0.09, 0.09), (0.80, 0.88, 0.98), TEX_PLAIN, emissive=0.65)


# ---------------------------------------------------------------------------
# OpenGL 3.3 (moderngl) 쉐이더 & PS1 3D 렌더러 + 하단 실시간 파이썬 코드 HUD
# ---------------------------------------------------------------------------
VERT_SHADER = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
in vec3 in_col;
in float in_tex;
in float in_emis;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_pos;
out vec3 v_norm;
out vec2 v_uv;
out vec3 v_col;
out float v_tex;
out float v_emis;

void main() {
    v_pos = in_pos;
    v_norm = in_norm;
    v_uv = in_uv;
    v_col = in_col;
    v_tex = in_tex;
    v_emis = in_emis;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

FRAG_SHADER = """
#version 330 core
in vec3 v_pos;
in vec3 v_norm;
in vec2 v_uv;
in vec3 v_col;
in float v_tex;
in float v_emis;

uniform sampler2DArray u_tex_arr;
uniform vec3 u_cam_pos;
uniform vec3 u_amb_sky;
uniform vec3 u_amb_gnd;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

uniform int u_num_lights;
uniform vec3 u_light_pos[12];
uniform vec3 u_light_col[12];
uniform float u_light_rad[12];

out vec4 f_color;

void main() {
    vec3 tex_c = texture(u_tex_arr, vec3(v_uv, floor(v_tex + 0.5))).rgb;
    vec3 base = tex_c * v_col;
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(u_cam_pos - v_pos);

    // Hemisphere ambient lighting
    float hemi = N.y * 0.5 + 0.5;
    vec3 lit = base * mix(u_amb_gnd, u_amb_sky, hemi);

    // Dynamic point lights + subtle metallic/gloss specular rim highlight
    for (int i = 0; i < u_num_lights; i++) {
        vec3 L = u_light_pos[i] - v_pos;
        float dist = length(L);
        vec3 Ldir = L / max(dist, 0.0001);
        float att = 1.0 / (1.0 + (dist * dist) / max(0.05, u_light_rad[i] * u_light_rad[i]));
        float ndl = max(0.0, dot(N, Ldir) * 0.72 + 0.28);
        vec3 H = normalize(Ldir + V);
        float spec = pow(max(0.0, dot(N, H)), 24.0) * 0.16;
        lit += (base * ndl + vec3(spec)) * u_light_col[i] * att;
    }

    lit += base * v_emis;

    float d_cam = length(u_cam_pos - v_pos);
    float fog_f = clamp((d_cam - u_fog_start) / max(1.0, u_fog_end - u_fog_start), 0.0, 1.0);
    fog_f *= 1.0 / (1.0 + v_emis * 1.4);
    vec3 final_c = mix(lit, u_fog_col, fog_f);

    final_c = final_c / (1.0 + final_c * 0.26);
    f_color = vec4(clamp(final_c, 0.0, 1.0), 1.0);
}
"""

TOKEN_RE = re.compile(
    r"(?P<kw>\b(?:def|class|return|for|in|if|elif|else|import|from|as|with|True|False|None|and|or|not|while|continue)\b)"
    r"|(?P<mod>\b(?:self|np|math|M)\b)"
    r"|(?P<num>\b\d+(?:\.\d+)?\b)"
    r"|(?P<str>\"[^\"]*\"|'[^']*')"
    r"|(?P<func>\b[A-Za-z_]\w*(?=\s*\())"
    r"|(?P<op>[+\-*/=<>!:,\[\](){}.]+)"
    r"|(?P<ident>\b[A-Za-z_]\w*\b)"
    r"|(?P<ws>\s+)"
)
TOKEN_COLORS = {
    "kw": (204, 152, 232),
    "mod": (144, 198, 246),
    "num": (248, 204, 128),
    "str": (240, 176, 146),
    "func": (244, 174, 134),
    "op": (146, 136, 172),
    "ident": (216, 212, 230),
    "ws": (216, 212, 230),
}


class MidnightSnowExpressApp:
    def __init__(self, show_code: bool = True) -> None:
        pygame.init()
        self.show_code = show_code
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self.prog = self.ctx.program(vertex_shader=VERT_SHADER, fragment_shader=FRAG_SHADER)
        self.fbo_color = self.ctx.texture((RETRO_W, RETRO_H), 4, dtype="f1")
        self.fbo_color.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbo_depth = self.ctx.depth_renderbuffer((RETRO_W, RETRO_H))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.fbo_color], depth_attachment=self.fbo_depth)

        # Upload 18-layer 128x128 high-detail PS1 texture array
        tex_data = build_ps1_textures()
        self.tex_arr = self.ctx.texture_array((128, 128, 18), 3, data=tex_data.tobytes())
        self.tex_arr.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.tex_arr.repeat_x = True
        self.tex_arr.repeat_y = True
        self.tex_arr.use(location=0)
        self.prog["u_tex_arr"].value = 0

        self.font_hud = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 25)
        self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 24)
        self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 23)
        self.line_h, self.fade_h = 36, 36
        self.shot_code_blocks = self._extract_shot_code_blocks(Path(__file__))

    def _load_font(self, names: tuple[str, ...], size: int) -> pygame.font.Font:
        for nm in names:
            p = pygame.font.match_font(nm)
            if p:
                return pygame.font.Font(p, size)
        return pygame.font.SysFont("monospace", size)

    def _extract_shot_code_blocks(self, path: Path) -> list[list[tuple[int, str]]]:
        raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
        blocks: list[list[tuple[int, str]]] = []
        for _, _, _, anchor in SHOTS:
            start = 0
            for idx, ln in enumerate(raw):
                if ln.lstrip().startswith(anchor):
                    start = idx
                    break
            out: list[tuple[int, str]] = []
            for idx in range(start, min(len(raw), start + 48)):
                s = raw[idx].split("#", 1)[0].rstrip()
                st = s.strip()
                if not st or st.startswith('"""'):
                    continue
                s_ascii = "".join(ch for ch in s if 32 <= ord(ch) < 127)
                if not s_ascii.strip():
                    continue
                out.append((idx + 1, s_ascii[:SAFE_CODE_CHARS]))
                if len(out) >= 24:
                    break
            blocks.append(out)
        return blocks

    def _get_shot(self, t: float) -> tuple[int, float, float, str]:
        t_c = max(0.0, min(TOTAL_SECONDS - 1e-4, t))
        for idx, (t0, t1, name, _) in enumerate(SHOTS):
            if t0 <= t_c < t1 or idx == len(SHOTS) - 1:
                u = clamp01((t_c - t0) / max(1e-4, t1 - t0))
                return idx, u, t_c - t0, name
        return 0, 0.0, 0.0, SHOTS[0][2]

    def _build_shot_scene(self, t: float) -> tuple[MeshBuilder, tuple[float, float, float], tuple[float, float, float], float, dict[str, Any]]:
        shot_idx, u, local_t, shot_name = self._get_shot(t)
        M = MeshBuilder()
        lights: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []

        if shot_idx == 0:
            build_locomotive(M, t, z_off=0.0)
            build_seoul_skyline(M, t, side_x=32.0, z_scroll=0.0, with_truss=False)
            build_snow_environment(M, t, dense_exterior=True)
            eye = (-6.1 + u * 1.4, 2.08 + math.sin(t * 1.8) * 0.12, -8.0 + u * 2.8)
            target = (0.0, 1.44, -1.6 + u * 2.2)
            fov = 53.0
            lights = [
                ((0.0, 1.9, -5.2), (1.85, 1.42, 0.72), 6.2),
                ((-2.5, 2.3, 1.5), (1.35, 0.88, 0.40), 5.0),
                ((-2.4, 2.1, 11.5), (1.25, 0.78, 0.34), 5.6),
                ((-5.0, 11.0, -6.0), (0.52, 0.68, 1.12), 18.0),
            ]
            env = {"bg": (0.02, 0.04, 0.11), "amb_sky": (0.20, 0.26, 0.44), "amb_gnd": (0.08, 0.10, 0.18), "fog": (0.03, 0.06, 0.14), "fs": 18.0, "fe": 66.0}

        elif shot_idx == 1:
            build_cabin_interior(M, t)
            build_cat_and_cocoa(M, t)
            build_seoul_skyline(M, t, side_x=24.0, z_scroll=0.0, with_truss=True)
            build_snow_environment(M, t, dense_exterior=False)
            sway_x = math.sin(t * 2.35) * 0.06
            eye = (sway_x, 1.50 + math.sin(t * 4.7) * 0.015, 2.7 - u * 3.8)
            target = (-0.12, 1.42, -8.8)
            fov = 56.0
            sway_l = math.sin(t * 2.35) * 0.10
            lights = [
                ((sway_l * 0.5, 2.30, -6.6), (1.18, 0.80, 0.40), 3.6),
                ((sway_l * 0.5, 2.30, -3.4), (1.18, 0.80, 0.40), 3.6),
                ((sway_l * 0.5, 2.30, -0.2), (1.18, 0.80, 0.40), 3.6),
                ((-1.10, 1.45, -7.55), (1.10, 0.72, 0.34), 2.8),  # Warm Christmas tree glow!
                ((0.0, 2.55, -8.4), (0.85, 0.52, 0.18), 2.4),
                ((3.5, 1.8, -3.0), (0.34, 0.50, 0.88), 5.5),
            ]
            env = {"bg": (0.02, 0.04, 0.11), "amb_sky": (0.14, 0.11, 0.10), "amb_gnd": (0.08, 0.06, 0.05), "fog": (0.03, 0.05, 0.12), "fs": 16.0, "fe": 54.0}

        elif shot_idx == 2:
            build_cabin_interior(M, t)
            build_cat_and_cocoa(M, t)
            build_seoul_skyline(M, t, side_x=24.0, z_scroll=0.0, with_truss=True)
            build_snow_environment(M, t, dense_exterior=False)
            eye = (0.44 + u * 0.12, 1.34 - u * 0.04, -0.44 - u * 0.12)
            target = (1.28, 1.02, -1.52)
            fov = 45.0
            lights = [
                ((1.48, 1.24, -1.26), (1.24, 0.86, 0.44), 2.1),
                ((0.0, 2.30, -0.2), (0.86, 0.60, 0.30), 3.4),
                ((0.0, 2.30, -3.4), (0.86, 0.60, 0.30), 3.4),
                ((2.8, 1.6, -1.5), (0.44, 0.66, 1.08), 3.8),
            ]
            env = {"bg": (0.02, 0.04, 0.11), "amb_sky": (0.16, 0.13, 0.12), "amb_gnd": (0.09, 0.06, 0.05), "fog": (0.03, 0.06, 0.13), "fs": 16.0, "fe": 52.0}

        elif shot_idx == 3:
            build_cabin_interior(M, t)
            build_cat_and_cocoa(M, t)
            build_seoul_skyline(M, t, side_x=26.0, z_scroll=u * 4.5, with_truss=True)
            build_snow_environment(M, t, dense_exterior=False)
            eye = (0.28, 1.38, -0.62 - u * 0.85)
            target = (18.5, 4.2 + u * 1.2, -7.8 + u * 1.4)
            fov = 56.0
            lights = [
                ((1.48, 1.24, -1.26), (1.10, 0.76, 0.38), 2.2),
                ((0.0, 2.30, -0.2), (0.80, 0.56, 0.28), 3.2),
                ((10.0, 8.0, -8.0), (0.50, 0.70, 1.15), 24.0),
            ]
            env = {"bg": (0.02, 0.04, 0.12), "amb_sky": (0.16, 0.20, 0.32), "amb_gnd": (0.08, 0.08, 0.12), "fog": (0.03, 0.06, 0.15), "fs": 24.0, "fe": 76.0}

        elif shot_idx == 4:
            build_locomotive(M, t, z_off=4.0 - u * 5.0)
            build_seoul_skyline(M, t, side_x=27.0, z_scroll=0.0, with_truss=True)
            fw_lights = build_fireworks_aurora(M, t, side_x=27.0)
            build_snow_environment(M, t, dense_exterior=True)
            eye = (-8.5 + u * 2.2, 2.7 + u * 1.7, 5.5 - u * 3.5)
            target = (15.5, 8.4 + u * 2.0, -9.5)
            fov = 56.0
            lights = [
                ((0.0, 2.2, 1.5), (1.45, 1.05, 0.48), 6.5),
                ((-3.0, 12.0, -5.0), (0.42, 0.74, 0.96), 22.0),
            ] + fw_lights[:8]
            env = {"bg": (0.02, 0.04, 0.12), "amb_sky": (0.20, 0.28, 0.44), "amb_gnd": (0.08, 0.11, 0.18), "fog": (0.03, 0.06, 0.15), "fs": 28.0, "fe": 86.0}

        else:
            build_locomotive(M, t, z_off=2.5 - u * 6.5)
            build_seoul_skyline(M, t, side_x=28.0, z_scroll=0.0, with_truss=True)
            fw_lights = build_fireworks_aurora(M, t, side_x=28.0)
            build_finale_2027(M, t)
            build_snow_environment(M, t, dense_exterior=True)
            eye = (-12.5 - u * 4.0, 4.4 + u * 1.9, 10.5 + u * 4.0)
            target = (11.0, 7.6 + u * 0.9, -8.8)
            fov = 54.0
            lights = [
                ((13.8, 10.5, -9.8), (1.85, 1.38, 0.54), 14.0),
                ((0.0, 2.2, 0.0), (1.45, 1.05, 0.48), 7.2),
                ((-4.0, 14.0, -4.0), (0.40, 0.76, 0.98), 24.0),
            ] + fw_lights[:7]
            env = {"bg": (0.02, 0.04, 0.12), "amb_sky": (0.20, 0.28, 0.44), "amb_gnd": (0.08, 0.11, 0.18), "fog": (0.03, 0.06, 0.15), "fs": 32.0, "fe": 94.0}

        env["lights"] = lights[:12]
        env["shot_idx"] = shot_idx
        env["shot_u"] = u
        env["shot_local_t"] = local_t
        env["shot_name"] = shot_name
        return M, eye, target, fov, env

    def _render_gl_pil(self, t: float) -> tuple[Image.Image, dict[str, Any]]:
        M, eye, target, fov, env = self._build_shot_scene(t)
        vdata = M.pack()

        self.fbo.use()
        bg = env["bg"]
        self.ctx.clear(bg[0], bg[1], bg[2], 1.0, depth=1.0)

        view = look_at_mat(eye, target)
        proj = perspective_mat(fov, RETRO_W / float(RETRO_H), 0.12, 140.0)
        self.prog["u_view"].write(view.T.astype("f4").tobytes())
        self.prog["u_proj"].write(proj.T.astype("f4").tobytes())
        self.prog["u_cam_pos"].value = tuple(float(v) for v in eye)
        self.prog["u_amb_sky"].value = env["amb_sky"]
        self.prog["u_amb_gnd"].value = env["amb_gnd"]
        self.prog["u_fog_col"].value = env["fog"]
        self.prog["u_fog_start"].value = float(env["fs"])
        self.prog["u_fog_end"].value = float(env["fe"])

        lights = env["lights"]
        n_l = min(12, len(lights))
        l_pos = [(0.0, 0.0, 0.0)] * 12
        l_col = [(0.0, 0.0, 0.0)] * 12
        l_rad = [1.0] * 12
        for i in range(n_l):
            l_pos[i] = tuple(float(v) for v in lights[i][0])
            l_col[i] = tuple(float(v) for v in lights[i][1])
            l_rad[i] = float(lights[i][2])
        self.prog["u_num_lights"].value = n_l
        self.prog["u_light_pos"].value = l_pos
        self.prog["u_light_col"].value = l_col
        self.prog["u_light_rad"].value = l_rad

        vbo = self.ctx.buffer(vdata.tobytes())
        vao = self.ctx.vertex_array(
            self.prog,
            [(vbo, "3f 3f 2f 3f 1f 1f", "in_pos", "in_norm", "in_uv", "in_col", "in_tex", "in_emis")],
        )
        vao.render(moderngl.TRIANGLES)
        raw = self.fbo.read(components=3, dtype="f1")
        vao.release()
        vbo.release()

        im_retro = Image.frombytes("RGB", (RETRO_W, RETRO_H), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        # 3x NEAREST integer upscale -> razor-sharp high-detail retro PS1 pixels at 1440x1656!
        im_hi = im_retro.resize((ART_W, ART_H), Image.Resampling.NEAREST)
        base_arr = np.asarray(im_hi, dtype=np.float32) / 255.0

        hi = np.clip((base_arr - 0.68) / 0.32, 0.0, 1.0)
        hi_s = Image.fromarray(np.clip(hi * 255.0, 0, 255).astype(np.uint8)).resize((ART_W // 4, ART_H // 4), Image.Resampling.BILINEAR)
        g1 = np.asarray(hi_s.filter(ImageFilter.GaussianBlur(radius=4.5)).resize((ART_W, ART_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        g2 = np.asarray(hi_s.filter(ImageFilter.GaussianBlur(radius=14.0)).resize((ART_W, ART_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        comp = base_arr * 1.02 + g1 * 0.36 + g2 * 0.22

        yy, xx = np.mgrid[0:ART_H, 0:ART_W].astype(np.float32)
        vig = 1.0 - 0.22 * (((xx / ART_W - 0.5) * 1.65) ** 2 + ((yy / ART_H - 0.5) * 1.55) ** 2)
        hud_dim = 1.0 - 0.52 * np.clip((yy - (ART_H - 220)) / 220.0, 0.0, 1.0)
        comp = np.clip(comp * (np.clip(vig, 0.68, 1.0) * hud_dim)[:, :, None], 0.0, 1.0)

        u = float(env["shot_u"])
        cut_fade = min(1.0, u / 0.045, (1.0 - u) / 0.045)
        if cut_fade < 1.0:
            comp *= 0.35 + 0.65 * cut_fade

        art_pil = Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8))
        return art_pil, {
            "shot_idx": env["shot_idx"],
            "shot_name": env["shot_name"],
            "shot_local_t": env["shot_local_t"],
            "triangles": M.tri_count,
        }

    def _blit_code(self, surf: pygame.Surface, text: str, x: int, y: int) -> int:
        cx, pos = x, 0
        for m in TOKEN_RE.finditer(text):
            if m.start() > pos:
                s = self.font_code.render(text[pos : m.start()], True, (216, 212, 230))
                surf.blit(s, (cx, y))
                cx += s.get_width()
            s = self.font_code.render(m.group(0), True, TOKEN_COLORS.get(m.lastgroup or "ident", (216, 212, 230)))
            surf.blit(s, (cx, y))
            cx += s.get_width()
            pos = m.end()
        if pos < len(text):
            s = self.font_code.render(text[pos:], True, (216, 212, 230))
            surf.blit(s, (cx, y))
            cx += s.get_width()
        return cx

    def render_frame(self, t: float) -> pygame.Surface:
        art_pil, stats = self._render_gl_pil(t)
        art_surf = pygame.image.frombytes(art_pil.tobytes(), art_pil.size, "RGB")

        shot_idx = int(stats["shot_idx"])
        hud_lines = [
            ("@korea_dotart", (226, 230, 244), 195),
            (f"shot {shot_idx + 1}/6 · {stats['shot_name']}", (255, 214, 158), 220),
            (f"triangles {int(stats['triangles']):,d}", (166, 218, 246), 195),
        ]
        hy = ART_H - 122
        for txt, col, alpha in hud_lines:
            sh = self.font_hud.render(txt, True, (6, 8, 14))
            sh.set_alpha(alpha)
            fg = self.font_hud.render(txt, True, col)
            fg.set_alpha(alpha)
            art_surf.blit(sh, (SAFE_PAD_X + 2, hy + 2))
            art_surf.blit(fg, (SAFE_PAD_X, hy))
            hy += 34

        tr = self.font_hud.render(f"t {t:05.2f}s", True, (210, 222, 242))
        tr.set_alpha(180)
        art_surf.blit(tr, (ART_W - tr.get_width() - SAFE_PAD_X, 118))

        if not self.show_code:
            return art_surf

        frame = pygame.Surface((ART_W, 2560))
        frame.fill((7, 8, 14))
        frame.blit(art_surf, (0, 0))

        is_midnight = shot_idx >= 4
        pygame.draw.rect(frame, (10, 11, 18), (0, ART_H, ART_W, BAR_H))
        accent = (255, 206, 128) if is_midnight else (142, 214, 248)
        pygame.draw.line(frame, (96, 82, 54) if is_midnight else (44, 62, 92), (0, ART_H), (ART_W, ART_H), 3)

        frame.blit(self.font_ui.render(f"midnight_express.py · {stats['shot_name']}", True, accent), (SAFE_PAD_X, ART_H + 14))
        frame.blit(self.font_ui.render("korea_dotart · OpenGL 3.3 · PS1 3D · 2K", True, (132, 140, 168)), (SAFE_PAD_X, ART_H + 46))
        r1 = self.font_ui.render(f"● running · {FPS} fps", True, (255, 132, 118) if is_midnight else (120, 232, 186))
        r2 = self.font_ui.render(f"tri {int(stats['triangles']):,d}", True, (132, 140, 168))
        frame.blit(r1, (ART_W - r1.get_width() - SAFE_PAD_X, ART_H + 14))
        frame.blit(r2, (ART_W - r2.get_width() - SAFE_PAD_X, ART_H + 46))

        code_area = pygame.Surface((ART_W, CODE_H))
        code_area.fill((7, 8, 14))
        lines = self.shot_code_blocks[shot_idx]
        local_t = float(stats["shot_local_t"])
        prog = 8.0 + local_t * 3.4
        active_idx = min(len(lines) - 1, int(prog))
        anchor_row = (CODE_H * 0.62) / float(self.line_h)
        scroll_px = max(0.0, prog - anchor_row) * self.line_h

        for i, (ln_num, txt) in enumerate(lines):
            y = int(round(20 + i * self.line_h - scroll_px))
            if y < -self.line_h or y > CODE_H or i > active_idx:
                continue
            show_txt = txt if i < active_idx else txt[: max(1, int((prog - int(prog)) * len(txt)))]
            if i == active_idx:
                pygame.draw.rect(code_area, (24, 22, 18) if is_midnight else (14, 20, 32), (0, y - 3, ART_W, self.line_h + 3))
            num_c = (232, 198, 136) if i == active_idx else (64, 68, 92)
            code_area.blit(self.font_code.render(f"{ln_num:3d}", True, num_c), (SAFE_PAD_X, y))
            ex = self._blit_code(code_area, show_txt, SAFE_PAD_X + 64, y)
            if i == active_idx:
                pygame.draw.rect(code_area, accent, (ex + 5, y + 3, 13, self.line_h - 8))

        for fy in range(self.fade_h):
            fr = pygame.Surface((ART_W, 1), pygame.SRCALPHA)
            fr.fill((7, 8, 14, int(255 * (1.0 - fy / float(self.fade_h)))))
            code_area.blit(fr, (0, fy))
            code_area.blit(fr, (0, CODE_H - 1 - fy))
        frame.blit(code_area, (0, ART_H + BAR_H))
        return frame

    def export_mp4(self, path: Path, seconds: float = TOTAL_SECONDS, fps: int = FPS) -> Path:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        path.parent.mkdir(parents=True, exist_ok=True)
        n_frames = max(1, int(round(seconds * fps)))
        cmd = [
            ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{ART_W}x2560", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                proc.stdin.write(pygame.image.tobytes(self.render_frame(i / float(fps)), "RGB"))
                if (i + 1) % max(1, n_frames // 6) == 0 or i + 1 == n_frames:
                    print(f"  [MP4] {i + 1}/{n_frames}", flush=True)
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.wait() != 0:
                raise RuntimeError(err[-800:])
        finally:
            if proc.poll() is None:
                proc.kill()
        return path

    def release(self) -> None:
        self.fbo.release()
        self.fbo_color.release()
        self.fbo_depth.release()
        self.tex_arr.release()
        self.prog.release()
        self.ctx.release()
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Midnight Snow Express 3D — High-Detail 6-Shot PS1 Low-Poly Python Engine")
    parser.add_argument("--preview", type=str)
    parser.add_argument("--time", type=float, default=1.8)
    parser.add_argument("--mp4", type=str)
    parser.add_argument("--seconds", type=float, default=TOTAL_SECONDS)
    parser.add_argument("--art-only", action="store_true")
    args = parser.parse_args()

    app = MidnightSnowExpressApp(show_code=not args.art_only)
    try:
        if args.preview:
            out = Path(args.preview)
            out.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(app.render_frame(args.time), str(out))
            print(f"Preview saved: {out}")
        elif args.mp4:
            app.export_mp4(Path(args.mp4), seconds=args.seconds)
            print(f"MP4 saved: {args.mp4}")
    finally:
        app.release()


if __name__ == "__main__":
    main()
