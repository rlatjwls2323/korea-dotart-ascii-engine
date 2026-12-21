"""
christmas_reveal.py — 눈 오는 겨울밤 창가 & 크리스마스 트리 점등 리빌 (2:1 릴스 + 실시간 코드 타이핑)
  - 0.0 ~ drop-0.9s : 고요한 겨울밤 창가, 눈발, 불 꺼진 트리 & 창가 고양이 실루엣
  - drop-0.9 ~ drop : 꼭대기 별 점화 + 트리 전구가 위에서 아래로 촤르륵 순차 점등 빌드업
  - drop ~ end      : 하이라이트 '짠!' 전체 LED 오너먼트 점등 + 2단 블룸 폭발 + 따뜻한 실내 노출 리빌

조작 키 (실시간 창):
  [SPACE] 일시정지 / 재생
  [R]     처음(t=0)부터 다시 재생 (빌드업 -> 드롭 확인)
  [D]     드롭 1.5초 직전으로 점프
  [C]     하단 코드 패널 ON / OFF
  [S]     현재 화면 PNG 저장 (output/)
  [M]     1080x1920 16초 릴스 MP4 내보내기 (output/)
  [ESC]   종료

CLI 예시:
  python christmas_reveal.py --mp4 output/christmas_reels.mp4 --seconds 16 --drop 5.0
  python christmas_reveal.py --mp4 output/christmas_bgm.mp4 --seconds 16 --drop 4.6 --audio song.mp3 --audio-start 12.0
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np

if any(flag in sys.argv for flag in ("--preview", "--gif", "--mp4")):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
from PIL import Image


# ---------------------------------------------------------------------------
# 캔버스 & 레이아웃 상수 (1080x1920 기준 아트 1248px : 코드 624px = 정확히 2:1)
# ---------------------------------------------------------------------------
PW, PH = 135, 156          # 135*8 = 1080px, 156*8 = 1248px
FPS = 30

# 창문 영역 좌표 (좌측 대형 격자 창문)
WIN_X0, WIN_X1 = 8, 72
WIN_Y0, WIN_Y1 = 16, 108
SILL_Y0, SILL_Y1 = 108, 115

# 트리 중심 좌표 (우측 히어로 크리스마스 트리)
TREE_CX = 102.5
TREE_TOP_Y = 23
TREE_BASE_Y = 126

BAYER_4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp_palette(stops: list[tuple[float, tuple[float, float, float]]], t: np.ndarray) -> np.ndarray:
    out = np.zeros((*t.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        mask = (t >= t0) & (t <= t1 if i == len(stops) - 2 else t < t1)
        if np.any(mask):
            f = np.clip((t[mask] - t0) / (t1 - t0 + 1e-6), 0.0, 1.0)
            f = 0.5 - 0.5 * np.cos(f * np.pi)
            c0_arr = np.array(c0, dtype=np.float32)
            c1_arr = np.array(c1, dtype=np.float32)
            out[mask] = c0_arr * (1.0 - f[:, None]) + c1_arr * f[:, None]
    return out


# ---------------------------------------------------------------------------
# 픽셀 아트 스프라이트: 빨간 목도리를 두르고 창가에 앉은 치즈 고양이 (17x18)
#   . 투명 / O 윤곽 / B 메인치즈털 / D 진한줄무늬 / L 크림배·발 / S 빨간목도리 / G 황금방울 / P 코·귀속
# ---------------------------------------------------------------------------
CAT_BODY_SPRITE = [
    "...OO.....OO.....",
    "..OBO.....OBO....",
    "..OBPO...OPBO....",
    "..OBBDBBBDBBO....",
    ".OBBBBBBBBBBBO...",
    ".OBBBLBBBLBBBO...",
    ".OBBBLBBBLBBBO...",
    ".OBBBLLPLLBBBO...",
    "..OBBBLLLBBBO....",
    "..OSSSSSSSSSO....",
    "..OSBBBGBBBSSO...",
    ".OBBBBLLLBBBBBO..",
    ".OBBBLLLLLBBBBO..",
    ".ODBBLLLLLBBBDO..",
    ".OBBBLLLLLBBBBO..",
    ".OBBBLBBBLBBBBO..",
    "..OOLLLOOLLLOO...",
    "....OOO..OOO.....",
]

# 고양이 눈 좌표 (짙은 에스프레소 눈 + 1px 하이라이트 캐치라이트로 몽글몽글 선명!)
CAT_EYE_DARK = [(5, 5), (5, 6), (9, 5), (9, 6)]
CAT_EYE_SHINE = [(5, 5), (9, 5)]
CAT_EYE_BLINK = [(4, 6), (5, 6), (9, 6), (10, 6)]
CAT_EAR_PERK_TIPS = [(3, -1), (4, -1), (10, -1), (11, -1)]


class ChristmasRevealScene:
    """잔잔한 겨울밤 창가 빌드업 -> 비트 드롭 순간 트리 점등 & 실내 노출 폭발 리빌 씬."""

    def __init__(self, drop_t: float = 5.0) -> None:
        self.drop_t = float(drop_t)
        self.rng = np.random.default_rng(20261225)
        self.yy, self.xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
        self.bayer = np.tile(BAYER_4, (PH // 4 + 1, PW // 4 + 1))[:PH, :PW, None]

        self._build_window_night_scene()
        self._build_room_geometry()
        self._build_christmas_tree()
        self._build_window_garland()
        self._build_gifts()
        self._build_snow_and_sparkles()

    def _build_window_night_scene(self) -> None:
        wh = WIN_Y1 - WIN_Y0
        ww = WIN_X1 - WIN_X0
        wy, wx = np.mgrid[0:wh, 0:ww].astype(np.float32)

        sky_stops = [
            (0.00, (0.04, 0.06, 0.16)),
            (0.38, (0.08, 0.11, 0.25)),
            (0.75, (0.14, 0.15, 0.32)),
            (1.00, (0.21, 0.19, 0.36)),
        ]
        sky = lerp_palette(sky_stops, np.clip(wy / float(wh - 1), 0.0, 1.0))

        # 창밖 은은한 초승달 (좌상단)
        mx, my = 14.0, 14.0
        dm2 = (wx - mx) ** 2 + (wy - my) ** 2
        sky += np.array([0.28, 0.34, 0.58], dtype=np.float32) * (np.exp(-dm2 / 90.0) * 0.42)[..., None]
        sky += np.array([0.52, 0.56, 0.72], dtype=np.float32) * (np.exp(-dm2 / 14.0) * 0.38)[..., None]
        crescent = [
            (0, -2, 0.72), (1, -2, 0.94), (2, -1, 1.08), (2, 0, 1.16),
            (2, 1, 1.08), (1, 2, 0.94), (0, 2, 0.72), (1, -1, 0.55), (1, 1, 0.55),
        ]
        for ox, oy, br in crescent:
            iy, ix = int(my + oy), int(mx + ox)
            if 0 <= iy < wh and 0 <= ix < ww:
                sky[iy, ix] = np.maximum(sky[iy, ix], np.array([1.05, 1.02, 0.94], dtype=np.float32) * br)

        # 창밖 멀리 보이는 눈 덮인 도시/마을 지붕 실루엣
        self.out_buildings = np.zeros((wh, ww), dtype=bool)
        self.out_snow_roofs = np.zeros((wh, ww), dtype=bool)
        self.out_windows: list[tuple[int, int, float]] = []

        city_specs = [
            (0, 7, 17), (7, 14, 24), (14, 20, 15), (21, 28, 28),
            (29, 36, 19), (37, 45, 25), (46, 53, 18), (54, 64, 22),
        ]
        for bx0, bx1, bh in city_specs:
            y0 = wh - bh
            self.out_buildings[y0:wh, bx0:bx1] = True
            self.out_snow_roofs[max(0, y0 - 1) : y0 + 1, bx0:bx1] = True
            for w_y in range(y0 + 3, wh - 2, 3):
                for w_x in range(bx0 + 1, bx1 - 1, 2):
                    if self.rng.random() < 0.44:
                        self.out_windows.append((w_x, w_y, float(self.rng.uniform(0.0, 6.28))))

        n_stars = 16
        self.out_star_x = self.rng.integers(2, ww - 2, size=n_stars)
        self.out_star_y = self.rng.integers(2, wh - 34, size=n_stars)
        self.out_star_phase = self.rng.uniform(0.0, 6.28, size=n_stars).astype(np.float32)
        self.out_star_speed = self.rng.uniform(1.1, 2.6, size=n_stars).astype(np.float32)

        self.win_sky_base = sky

    def _build_room_geometry(self) -> None:
        self.glass_mask = (
            (self.xx >= WIN_X0) & (self.xx < WIN_X1)
            & (self.yy >= WIN_Y0) & (self.yy < WIN_Y1)
        )
        outer_frame = (
            (self.xx >= WIN_X0 - 3) & (self.xx < WIN_X1 + 3)
            & (self.yy >= WIN_Y0 - 3) & (self.yy < WIN_Y1 + 2)
            & (~self.glass_mask)
        )
        muntin_v = self.glass_mask & (self.xx >= 39) & (self.xx <= 40)
        muntin_h = self.glass_mask & (self.yy >= 59) & (self.yy <= 60)
        self.window_frame = outer_frame | muntin_v | muntin_h

        self.sill_mask = (
            (self.xx >= WIN_X0 - 5) & (self.xx < WIN_X1 + 5)
            & (self.yy >= SILL_Y0) & (self.yy < SILL_Y1)
        )
        self.sill_top = (
            (self.xx >= WIN_X0 - 5) & (self.xx < WIN_X1 + 5)
            & (self.yy >= SILL_Y0) & (self.yy < SILL_Y0 + 2)
        )

        self.floor_y = 135
        self.floor_mask = self.yy >= self.floor_y
        self.baseboard_mask = (self.yy >= self.floor_y - 4) & (self.yy < self.floor_y)
        self.wall_stripe = ((self.xx.astype(np.int32) % 8) == 0).astype(np.float32)

        # 트리 아래 바닥을 아늑하게 감싸는 버건디-크림 직조 러그
        rug_cx, rug_cy = 96.0, 144.0
        rug_r2 = ((self.xx - rug_cx) / 42.0) ** 2 + ((self.yy - rug_cy) / 8.5) ** 2
        self.rug_mask = (rug_r2 <= 1.0) & (self.yy >= self.floor_y + 1)
        self.rug_border = (rug_r2 >= 0.74) & (rug_r2 <= 0.90) & self.rug_mask

    def _build_christmas_tree(self) -> None:
        """5단 풍성한 전나무 실루엣 + 층간 음영 + 황금 가랜드 + 글로시 오너먼트 사전 계산."""
        self.tree_mask = np.zeros((PH, PW), dtype=bool)
        self.tree_depth = np.zeros((PH, PW), dtype=np.float32)
        self.tree_tier_hl = np.zeros((PH, PW), dtype=np.float32)
        self.tree_tier_shadow = np.zeros((PH, PW), dtype=np.float32)
        self.tree_shade = np.zeros((PH, PW), dtype=np.float32)
        self.tree_tinsel = np.zeros((PH, PW), dtype=np.float32)

        tiers = [
            (24, 43, 0.6, 11.2),
            (38, 63, 4.8, 17.5),
            (56, 84, 8.2, 23.0),
            (76, 105, 11.5, 27.2),
            (96, 126, 14.5, 31.2),
        ]
        # 아래층부터 위로 덮어씌워 위쪽 가지가 아래쪽 가지 위에 그림자를 드리우는 입체감 구현!
        for ti in range(len(tiers) - 1, -1, -1):
            y0, y1, w0, w1 = tiers[ti]
            for y in range(y0, y1 + 1):
                frac = (y - y0) / float(max(1, y1 - y0))
                hw = w0 + (w1 - w0) * (frac ** 0.88)
                scallop = 1.20 * math.sin(frac * math.pi) if frac > 0.62 else 0.0
                hw += scallop
                xl = max(0, int(math.floor(TREE_CX - hw)))
                xr = min(PW - 1, int(math.ceil(TREE_CX + hw)))
                for px in range(xl, xr + 1):
                    if y == y1 and ((px + ti) % 3 == 0) and abs(px - TREE_CX) > 3:
                        continue
                    self.tree_mask[y, px] = True
                    rel_x = abs(px - TREE_CX) / max(1.0, hw)
                    self.tree_depth[y, px] = 1.0 - rel_x * 0.78
                    # 솔잎 텍스처 노이즈 + 가지 끝단 밝기
                    needle = 0.08 * math.sin(px * 1.7 + y * 0.9 + ti)
                    self.tree_tier_hl[y, px] = float(np.clip((1.0 - frac * 0.75) * 0.55 + (1.0 - rel_x) * 0.45 + needle, 0.0, 1.0))
                    # 가지 바로 위/아래 겹침 음영
                    self.tree_tier_shadow[y, px] = 0.32 if frac < 0.20 and ti > 0 else 0.0
                    self.tree_shade[y, px] = float(np.clip((px - (TREE_CX - hw)) / max(1.0, 2.0 * hw), 0.0, 1.0))

        self.trunk_mask = np.zeros((PH, PW), dtype=bool)
        self.trunk_mask[126:136, 99:107] = True
        self.pot_mask = np.zeros((PH, PW), dtype=bool)
        for y in range(132, 141):
            frac = (y - 132) / 8.0
            hw = 7.5 - frac * 1.8
            xl, xr = int(round(TREE_CX - hw)), int(round(TREE_CX + hw))
            self.pot_mask[y, xl : xr + 1] = True

        self.star_pos = (int(round(TREE_CX)), 21)

        # 사선 황금 틴셀 리본 + 웜 골드 꼬마전구 가랜드 (5줄)
        self.fairy_bulbs: list[tuple[int, int, float, float, int]] = []  # (x, y, norm_y, phase, color_idx)
        garland_bands = [
            (34, 41, 8.6),
            (50, 60, 14.8),
            (69, 81, 19.8),
            (89, 102, 24.4),
            (109, 121, 28.2),
        ]
        for bi, (y_start, y_end, span_hw) in enumerate(garland_bands):
            # 가느다란 황금 틴셀 라인
            steps = int(span_hw * 3.0)
            for s in range(steps + 1):
                u = s / float(max(1, steps))
                tx = int(round(TREE_CX - span_hw * 0.90 + u * (span_hw * 1.80)))
                sag = math.sin(u * math.pi) * 2.9
                ty = int(round(y_start + u * (y_end - y_start) + sag))
                if 0 <= tx < PW and 0 <= ty < PH and self.tree_mask[ty, tx]:
                    self.tree_tinsel[ty, tx] = max(self.tree_tinsel[ty, tx], 0.55)

            n_bulbs = max(7, int(span_hw * 0.68))
            for k in range(n_bulbs):
                u = (k + 0.5) / float(n_bulbs)
                bx = int(round(TREE_CX - span_hw * 0.88 + u * (span_hw * 1.76)))
                sag = math.sin(u * math.pi) * 2.9
                by = int(round(y_start + u * (y_end - y_start) + sag))
                if 0 <= bx < PW and 0 <= by < PH and self.tree_mask[by, bx]:
                    norm_y = (by - TREE_TOP_Y) / float(TREE_BASE_Y - TREE_TOP_Y)
                    phase = float(self.rng.uniform(0.0, 6.28))
                    c_idx = (bi + k) % 3
                    self.fairy_bulbs.append((bx, by, norm_y, phase, c_idx))

        # 보석 같은 글로시 오너먼트 (루비 레드, 샴페인 골드, 피치 코랄, 에메랄드, 사파이어 아이스)
        ornament_palette = [
            (1.30, 0.24, 0.34),   # 루비 레드
            (1.36, 0.98, 0.42),   # 샴페인 골드
            (1.32, 0.52, 0.44),   # 로즈 코랄
            (0.36, 1.16, 0.72),   # 에메랄드
            (0.56, 0.90, 1.32),   # 사파이어 아이스
        ]
        self.ornaments: list[tuple[int, int, tuple[float, float, float], float, float]] = []
        orn_coords = [
            (102, 32), (97, 39), (107, 41),
            (93, 49), (103, 52), (111, 55), (96, 60),
            (89, 68), (100, 71), (114, 70), (107, 78), (92, 80),
            (85, 88), (98, 91), (112, 90), (120, 95), (90, 99), (105, 101),
            (82, 110), (95, 112), (109, 111), (122, 114), (88, 120), (102, 121), (116, 120),
        ]
        for idx, (ox, oy) in enumerate(orn_coords):
            if 0 <= ox < PW and 0 <= oy < PH and self.tree_mask[oy, ox]:
                col = ornament_palette[idx % len(ornament_palette)]
                norm_y = (oy - TREE_TOP_Y) / float(TREE_BASE_Y - TREE_TOP_Y)
                phase = float(self.rng.uniform(0.0, 6.28))
                self.ornaments.append((ox, oy, col, norm_y, phase))

    def _build_window_garland(self) -> None:
        self.win_bulbs: list[tuple[int, int, float]] = []
        n = 11
        for i in range(n):
            u = i / float(n - 1)
            bx = int(round(WIN_X0 + 2 + u * (WIN_X1 - WIN_X0 - 4)))
            swag = abs(math.sin(u * math.pi * 2.0)) * 5.4
            by = int(round(WIN_Y0 + 1 + swag))
            self.win_bulbs.append((bx, by, float(i * 0.7)))

    def _build_gifts(self) -> None:
        self.gifts = [
            (77, 129, 11, 10, (0.78, 0.20, 0.28), (1.18, 0.92, 0.48)),
            (89, 132, 9, 8, (0.18, 0.50, 0.36), (1.20, 0.42, 0.42)),
            (110, 130, 11, 10, (0.88, 0.79, 0.64), (0.88, 0.24, 0.32)),
            (122, 133, 8, 7, (0.24, 0.34, 0.64), (1.20, 0.94, 0.52)),
        ]

    def _build_snow_and_sparkles(self) -> None:
        n_snow = 64
        self.snow_x = self.rng.uniform(WIN_X0, WIN_X1, size=n_snow).astype(np.float32)
        self.snow_y = self.rng.uniform(WIN_Y0, WIN_Y1, size=n_snow).astype(np.float32)
        self.snow_vy = self.rng.uniform(3.2, 8.2, size=n_snow).astype(np.float32)
        self.snow_phase = self.rng.uniform(0.0, 6.28, size=n_snow).astype(np.float32)
        self.snow_bright = self.rng.uniform(0.55, 1.08, size=n_snow).astype(np.float32)

        n_motes = 28
        self.mote_x = self.rng.uniform(4, PW - 4, size=n_motes).astype(np.float32)
        self.mote_y = self.rng.uniform(14, PH - 8, size=n_motes).astype(np.float32)
        self.mote_vy = self.rng.uniform(0.8, 2.2, size=n_motes).astype(np.float32)
        self.mote_phase = self.rng.uniform(0.0, 6.28, size=n_motes).astype(np.float32)

    def _draw_night_window(
        self, img: np.ndarray, t: float, room_exp: float, lights_on: float, flash: float
    ) -> int:
        wh = WIN_Y1 - WIN_Y0
        ww = WIN_X1 - WIN_X0
        win = self.win_sky_base.copy()

        tw = 0.55 + 0.45 * np.sin(t * self.out_star_speed + self.out_star_phase)
        for sx, sy, b in zip(self.out_star_x, self.out_star_y, tw):
            win[sy, sx] += np.array([0.80, 0.86, 1.12], dtype=np.float32) * (0.62 * b)

        b_col = np.array([0.07, 0.08, 0.16], dtype=np.float32)
        win[self.out_buildings] = win[self.out_buildings] * 0.20 + b_col * 0.80
        roof_col = np.array([0.48, 0.56, 0.74], dtype=np.float32)
        win[self.out_snow_roofs] = win[self.out_snow_roofs] * 0.30 + roof_col * 0.70

        for wx, wy, ph in self.out_windows:
            glow = (0.48 + 0.32 * math.sin(t * 0.9 + ph)) * (0.68 + 0.45 * lights_on)
            win[wy, wx] = np.maximum(win[wy, wx], np.array([1.05, 0.78, 0.44], dtype=np.float32) * glow)

        active_snow = 0
        snow_stride = 2 if lights_on < 0.05 else 1
        for idx in range(0, len(self.snow_x), snow_stride):
            sx0 = self.snow_x[idx]
            sy0 = self.snow_y[idx]
            vy = self.snow_vy[idx]
            ph = self.snow_phase[idx]
            br = self.snow_bright[idx]

            y_abs = WIN_Y0 + (sy0 - WIN_Y0 + t * vy) % float(wh)
            x_abs = WIN_X0 + (sx0 - WIN_X0 + math.sin(t * 1.2 + ph) * 3.2 + t * 1.4) % float(ww)
            ix = int(x_abs - WIN_X0)
            iy = int(y_abs - WIN_Y0)
            if 0 <= ix < ww and 0 <= iy < wh:
                active_snow += 1
                s_col = (
                    np.array([0.82, 0.90, 1.08], dtype=np.float32) * (1.0 - 0.30 * lights_on)
                    + np.array([1.10, 1.02, 0.94], dtype=np.float32) * (0.30 * lights_on)
                )
                win[iy, ix] = np.maximum(win[iy, ix], s_col * br)

        if lights_on > 0.01:
            wy, wx = np.mgrid[0:wh, 0:ww].astype(np.float32)
            refl = np.exp(-(((wx - 50.0) / 24.0) ** 2 + ((wy - 52.0) / 36.0) ** 2))
            win += np.array([0.24, 0.12, 0.06], dtype=np.float32) * (refl * (0.45 * lights_on + 0.35 * flash))[..., None]

        for fx, fy in ((0, 0), (1, 0), (0, 1), (ww - 1, 0), (ww - 2, 0), (ww - 1, 1), (0, wh - 1), (ww - 1, wh - 1)):
            win[fy, fx] += np.array([0.20, 0.26, 0.36], dtype=np.float32)

        img[WIN_Y0:WIN_Y1, WIN_X0:WIN_X1] = win
        return active_snow

    def ignite_highlight(self, t: float) -> tuple[float, float, float, float, float]:
        """노래 하이라이트(drop_t) 기준 점등·노출·플래시·순차점등 파동 계수 계산."""
        dt = t - self.drop_t

        star_ignite = float(smoothstep(self.drop_t - 0.90, self.drop_t - 0.58, t))
        cascade = float(np.clip((t - (self.drop_t - 0.80)) / 0.80, 0.0, 1.0))

        if dt < 0.0:
            lights_on = 0.0
            flash = 0.0
            room_exp = 0.14 + 0.08 * star_ignite
        else:
            lights_on = float(smoothstep(0.0, 0.16, dt))
            flash = 0.92 * math.exp(-dt / 0.30)
            room_exp = 0.22 + 0.78 * float(smoothstep(0.0, 0.24, dt)) + 0.26 * flash

        return room_exp, lights_on, star_ignite, cascade, flash

    def render(self, t: float) -> tuple[np.ndarray, dict[str, float | int]]:
        room_exp, lights_on, star_ignite, cascade, flash = self.ignite_highlight(t)
        img = np.zeros((PH, PW, 3), dtype=np.float32)

        self._draw_room_backdrop(img, room_exp, lights_on, flash)
        snow_count = self._draw_night_window(img, t, room_exp, lights_on, flash)
        self._draw_window_frame_and_sill(img, room_exp, lights_on, flash)
        self._draw_window_garland(img, t, lights_on, flash)
        self._draw_cat_and_cocoa(img, t, room_exp, lights_on, flash)
        lit_bulbs = self._draw_christmas_tree(img, t, room_exp, lights_on, star_ignite, cascade, flash)
        self._draw_gifts(img, room_exp, lights_on, flash)
        self._draw_warm_sparkles(img, t, lights_on, flash)

        vx = (self.xx - PW * 0.5) / (PW * 0.5)
        vy = (self.yy - PH * 0.5) / (PH * 0.5)
        vig_strength = 0.38 - 0.20 * lights_on
        vig = 1.0 - vig_strength * np.clip(vx * vx * 0.85 + vy * vy * 0.75 - 0.32, 0.0, 1.0)
        img *= vig[..., None]

        stats = {
            "exposure": room_exp,
            "lights_on": 1 if lights_on > 0.05 else 0,
            "bulbs": lit_bulbs,
            "snow": snow_count,
            "drop_t": self.drop_t,
        }
        return img, stats

    def _draw_room_backdrop(
        self, img: np.ndarray, room_exp: float, lights_on: float, flash: float
    ) -> None:
        cold_wall = np.array([0.04, 0.05, 0.11], dtype=np.float32)
        warm_wall = np.array([0.23, 0.13, 0.16], dtype=np.float32)
        wall_col = cold_wall * (1.0 - lights_on) + warm_wall * lights_on
        wall = np.broadcast_to(wall_col, (PH, PW, 3)).copy()
        wall *= (1.0 - 0.10 * self.wall_stripe[..., None])

        moon_d2 = ((self.xx - 40.0) / 52.0) ** 2 + ((self.yy - 64.0) / 56.0) ** 2
        wall += np.array([0.07, 0.10, 0.20], dtype=np.float32) * np.exp(-moon_d2)[..., None]

        tree_d2 = ((self.xx - TREE_CX) / 48.0) ** 2 + ((self.yy - 76.0) / 62.0) ** 2
        warm_pool = np.exp(-tree_d2) * (0.50 * lights_on + 0.48 * flash)
        wall += np.array([0.96, 0.52, 0.24], dtype=np.float32) * warm_pool[..., None]

        garland_d2 = ((self.xx - 40.0) / 38.0) ** 2 + ((self.yy - 22.0) / 20.0) ** 2
        wall += np.array([0.68, 0.40, 0.18], dtype=np.float32) * (np.exp(-garland_d2) * 0.38 * lights_on)[..., None]

        img[:] = wall

        bb_col = (
            np.array([0.04, 0.04, 0.09], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.16, 0.10, 0.12], dtype=np.float32) * lights_on
        )
        img[self.baseboard_mask] = bb_col

        floor_depth = np.clip((self.yy - self.floor_y) / float(PH - self.floor_y), 0.0, 1.0)
        plank = ((self.yy.astype(np.int32) % 4) == 0).astype(np.float32)
        f_cold = np.array([0.03, 0.04, 0.08], dtype=np.float32)
        f_warm = np.array([0.19, 0.11, 0.12], dtype=np.float32)
        floor_col = (f_cold * (1.0 - lights_on) + f_warm * lights_on) * (1.0 - 0.28 * floor_depth[..., None])
        floor_col *= (1.0 - 0.12 * plank[..., None])

        f_glow_d2 = ((self.xx - TREE_CX) / 34.0) ** 2 + ((self.yy - 140.0) / 16.0) ** 2
        floor_col += np.array([0.82, 0.44, 0.20], dtype=np.float32) * (np.exp(-f_glow_d2) * (0.44 * lights_on + 0.40 * flash))[..., None]
        img[self.floor_mask] = floor_col[self.floor_mask]

        # 트리 아래 버건디-크림 직조 러그
        rug_vis = 0.14 + 0.86 * lights_on + 0.16 * flash
        rug_base = np.array([0.46, 0.15, 0.20], dtype=np.float32) * rug_vis
        rug_trim = np.array([0.86, 0.72, 0.54], dtype=np.float32) * rug_vis
        img[self.rug_mask] = img[self.rug_mask] * 0.22 + rug_base * 0.78
        img[self.rug_border] = img[self.rug_border] * 0.20 + rug_trim * 0.80

    def _draw_window_frame_and_sill(
        self, img: np.ndarray, room_exp: float, lights_on: float, flash: float
    ) -> None:
        frame_cold = np.array([0.06, 0.07, 0.14], dtype=np.float32)
        frame_warm = np.array([0.27, 0.15, 0.14], dtype=np.float32)
        frame_col = frame_cold * (1.0 - lights_on) + frame_warm * lights_on

        right_catch = smoothstep(float(WIN_X0), float(WIN_X1 + 4), self.xx)
        f_lit = frame_col + np.array([0.38, 0.20, 0.10], dtype=np.float32) * (right_catch * (0.58 * lights_on + 0.45 * flash))[..., None]
        img[self.window_frame] = f_lit[self.window_frame]

        sill_cold = np.array([0.08, 0.09, 0.17], dtype=np.float32)
        sill_warm = np.array([0.33, 0.19, 0.16], dtype=np.float32)
        sill_col = sill_cold * (1.0 - lights_on) + sill_warm * lights_on
        sill_lit = sill_col + np.array([0.44, 0.24, 0.12], dtype=np.float32) * (right_catch * (0.62 * lights_on + 0.42 * flash))[..., None]
        img[self.sill_mask] = sill_lit[self.sill_mask]

        top_rim = (
            np.array([0.22, 0.28, 0.46], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.78, 0.50, 0.28], dtype=np.float32) * lights_on
        )
        img[self.sill_top] = img[self.sill_top] * 0.45 + top_rim * 0.55

    def _draw_window_garland(
        self, img: np.ndarray, t: float, lights_on: float, flash: float
    ) -> None:
        wire_col = np.array([0.08, 0.07, 0.12], dtype=np.float32)
        for i in range(len(self.win_bulbs) - 1):
            x0, y0, _ = self.win_bulbs[i]
            x1, y1, _ = self.win_bulbs[i + 1]
            steps = max(2, abs(x1 - x0))
            for s in range(steps + 1):
                u = s / float(steps)
                px = int(round(x0 + (x1 - x0) * u))
                py = int(round(y0 + (y1 - y0) * u))
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = wire_col

        if lights_on < 0.02:
            return

        for bx, by, ph in self.win_bulbs:
            tw = 0.82 + 0.18 * math.sin(t * 2.4 + ph)
            pwr = lights_on * tw + 0.55 * flash
            img[by, bx] = np.array([1.38, 1.08, 0.58], dtype=np.float32) * min(1.50, pwr)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                px, py = bx + dx, by + dy
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] += np.array([0.52, 0.30, 0.12], dtype=np.float32) * (0.72 * pwr)

    def _draw_cat_and_cocoa(
        self, img: np.ndarray, t: float, room_exp: float, lights_on: float, flash: float
    ) -> None:
        cat_x0, cat_y0 = 22, 91
        perk = self.drop_t <= t < self.drop_t + 0.55
        blink = ((t + 0.7) % 4.3) < 0.16

        c_outline = (
            np.array([0.05, 0.06, 0.12], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.18, 0.10, 0.12], dtype=np.float32) * lights_on
        )
        c_body = (
            np.array([0.11, 0.13, 0.22], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.74, 0.40, 0.22], dtype=np.float32) * lights_on
        )
        c_stripe = (
            np.array([0.08, 0.10, 0.17], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.52, 0.25, 0.14], dtype=np.float32) * lights_on
        )
        c_belly = (
            np.array([0.16, 0.19, 0.30], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.94, 0.80, 0.64], dtype=np.float32) * lights_on
        )
        c_scarf = (
            np.array([0.14, 0.08, 0.14], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.88, 0.20, 0.26], dtype=np.float32) * lights_on
        )
        c_bell = (
            np.array([0.24, 0.22, 0.26], dtype=np.float32) * (1.0 - lights_on)
            + np.array([1.28, 0.96, 0.42], dtype=np.float32) * lights_on
        )
        c_nose = (
            np.array([0.20, 0.16, 0.24], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.92, 0.46, 0.50], dtype=np.float32) * lights_on
        )

        # 풍성한 J자 곡선 꼬리 (밑동 2px -> 끝 1px, 창턱 아래로 살랑살랑)
        tail_speed = 1.5 if lights_on < 0.1 else 2.8
        sway = math.sin(t * tail_speed) * 2.4
        tbx, tby = cat_x0 + 2, cat_y0 + 14
        for s in range(13):
            u = s / 12.0
            tx = int(round(tbx - 2.6 * math.sin(u * 2.5) + sway * (u * u)))
            ty = int(round(tby + u * 9.5))
            col = c_body if s < 10 else c_belly
            if 0 <= tx < PW and 0 <= ty < PH:
                img[ty, tx] = col
                if s < 8 and tx + 1 < PW:
                    img[ty, tx + 1] = c_stripe if s % 3 == 0 else col

        # 고양이 본체 스프라이트
        for ry, row in enumerate(CAT_BODY_SPRITE):
            py = cat_y0 + ry
            for rx, ch in enumerate(row):
                if ch == ".":
                    continue
                px = cat_x0 + rx
                if not (0 <= px < PW and 0 <= py < PH):
                    continue
                if ch == "O":
                    col = c_outline.copy()
                elif ch == "B":
                    col = c_body.copy()
                elif ch == "D":
                    col = c_stripe.copy()
                elif ch == "L":
                    col = c_belly.copy()
                elif ch == "S":
                    col = c_scarf.copy()
                elif ch == "G":
                    col = c_bell.copy()
                elif ch == "P":
                    col = c_nose.copy()
                else:
                    col = c_body.copy()

                if rx >= 11 and lights_on > 0.05 and ch in ("B", "L", "S"):
                    col += np.array([0.26, 0.14, 0.06], dtype=np.float32) * (lights_on + 0.5 * flash)
                elif rx <= 3 and lights_on < 0.6 and ch in ("B", "L"):
                    col += np.array([0.14, 0.18, 0.30], dtype=np.float32) * (1.0 - lights_on)
                img[py, px] = col

        # 드롭 직후 귀 끝이 1px 쫑긋! (틈 없이 자연스럽게 연장)
        if perk:
            for ex, ey in CAT_EAR_PERK_TIPS:
                px, py = cat_x0 + ex, cat_y0 + ey
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = c_outline

        # 선명하고 반짝이는 고양이 눈 (드롭 전 은은한 야광눈 -> 드롭 후 짙은 눈동자 + 별빛 캐치라이트!)
        if blink:
            for ex, ey in CAT_EYE_BLINK:
                img[cat_y0 + ey, cat_x0 + ex] = c_outline
        elif lights_on < 0.15:
            for ex, ey in CAT_EYE_SHINE:
                img[cat_y0 + ey + 1, cat_x0 + ex] = np.array([0.64, 0.78, 0.52], dtype=np.float32)
        else:
            for ex, ey in CAT_EYE_DARK:
                img[cat_y0 + ey, cat_x0 + ex] = np.array([0.12, 0.07, 0.10], dtype=np.float32)
            for ex, ey in CAT_EYE_SHINE:
                img[cat_y0 + ey, cat_x0 + ex] = np.array([1.18, 1.06, 0.88], dtype=np.float32)

        # 2) 김이 모락모락 나는 코코아 머그컵
        mx0, my0 = 54, 100
        mug_col = (
            np.array([0.13, 0.09, 0.16], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.78, 0.22, 0.28], dtype=np.float32) * lights_on
        )
        mug_hl = (
            np.array([0.22, 0.18, 0.28], dtype=np.float32) * (1.0 - lights_on)
            + np.array([1.08, 0.54, 0.40], dtype=np.float32) * lights_on
        )
        cream_col = (
            np.array([0.22, 0.24, 0.36], dtype=np.float32) * (1.0 - lights_on)
            + np.array([1.06, 0.92, 0.76], dtype=np.float32) * lights_on
        )

        img[my0 + 1 : my0 + 9, mx0 : mx0 + 8] = mug_col
        img[my0 + 2 : my0 + 8, mx0 + 6 : mx0 + 8] = mug_hl
        img[my0, mx0 + 1 : mx0 + 7] = cream_col
        img[my0 + 2, mx0 + 8 : mx0 + 10] = mug_hl
        img[my0 + 3 : my0 + 6, mx0 + 10] = mug_hl
        img[my0 + 6, mx0 + 8 : mx0 + 10] = mug_hl
        img[my0 + 4, mx0 + 3] = cream_col
        img[my0 + 4, mx0 + 4] = cream_col
        img[my0 + 5, mx0 + 3] = cream_col

        steam_col = (
            np.array([0.36, 0.44, 0.62], dtype=np.float32) * (1.0 - lights_on)
            + np.array([1.02, 0.88, 0.74], dtype=np.float32) * lights_on
        )
        for sx_off, ph in ((2, 0.0), (5, 2.2)):
            for k in range(1, 10):
                rise = (k + t * 3.0) % 10.0
                fade = math.sin(np.clip(rise / 10.0, 0.0, 1.0) * math.pi) * (0.35 + 0.35 * lights_on)
                px = int(round(mx0 + sx_off + math.sin(rise * 0.75 + t * 2.1 + ph) * 1.1))
                py = int(round(my0 - 1 - rise))
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = img[py, px] * (1.0 - fade * 0.65) + steam_col * fade

    def _draw_christmas_tree(
        self,
        img: np.ndarray,
        t: float,
        room_exp: float,
        lights_on: float,
        star_ignite: float,
        cascade: float,
        flash: float,
    ) -> int:
        trunk_col = (
            np.array([0.05, 0.04, 0.08], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.28, 0.16, 0.12], dtype=np.float32) * lights_on
        )
        pot_col = (
            np.array([0.07, 0.05, 0.10], dtype=np.float32) * (1.0 - lights_on)
            + np.array([0.52, 0.16, 0.22], dtype=np.float32) * lights_on
        )
        img[self.trunk_mask] = trunk_col
        img[self.pot_mask] = pot_col

        # 트리 잎 본체: 짙은 블루-그린 실루엣 -> 풍성한 층간 음영 + 웜 골드 내부 산란광
        pine_dark_cold = np.array([0.03, 0.06, 0.11], dtype=np.float32)
        pine_rim_cold = np.array([0.11, 0.18, 0.28], dtype=np.float32)
        pine_dark_warm = np.array([0.06, 0.19, 0.15], dtype=np.float32)
        pine_lit_warm = np.array([0.18, 0.44, 0.27], dtype=np.float32)

        cold_leaf = (
            pine_dark_cold * (0.45 + 0.55 * self.tree_shade[..., None])
            + pine_rim_cold * ((1.0 - self.tree_shade) * 0.52)[..., None]
        )
        warm_leaf = (
            pine_dark_warm * (1.0 - self.tree_tier_hl[..., None] * 0.76)
            + pine_lit_warm * (self.tree_tier_hl[..., None] * 0.76)
        )
        warm_leaf *= (1.0 - self.tree_tier_shadow[..., None])
        warm_leaf += np.array([0.28, 0.19, 0.06], dtype=np.float32) * (self.tree_depth * (0.68 * lights_on + 0.62 * flash))[..., None]

        leaf_col = cold_leaf * (1.0 - lights_on) + warm_leaf * lights_on
        img[self.tree_mask] = leaf_col[self.tree_mask]

        # 황금 틴셀 리본 (드롭 이후 전구와 어우러져 은은히 반짝임)
        if lights_on > 0.02:
            t_mask = self.tree_tinsel > 0.01
            img[t_mask] += np.array([0.46, 0.30, 0.12], dtype=np.float32) * (self.tree_tinsel[t_mask] * (0.65 * lights_on + 0.45 * flash))[:, None]

        lit_count = 0
        bulb_colors = (
            np.array([1.40, 1.12, 0.56], dtype=np.float32),   # 웜 골드
            np.array([1.36, 1.24, 0.92], dtype=np.float32),   # 샴페인 화이트
            np.array([1.38, 0.86, 0.44], dtype=np.float32),   # 소프트 앰버
        )

        # 1) 꼬마전구 가랜드: 드롭 직전(cascade 0->1) 위에서 아래로 촤르륵 순차 점등 -> 드롭에 만개!
        for bx, by, ny, ph, c_idx in self.fairy_bulbs:
            seq_on = 0.0
            if cascade > 0.01 and lights_on < 0.8:
                # 파동이 지나간 상단 전구들이 차례대로 켜지며 리듬감 극대화
                seq_on = float(smoothstep(ny - 0.04, ny + 0.10, cascade)) * 0.88
            twinkle = 0.74 + 0.26 * math.sin(t * 3.5 + ph)
            pwr = max(seq_on, lights_on * twinkle + 0.55 * flash)
            if pwr > 0.06:
                lit_count += 1
                col = bulb_colors[c_idx] * min(1.55, pwr)
                img[by, bx] = np.maximum(img[by, bx], col)
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    px, py = bx + dx, by + dy
                    if 0 <= px < PW and 0 <= py < PH and self.tree_mask[py, px]:
                        img[py, px] += np.array([0.38, 0.23, 0.08], dtype=np.float32) * (0.52 * pwr)

        # 2) 글로시 유리 오너먼트 (보석 바디 + 1px 밝은 하이라이트 스페큘러)
        for ox, oy, rgb, ny, ph in self.ornaments:
            if lights_on < 0.02:
                img[oy, ox] = img[oy, ox] * 0.65 + np.array(rgb, dtype=np.float32) * 0.08
                continue
            lit_count += 1
            pulse = 0.82 + 0.18 * math.sin(t * 2.5 + ph)
            pwr = lights_on * pulse + 0.50 * flash
            c_arr = np.array(rgb, dtype=np.float32) * min(1.38, pwr)
            spec = np.minimum(1.50, c_arr * 0.90 + np.array([0.55, 0.52, 0.48], dtype=np.float32))
            img[oy, ox] = np.maximum(img[oy, ox], spec)
            for dx, dy, mult in ((1, 0, 0.86), (0, 1, 0.84), (1, 1, 0.58)):
                px, py = ox + dx, oy + dy
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = np.maximum(img[py, px], c_arr * mult)

        # 3) 트리 꼭대기 별 (드롭 0.9초 전 점화 -> 드롭 순간 십자 광선 & 황금빛 폭발!)
        sx, sy = self.star_pos
        star_pwr = star_ignite * (0.95 + 0.12 * math.sin(t * 4.0)) + 0.55 * lights_on + 0.88 * flash
        if star_pwr < 0.05:
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                img[sy + dy, sx + dx] = np.array([0.20, 0.22, 0.32], dtype=np.float32)
        else:
            lit_count += 1
            star_core = np.array([1.45, 1.28, 0.84], dtype=np.float32) * min(1.60, star_pwr)
            star_arm = np.array([1.36, 1.00, 0.48], dtype=np.float32) * min(1.46, star_pwr)
            img[sy, sx] = star_core
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                img[sy + dy, sx + dx] = np.maximum(img[sy + dy, sx + dx], star_arm)
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                px, py = sx + dx, sy + dy
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = np.maximum(img[py, px], star_arm * (0.58 + 0.28 * lights_on))
            sd2 = (self.xx - sx) ** 2 + (self.yy - sy) ** 2
            halo = np.exp(-sd2 / (22.0 + 40.0 * lights_on)) * (0.36 * star_ignite + 0.34 * lights_on + 0.68 * flash)
            img += np.array([1.18, 0.84, 0.36], dtype=np.float32) * halo[..., None]

        return lit_count

    def _draw_gifts(
        self, img: np.ndarray, room_exp: float, lights_on: float, flash: float
    ) -> None:
        vis = 0.13 + 0.87 * lights_on + 0.22 * flash
        for gx, gy, gw, gh, b_rgb, r_rgb in self.gifts:
            b_col = np.array(b_rgb, dtype=np.float32) * vis
            r_col = np.array(r_rgb, dtype=np.float32) * min(1.32, vis * 1.12)
            x1, y1 = min(PW, gx + gw), min(PH, gy + gh)
            img[gy:y1, gx:x1] = b_col
            img[gy, gx:x1] = np.minimum(1.3, b_col * 1.28)
            mid_x = gx + gw // 2
            mid_y = gy + gh // 2
            img[gy:y1, mid_x] = r_col
            img[mid_y, gx:x1] = r_col
            if gy - 1 >= 0:
                for ox in (-1, 1):
                    if 0 <= mid_x + ox < PW:
                        img[gy - 1, mid_x + ox] = r_col

    def _draw_warm_sparkles(
        self, img: np.ndarray, t: float, lights_on: float, flash: float
    ) -> None:
        if lights_on < 0.05:
            return
        for mx0, my0, vy, ph in zip(self.mote_x, self.mote_y, self.mote_vy, self.mote_phase):
            y = 12.0 + (my0 - t * vy - 12.0) % (PH - 20.0)
            x = (mx0 + math.sin(t * 0.9 + ph) * 3.8 + t * 0.5) % PW
            tw = (0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 2.8 + ph))) * (0.60 * lights_on + 0.45 * flash)
            ix, iy = int(x), int(y)
            if 0 <= ix < PW and 0 <= iy < PH:
                img[iy, ix] += np.array([1.24, 0.96, 0.58], dtype=np.float32) * tw


# ---------------------------------------------------------------------------
# 실시간 코드 타이핑 엔진 (초반 밀도 확보 + 드롭 시점에 ignite_highlight() 정확 동기화)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(
    r"(?P<kw>\b(?:def|class|return|for|in|if|elif|else|import|from|as|with|True|False|None|and|or|not|while|continue)\b)"
    r"|(?P<mod>\b(?:self|np|math)\b)"
    r"|(?P<num>\b\d+(?:\.\d+)?\b)"
    r"|(?P<str>\"[^\"]*\"|'[^']*')"
    r"|(?P<func>\b[A-Za-z_]\w*(?=\s*\())"
    r"|(?P<op>[+\-*/=<>!:,\[\](){}.]+)"
    r"|(?P<ident>\b[A-Za-z_]\w*\b)"
    r"|(?P<ws>\s+)"
)

TOKEN_COLORS = {
    "kw": (196, 150, 224),
    "mod": (146, 180, 226),
    "num": (244, 198, 128),
    "str": (236, 174, 146),
    "func": (238, 162, 136),
    "op": (144, 126, 162),
    "ident": (210, 202, 222),
    "ws": (210, 202, 222),
}


class LiveCodeTyper:
    """주석을 제거한 순수 파이썬 코드를 드롭 타이밍에 맞춰 실시간 타이핑 출력."""

    def __init__(self, drop_t: float = 5.0, max_chars: int = 82) -> None:
        self.drop_t = drop_t
        self.max_chars = max_chars
        self.lines = self._extract_clean_code()
        self.line_events = self._build_typing_timeline(self.lines)
        self.total_duration = self.line_events[-1][1] if self.line_events else 1.0

    def _strip_comments_from_source(self, source: str) -> list[str]:
        cleaned = list(source.splitlines())
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
            for tok in tokens:
                if tok.type == tokenize.COMMENT:
                    row = tok.start[0] - 1
                    col = tok.start[1]
                    if 0 <= row < len(cleaned):
                        cleaned[row] = cleaned[row][:col].rstrip()
        except tokenize.TokenError:
            cleaned = [ln.split("#", 1)[0].rstrip() for ln in cleaned]

        result: list[str] = []
        in_doc = False
        for ln in cleaned:
            s = ln.strip()
            if s.startswith('"""') or s.startswith("'''"):
                delim = s[:3]
                if s.count(delim) >= 2 and len(s) > 3:
                    continue
                in_doc = not in_doc
                continue
            if in_doc:
                continue
            if not s:
                if result and result[-1] != "":
                    result.append("")
                continue
            result.append(ln.rstrip())
        return result

    def _extract_clean_code(self) -> list[str]:
        try:
            src = Path(__file__).read_text(encoding="utf-8")
        except OSError:
            return ["def ignite_highlight(t):", "    return True"]

        all_lines = self._strip_comments_from_source(src)
        # 초반 밤 창가 코드가 풍성하게 타이핑되다가, 정확히 드롭 시점에 ignite_highlight() 실행!
        target_funcs = (
            "_draw_night_window",
            "ignite_highlight",
            "_draw_christmas_tree",
            "_draw_cat_and_cocoa",
        )

        selected: list[str] = []
        for fn in target_funcs:
            header = f"    def {fn}("
            start = next((i for i, ln in enumerate(all_lines) if ln.startswith(header)), -1)
            if start < 0:
                continue
            end = start + 1
            while end < len(all_lines):
                if all_lines[end].startswith("    def ") or all_lines[end].startswith("class "):
                    break
                end += 1
            for ln in all_lines[start:end]:
                dedented = ln[4:] if ln.startswith("    ") else ln
                if len(dedented) <= self.max_chars:
                    selected.append(dedented)
                else:
                    indent_len = len(dedented) - len(dedented.lstrip(" "))
                    cont_indent = " " * (indent_len + 4)
                    rem = dedented
                    first = True
                    while len(rem) > self.max_chars:
                        limit = self.max_chars if first else (self.max_chars - len(cont_indent))
                        cut = max(rem.rfind(", ", 0, limit), rem.rfind(" + ", 0, limit), rem.rfind(" * ", 0, limit))
                        if cut <= indent_len + 6:
                            cut = rem.rfind(" ", 0, limit)
                        if cut <= indent_len + 4:
                            cut = limit
                        head = rem[: cut + (1 if rem[cut : cut + 1] == "," else 0)].rstrip()
                        selected.append(head if first else cont_indent + head.lstrip())
                        rem = rem[cut + (1 if rem[cut : cut + 1] == "," else 0) :].lstrip()
                        first = False
                    if rem:
                        selected.append(rem if first else cont_indent + rem)
            if selected and selected[-1] != "":
                selected.append("")

        return selected if selected else all_lines[:80]

    def _build_typing_timeline(self, lines: list[str]) -> list[tuple[float, float, int, list[float]]]:
        """초반부터 풍성하게 타이핑되면서 정확히 drop_t에 `flash = 0.92` 줄이 찍히도록 속도 보정."""
        events: list[tuple[float, float, int, list[float]]] = []
        cur_t = 0.08

        trigger_idx = next((i for i, ln in enumerate(lines) if "flash = 0.92" in ln), 18)

        raw_steps: list[list[float]] = []
        for idx, line in enumerate(lines):
            if not line.strip():
                raw_steps.append([0.04])
                continue
            indent = len(line) - len(line.lstrip(" "))
            steps: list[float] = []
            for ci in range(indent, len(line)):
                ch = line[ci]
                if ch == " ":
                    step = 0.0040
                elif ch in "()[]{},.:":
                    step = 0.0076
                else:
                    jitter = ((idx * 17 + ci * 31) % 7) * 0.0008
                    step = 0.0062 + jitter
                steps.append(step)
            steps.append(0.025)
            raw_steps.append(steps)

        pre_sum = sum(sum(st) for st in raw_steps[: trigger_idx + 1])
        pre_scale = max(0.18, min(1.8, (self.drop_t - 0.12) / max(0.5, pre_sum)))

        for idx, line in enumerate(lines):
            scale = pre_scale if idx <= trigger_idx else 0.90
            start_t = cur_t
            if not line.strip():
                cur_t += raw_steps[idx][0] * scale
                events.append((start_t, cur_t, 0, []))
                continue

            indent = len(line) - len(line.lstrip(" "))
            char_times: list[float] = [start_t] * indent
            for st in raw_steps[idx][:-1]:
                cur_t += st * scale
                char_times.append(cur_t)
            cur_t += raw_steps[idx][-1] * scale
            events.append((start_t, cur_t, indent, char_times))

        return events

    def get_typed_state(self, t: float) -> tuple[list[tuple[int, str]], int, float]:
        loop_t = t % max(1.0, self.total_duration)
        typed_lines: list[tuple[int, str]] = []
        active_idx = 0

        for idx, (start_t, end_t, indent, char_times) in enumerate(self.line_events):
            if loop_t < start_t:
                break
            line = self.lines[idx]
            if loop_t >= end_t or not char_times:
                typed_lines.append((idx + 1, line))
                active_idx = idx
            else:
                count = indent
                for ct in char_times[indent:]:
                    if loop_t >= ct:
                        count += 1
                    else:
                        break
                typed_lines.append((idx + 1, line[:count]))
                active_idx = idx
                break

        start_t, end_t, _, _ = self.line_events[active_idx]
        line_prog = float(np.clip((loop_t - start_t) / max(0.01, end_t - start_t), 0.0, 1.0))
        smooth_cursor_row = active_idx + line_prog
        return typed_lines, active_idx, smooth_cursor_row


class ChristmasDotApp:
    def __init__(
        self,
        drop_t: float = 5.0,
        show_code: bool = True,
        reels_hd: bool = False,
    ) -> None:
        pygame.init()
        self.drop_t = drop_t
        self.show_code = show_code
        self.reels_hd = reels_hd
        self.scene = ChristmasRevealScene(drop_t=drop_t)

        self.cell = 8 if reels_hd else 3
        self.art_w = PW * self.cell
        self.art_h = PH * self.cell
        self.bar_h = 48 if reels_hd else 18
        self.code_h = self.art_h // 2

        self.dot_mask = self._build_dot_mask(self.cell)
        self.max_chars = 82
        self.typer = LiveCodeTyper(drop_t=drop_t, max_chars=self.max_chars)

        if reels_hd:
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 20)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 18)
            self.line_h = 28
            self.fade_h = 30
            self.num_x = 18
            self.code_x = 72
        else:
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 9)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 8)
            self.line_h = 12
            self.fade_h = 14
            self.num_x = 6
            self.code_x = 28

    def _load_font(self, names: tuple[str, ...], size: int) -> pygame.font.Font:
        for name in names:
            path = pygame.font.match_font(name)
            if path:
                return pygame.font.Font(path, size)
        return pygame.font.SysFont("monospace", size)

    def _build_dot_mask(self, cell: int) -> pygame.Surface:
        if cell == 3:
            tile = np.array(
                [
                    [0.86, 0.98, 0.80],
                    [0.98, 1.00, 0.88],
                    [0.80, 0.88, 0.68],
                ],
                dtype=np.float32,
            )
        else:
            base_4 = np.array(
                [
                    [0.82, 0.96, 0.96, 0.78],
                    [0.96, 1.00, 1.00, 0.88],
                    [0.96, 1.00, 1.00, 0.88],
                    [0.78, 0.88, 0.88, 0.68],
                ],
                dtype=np.float32,
            )
            tile = np.repeat(np.repeat(base_4, 2, axis=0), 2, axis=1) if cell == 8 else base_4

        mask = np.tile(tile, (PH, PW))
        rgb = np.repeat((mask * 255.0).astype(np.uint8)[..., None], 3, axis=2)
        return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))

    def _blur_surface(self, surf: pygame.Surface, divisor: int, gain: float) -> pygame.Surface:
        w, h = surf.get_size()
        sw = max(2, w // divisor)
        sh = max(2, h // divisor)
        small = pygame.transform.smoothscale(surf, (sw, sh))
        blurred = pygame.transform.smoothscale(small, (w, h))
        if gain < 0.99:
            arr = pygame.surfarray.pixels3d(blurred)
            arr[:] = (arr.astype(np.float32) * gain).astype(np.uint8)
            del arr
        return blurred

    def render_art_surface(self, img_hdr: np.ndarray, lights_on: bool) -> pygame.Surface:
        levels = 28.0
        dithered = np.clip(img_hdr + self.scene.bayer * (0.85 / levels), 0.0, 1.0)
        quant = np.round(dithered * levels) / levels
        pix_u8 = (quant * 255.0).astype(np.uint8)

        small_surf = pygame.surfarray.make_surface(np.transpose(pix_u8, (1, 0, 2)))
        art_surf = pygame.transform.scale(small_surf, (self.art_w, self.art_h))
        art_surf.blit(self.dot_mask, (0, 0), special_flags=pygame.BLEND_MULT)

        thresh = 0.56 if lights_on else 0.68
        shine = np.clip((img_hdr - thresh) * 1.18, 0.0, 1.0)
        shine_u8 = (shine * 255.0).astype(np.uint8)
        shine_small = pygame.surfarray.make_surface(np.transpose(shine_u8, (1, 0, 2)))
        shine_full = pygame.transform.smoothscale(shine_small, (self.art_w, self.art_h))

        scale_div = 2 if self.reels_hd else 1
        bloom_tight = self._blur_surface(shine_full, 4 * scale_div, gain=0.64 if lights_on else 0.48)
        bloom_wide = self._blur_surface(shine_full, 12 * scale_div, gain=0.50 if lights_on else 0.34)

        art_surf.blit(bloom_tight, (0, 0), special_flags=pygame.BLEND_ADD)
        art_surf.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_ADD)
        return art_surf

    def _blit_highlighted_code(self, target: pygame.Surface, text: str, x: int, y: int) -> int:
        cur_x = x
        pos = 0
        for m in TOKEN_RE.finditer(text):
            if m.start() > pos:
                seg = text[pos : m.start()]
                s = self.font_code.render(seg, True, (206, 198, 218))
                target.blit(s, (cur_x, y))
                cur_x += s.get_width()
            kind = m.lastgroup or "ident"
            tok_txt = m.group(0)
            col = TOKEN_COLORS.get(kind, (206, 198, 218))
            s = self.font_code.render(tok_txt, True, col)
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
            pos = m.end()
        if pos < len(text):
            s = self.font_code.render(text[pos:], True, (206, 198, 218))
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
        return cur_x

    def render_frame(self, t: float, paused: bool = False) -> pygame.Surface:
        img_hdr, stats = self.scene.render(t)
        is_lit = bool(stats["lights_on"])
        art_surf = self.render_art_surface(img_hdr, lights_on=is_lit)

        if not self.show_code:
            return art_surf

        total_h = self.art_h + self.bar_h + self.code_h
        frame = pygame.Surface((self.art_w, total_h))
        frame.fill((8, 7, 15))
        frame.blit(art_surf, (0, 0))

        bar_bg = (18, 13, 24) if is_lit else (10, 10, 20)
        border_top = (92, 62, 54) if is_lit else (38, 36, 62)
        pygame.draw.rect(frame, bar_bg, (0, self.art_h, self.art_w, self.bar_h))
        border_w = 2 if self.reels_hd else 1
        pygame.draw.line(frame, border_top, (0, self.art_h), (self.art_w, self.art_h), border_w)
        pygame.draw.line(
            frame,
            (30, 22, 42),
            (0, self.art_h + self.bar_h - border_w),
            (self.art_w, self.art_h + self.bar_h - border_w),
            border_w,
        )

        pad_x = 24 if self.reels_hd else 10
        pad_y = 13 if self.reels_hd else 4
        if is_lit:
            left_txt = f"winter window · lights ON ({int(stats['bulbs']):2d}) · snow {int(stats['snow']):2d}"
            left_col = (242, 194, 132)
        else:
            left_txt = f"winter night · lights OFF · exposure {float(stats['exposure']):.2f}"
            left_col = (148, 166, 208)
        right_txt = "paused" if paused else f"python · {FPS} fps"

        frame.blit(self.font_ui.render(left_txt, True, left_col), (pad_x, self.art_h + pad_y))
        r_surf = self.font_ui.render(right_txt, True, (150, 136, 174))
        frame.blit(r_surf, (self.art_w - r_surf.get_width() - pad_x, self.art_h + pad_y))

        code_area = pygame.Surface((self.art_w, self.code_h))
        code_area.fill((8, 7, 15))

        typed_lines, active_idx, smooth_cursor_row = self.typer.get_typed_state(t)
        anchor_row = (self.code_h * 0.72) / float(self.line_h)
        top_pad = 18 if self.reels_hd else 8
        scroll_rows = max(0.0, smooth_cursor_row - anchor_row)
        scroll_px = scroll_rows * self.line_h

        for row_idx, (ln_num, txt) in enumerate(typed_lines):
            y = int(round(top_pad + row_idx * self.line_h - scroll_px))
            if y < -self.line_h or y > self.code_h:
                continue

            is_active = row_idx == active_idx
            if is_active:
                hl_bg = (28, 20, 34) if is_lit else (16, 16, 32)
                pygame.draw.rect(code_area, hl_bg, (0, y - 2, self.art_w, self.line_h + 2))

            num_col = (176, 146, 168) if is_active else (74, 62, 92)
            ln_surf = self.font_code.render(f"{ln_num:3d}", True, num_col)
            code_area.blit(ln_surf, (self.num_x, y))

            end_x = self._blit_highlighted_code(code_area, txt, self.code_x, y)

            if is_active:
                cursor_alpha = 0.68 + 0.32 * math.sin(t * 10.0)
                cw = 11 if self.reels_hd else 5
                ch = self.line_h - (6 if self.reels_hd else 3)
                cur_col = (
                    int(248 * cursor_alpha),
                    int(196 * cursor_alpha),
                    int(128 * cursor_alpha),
                )
                pygame.draw.rect(code_area, cur_col, (end_x + (3 if self.reels_hd else 1), y + 2, cw, ch))

        for fy in range(self.fade_h):
            alpha = int(255 * (1.0 - fy / float(self.fade_h)))
            fade_row = pygame.Surface((self.art_w, 1), pygame.SRCALPHA)
            fade_row.fill((8, 7, 15, alpha))
            code_area.blit(fade_row, (0, fy))
            code_area.blit(fade_row, (0, self.code_h - 1 - fy))

        frame.blit(code_area, (0, self.art_h + self.bar_h))
        return frame

    def save_png(self, path: str | Path, t: float) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        surf = self.render_frame(t)
        pygame.image.save(surf, str(out))
        return out

    def export_gif(
        self,
        path: str | Path,
        seconds: float = 8.0,
        fps: int = 12,
        max_colors: int = 256,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_frames = max(1, int(round(seconds * fps)))
        frames: list[Image.Image] = []
        report_step = max(1, n_frames // 5)

        for i in range(n_frames):
            t = i / float(fps)
            surf = self.render_frame(t)
            img = Image.frombytes("RGB", surf.get_size(), pygame.image.tobytes(surf, "RGB"))
            quant = img.quantize(
                colors=max_colors,
                method=Image.Quantize.FASTOCTREE,
                dither=Image.Dither.NONE,
            )
            frames.append(quant)
            if (i + 1) % report_step == 0 or i + 1 == n_frames:
                pct = int(round((i + 1) * 100 / n_frames))
                print(f"  [GIF] {i + 1}/{n_frames} frames ({pct}%)", flush=True)

        frames[0].save(
            out,
            save_all=True,
            append_images=frames[1:],
            duration=max(20, int(round(1000.0 / float(fps)))),
            loop=0,
            optimize=True,
        )
        return out

    def export_mp4(
        self,
        path: str | Path,
        seconds: float = 16.0,
        fps: int = FPS,
        audio_path: str | Path | None = None,
        audio_start: float = 0.0,
    ) -> Path:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        first_surf = self.render_frame(0.0)
        w, h = first_surf.get_size()
        n_frames = max(1, int(round(seconds * fps)))
        report_step = max(1, n_frames // 5)

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", str(fps),
            "-i", "-",
        ]

        if audio_path is not None:
            audio_p = Path(audio_path)
            if not audio_p.exists():
                raise FileNotFoundError(f"오디오 파일을 찾을 수 없습니다: {audio_p}")
            fade_out_start = max(0.0, seconds - 1.8)
            cmd += [
                "-ss", f"{audio_start:.2f}",
                "-t", f"{seconds:.2f}",
                "-i", str(audio_p),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-af", f"afade=t=in:st=0:d=0.8,afade=t=out:st={fade_out_start:.2f}:d=1.8",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
            ]

        cmd += [
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out),
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        try:
            for i in range(n_frames):
                t = i / float(fps)
                surf = first_surf if i == 0 else self.render_frame(t)
                proc.stdin.write(pygame.image.tobytes(surf, "RGB"))
                if (i + 1) % report_step == 0 or i + 1 == n_frames:
                    pct = int(round((i + 1) * 100 / n_frames))
                    print(f"  [MP4] {i + 1}/{n_frames} frames ({pct}%)", flush=True)
            proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg 인코딩 오류 (code {ret}):\n{stderr_out[-800:]}")
        finally:
            if proc.poll() is None:
                proc.kill()

        return out

    def run_interactive(self) -> None:
        win_h = self.art_h + self.bar_h + self.code_h if self.show_code else self.art_h
        screen = pygame.display.set_mode((self.art_w, win_h))
        pygame.display.set_caption(f"Christmas Tree Beat-Drop Reveal (drop={self.drop_t:.1f}s)")
        clock = pygame.time.Clock()

        t = 0.0
        paused = False
        shot_idx = 1

        while True:
            dt = clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        pygame.quit()
                        return
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        t = 0.0
                    elif event.key == pygame.K_d:
                        t = max(0.0, self.drop_t - 1.5)
                    elif event.key == pygame.K_c:
                        self.show_code = not self.show_code
                        new_h = self.art_h + self.bar_h + self.code_h if self.show_code else self.art_h
                        screen = pygame.display.set_mode((self.art_w, new_h))
                    elif event.key == pygame.K_s:
                        out = Path(__file__).parent / "output" / f"christmas_{shot_idx:02d}.png"
                        self.save_png(out, t)
                        print(f"[PNG 저장 완료] {out}")
                        shot_idx += 1
                    elif event.key == pygame.K_m:
                        out = Path(__file__).parent / "output" / "christmas_window_reels_16s.mp4"
                        print(f"[1080x1920 16초 릴스 MP4 렌더링 중 (drop={self.drop_t:.1f}s)]")
                        hd_app = ChristmasDotApp(
                            drop_t=self.drop_t,
                            show_code=self.show_code,
                            reels_hd=True,
                        )
                        hd_app.export_mp4(out, seconds=16.0, fps=FPS)
                        print(f"[릴스 MP4 저장 완료] {out}")

            if not paused:
                t += dt

            frame = self.render_frame(t, paused=paused)
            screen.blit(frame, (0, 0))
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="눈 오는 겨울밤 창가 & 크리스마스 트리 점등 리빌 (2:1 릴스)")
    parser.add_argument("--drop", type=float, default=5.0, help="하이라이트 점등(비트 드롭) 시각(초, 기본 5.0초)")
    parser.add_argument("--preview", type=str, help="프리뷰 PNG 저장 경로")
    parser.add_argument("--gif", type=str, help="웹/블로그용 루프 GIF 저장 경로")
    parser.add_argument("--gif-fps", type=int, default=12, help="GIF 프레임레이트(기본 12fps)")
    parser.add_argument("--mp4", type=str, help="1080x1920 릴스 MP4 저장 경로")
    parser.add_argument("--audio", type=str, help="MP4에 합성할 로컬 오디오 파일")
    parser.add_argument("--audio-start", type=float, default=0.0, help="오디오 시작 지점(초)")
    parser.add_argument("--seconds", type=float, default=None, help="영상 길이(초, 기본 MP4 16초 / GIF 8초)")
    parser.add_argument("--time", type=float, default=9.5, help="프리뷰 시각(초)")
    parser.add_argument("--reels", action="store_true", help="1080x1920 Full HD 9:16 해상도로 렌더링")
    parser.add_argument("--art-only", action="store_true", help="하단 코드 패널 없이 아트만 출력")
    args = parser.parse_args()

    use_reels_hd = args.reels or bool(args.mp4)
    app = ChristmasDotApp(
        drop_t=args.drop,
        show_code=not args.art_only,
        reels_hd=use_reels_hd,
    )

    if args.preview:
        out = app.save_png(args.preview, t=args.time)
        print(f"Preview saved: {out}")
        pygame.quit()
        return

    if args.gif:
        gif_sec = args.seconds if args.seconds is not None else 8.0
        out = app.export_gif(args.gif, seconds=gif_sec, fps=max(1, args.gif_fps))
        print(f"GIF saved: {out}")
        pygame.quit()
        return

    if args.mp4:
        mp4_sec = args.seconds if args.seconds is not None else 16.0
        out = app.export_mp4(
            args.mp4,
            seconds=mp4_sec,
            fps=FPS,
            audio_path=args.audio,
            audio_start=args.audio_start,
        )
        print(f"MP4 saved: {out}")
        pygame.quit()
        return

    app.run_interactive()


if __name__ == "__main__":
    main()
