"""
hangang_sunset.py — 서울 한강 노을과 윤슬 (2:1 릴스 레이아웃 + 실시간 코드 타이핑)
  - --spot lotte   : 뚝섬한강공원 → 잠실 롯데월드타워 · 2호선 지하철 · 강변 벤치
  - --spot yeouido : 노들섬/이촌한강공원 → 여의도 63빌딩 · 파크원 · 국회의사당 · 한강철교 1호선

조작 키:
  [L]     장소 전환 (롯데월드타워 ↔ 여의도 63빌딩)
  [C]     하단 코드 패널 ON / OFF
  [W]     겨울 눈발(Winter Snow) 효과 ON / OFF
  [SPACE] 일시정지 / 재생
  [S]     현재 화면 PNG 저장
  [M]     현재 장소의 1080x1920 20초 릴스 MP4 내보내기
  [ESC]   종료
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
PW, PH = 135, 156          # 135*8 = 1080px, 156*8 = 1248px (2:1 릴스 비율)
FPS = 30

HORIZON = 76               # 수평선 Y 좌표 (하늘·강·벤치 모두 시원한 2:1 세로 구도)
DECK_Y = 72                # 한강 대교 상판 Y 좌표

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


class HangangSunsetScene:
    def __init__(self, spot: str = "lotte", winter_mode: bool = False) -> None:
        self.spot = spot
        self.winter_mode = winter_mode
        self.sun_x = 48.0 if spot == "lotte" else 52.0
        self.sun_y = 64.5 if spot == "lotte" else 65.0
        self.rng = np.random.default_rng(202612)

        self.yy, self.xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
        self.bayer = np.tile(BAYER_4, (PH // 4 + 1, PW // 4 + 1))[:PH, :PW, None]

        self._build_sky_base()
        self._build_clouds()
        self._build_stars()
        if spot == "lotte":
            self._build_jamsil_lotte_skyline()
            self._build_jamsil_bridge()
        else:
            self._build_yeouido_skyline()
            self._build_hangang_railway_bridge()
        self._build_traffic_and_birds()
        self._build_yunseul_seeds()
        self._build_embankment_and_bench()
        self._build_particles()

    def _build_sky_base(self) -> None:
        sky_stops = [
            (0.00, (0.06, 0.05, 0.17)),
            (0.24, (0.19, 0.11, 0.31)),
            (0.50, (0.48, 0.20, 0.38)),
            (0.73, (0.80, 0.39, 0.38)),
            (0.90, (0.96, 0.62, 0.38)),
            (1.00, (1.04, 0.78, 0.50)),
        ]
        v = np.clip(self.yy[:HORIZON] / float(HORIZON), 0.0, 1.0)
        sky = lerp_palette(sky_stops, v)

        dx = self.xx[:HORIZON] - self.sun_x
        dy = self.yy[:HORIZON] - self.sun_y
        dist2 = dx * dx + dy * dy
        dist = np.sqrt(dist2)

        sky += np.array([0.18, 0.08, 0.09], dtype=np.float32) * np.exp(-dist2 / 2600.0)[..., None]
        sky += np.array([0.30, 0.17, 0.09], dtype=np.float32) * np.exp(-dist2 / 420.0)[..., None]
        sky += np.array([0.34, 0.25, 0.13], dtype=np.float32) * np.exp(-dist2 / 72.0)[..., None]

        sun_disc = 1.0 - smoothstep(3.6, 5.1, dist)
        sun_core = 1.0 - smoothstep(0.0, 3.0, dist)
        sun_col = (
            np.array([1.06, 0.76, 0.44], dtype=np.float32) * sun_disc[..., None]
            + np.array([0.24, 0.28, 0.28], dtype=np.float32) * sun_core[..., None]
        )
        sky = sky * (1.0 - sun_disc[..., None] * 0.78) + sun_col

        mx, my = (116, 16) if self.spot == "lotte" else (114, 15)
        dm2 = (self.xx[:HORIZON] - mx) ** 2 + (self.yy[:HORIZON] - my) ** 2
        sky += np.array([0.42, 0.38, 0.56], dtype=np.float32) * (np.exp(-dm2 / 18.0) * 0.22)[..., None]
        crescent_pts = [
            (0, -2, 0.72),
            (1, -2, 0.92),
            (2, -1, 1.05),
            (2, 0, 1.12),
            (2, 1, 1.05),
            (1, 2, 0.92),
            (0, 2, 0.72),
            (1, -1, 0.55),
            (1, 1, 0.55),
        ]
        for ox, oy, br in crescent_pts:
            sky[my + oy, mx + ox] = np.maximum(
                sky[my + oy, mx + ox],
                np.array([1.04, 0.96, 0.88], dtype=np.float32) * br,
            )

        self.sky_base = sky

    def _build_stars(self) -> None:
        n = 20
        self.star_x = self.rng.integers(4, PW - 4, size=n)
        self.star_y = self.rng.integers(3, 25, size=n)
        self.star_phase = self.rng.uniform(0, 2 * np.pi, size=n).astype(np.float32)
        self.star_speed = self.rng.uniform(1.0, 2.5, size=n).astype(np.float32)
        self.star_bright = self.rng.uniform(0.38, 0.82, size=n).astype(np.float32)

    def _build_clouds(self) -> None:
        self.clouds = [
            (14.0, 19.0, 21.0, 2.9, 0.42),
            (54.0, 14.0, 24.0, 2.7, 0.34),
            (108.0, 27.0, 19.0, 2.8, 0.40),
            (28.0, 36.0, 25.0, 2.4, 0.55),
            (102.0, 41.0, 21.0, 2.2, 0.48),
            (126.0, 48.0, 18.0, 1.9, 0.60),
            (10.0, 49.0, 17.0, 1.9, 0.58),
        ]

    # ------------------------------------------------------------------
    # 장소 A: 뚝섬한강공원 → 잠실 롯데월드타워 + 2호선 한강 대교
    # ------------------------------------------------------------------
    def _build_jamsil_lotte_skyline(self) -> None:
        x = np.arange(PW, dtype=np.float32)
        ridge = (
            HORIZON - 4.5
            - 2.4 * np.exp(-((x - 16.0) / 22.0) ** 2)
            - 2.8 * np.exp(-((x - 118.0) / 24.0) ** 2)
            - 0.7 * np.sin(x * 0.08)
        )
        self.hill_mask = self.yy[:HORIZON] >= ridge[None, :]

        self.bg_buildings = np.zeros((HORIZON, PW), dtype=bool)
        self.bg_windows: list[tuple[int, int, float]] = []
        city_specs = [
            (0, 6, 11), (7, 13, 15), (14, 19, 12),
            (20, 27, 25),
            (28, 33, 14), (34, 38, 8),
            (63, 68, 8), (69, 74, 12), (75, 80, 16),
            (93, 103, 14), (104, 110, 21), (111, 117, 17),
            (118, 125, 23), (126, 131, 16), (132, 135, 12),
        ]
        for bx0, bx1, h in city_specs:
            y0 = HORIZON - h
            self.bg_buildings[y0:HORIZON, bx0:bx1] = True
            if bx0 == 20 and bx1 == 27:
                self.bg_buildings[y0 : y0 + 2, 20] = False
                self.bg_buildings[y0 : y0 + 2, 26] = False
            for wy in range(y0 + 2, HORIZON - 2, 2):
                for wx in range(bx0 + 1, bx1 - 1, 2):
                    if self.bg_buildings[wy, wx] and self.rng.random() < 0.42:
                        self.bg_windows.append((wx, wy, float(self.rng.uniform(0, 6.28))))

        self.lotte_mask = np.zeros((HORIZON, PW), dtype=bool)
        self.lotte_alpha = np.zeros((HORIZON, PW), dtype=np.float32)
        self.lotte_sun_face = np.zeros((HORIZON, PW), dtype=np.float32)
        self.lotte_rib = np.zeros((HORIZON, PW), dtype=np.float32)
        self.lotte_bands = np.zeros((HORIZON, PW), dtype=bool)
        self.lotte_windows: list[tuple[int, int, float]] = []

        self.lotte_cx = 86.0
        y_top = 12
        for y in range(y_top, HORIZON):
            frac = (y - y_top) / float(HORIZON - y_top)
            half_w = 1.38 + 4.72 * (frac ** 0.84)
            xl_f = self.lotte_cx - half_w
            xr_f = self.lotte_cx + half_w
            xl = int(math.floor(xl_f))
            xr = int(math.ceil(xr_f))

            for px in range(xl, xr + 1):
                if y <= y_top + 1 and px == int(round(self.lotte_cx)):
                    continue
                edge_cov = min(px + 0.5 - xl_f, xr_f - (px - 0.5))
                cov = float(np.clip(edge_cov, 0.0, 1.0))
                if cov < 0.18:
                    continue

                self.lotte_mask[y, px] = True
                self.lotte_alpha[y, px] = cov
                u = np.clip((px - xl_f) / max(1.0, xr_f - xl_f), 0.0, 1.0)
                self.lotte_sun_face[y, px] = (1.0 - u) ** 1.15

                if (px - int(self.lotte_cx)) % 2 == 0:
                    self.lotte_rib[y, px] = 0.12
                if y in (19, 32, 46, 60) and cov > 0.65:
                    self.lotte_bands[y, px] = True
                if y > y_top + 6 and y % 2 == 1 and cov > 0.85 and self.rng.random() < 0.32:
                    self.lotte_windows.append((px, y, float(self.rng.uniform(0, 6.28))))

        self.lotte_beacons = [(85, y_top - 1), (87, y_top - 1)]

    def _build_jamsil_bridge(self) -> None:
        self.bridge_mask = np.zeros((PH, PW), dtype=bool)
        self.bridge_rim = np.zeros((PH, PW), dtype=bool)
        self.truss_alpha = np.zeros((PH, PW), dtype=np.float32)

        self.bridge_mask[DECK_Y - 1, :] = True
        self.bridge_mask[DECK_Y : DECK_Y + 3, :] = True
        self.bridge_rim[DECK_Y - 1, :] = True

        for ix in range(0, PW, 3):
            self.truss_alpha[DECK_Y + 2, ix] = 0.55

        for px in (8, 28, 48, 68, 88, 108, 128):
            self.bridge_mask[DECK_Y + 2, max(0, px - 2) : min(PW, px + 3)] = True
            self.bridge_mask[DECK_Y + 3 : HORIZON + 2, max(0, px - 1) : min(PW, px + 2)] = True

        self.bridge_lamps = list(range(6, PW - 4, 10))

    # ------------------------------------------------------------------
    # 장소 B: 노들섬·이촌한강공원 → 여의도 63빌딩 · 파크원 · 국회의사당 · 한강철교
    # ------------------------------------------------------------------
    def _build_yeouido_skyline(self) -> None:
        x = np.arange(PW, dtype=np.float32)
        ridge = HORIZON - 4.5 - 2.2 * np.exp(-((x - 10.0) / 18.0) ** 2) - 1.6 * np.exp(-((x - 122.0) / 22.0) ** 2)
        self.hill_mask = self.yy[:HORIZON] >= ridge[None, :]

        self.bg_buildings = np.zeros((HORIZON, PW), dtype=bool)
        self.bg_windows: list[tuple[int, int, float]] = []
        bg_specs = [
            (0, 6, 10), (7, 13, 14), (14, 19, 12), (35, 40, 13),
            (63, 68, 15), (69, 75, 25), (87, 90, 19), (98, 103, 24),
            (104, 109, 16), (110, 113, 9), (128, 135, 11),
        ]
        for bx0, bx1, h in bg_specs:
            y0 = HORIZON - h
            self.bg_buildings[y0:HORIZON, bx0:bx1] = True
            for wy in range(y0 + 2, HORIZON - 2, 2):
                for wx in range(bx0 + 1, bx1 - 1, 2):
                    if self.rng.random() < 0.42:
                        self.bg_windows.append((wx, wy, float(self.rng.uniform(0, 6.28))))

        self.b63_mask = np.zeros((HORIZON, PW), dtype=bool)
        self.b63_gold_face = np.zeros((HORIZON, PW), dtype=np.float32)
        self.b63_windows: list[tuple[int, int, float]] = []
        cx63 = 27.0
        y_top_63 = 23
        for y in range(y_top_63, HORIZON):
            frac = (y - y_top_63) / float(HORIZON - y_top_63)
            half_w = 2.6 + 3.4 * (frac ** 0.92)
            x_l = int(round(cx63 - half_w))
            x_r = int(round(cx63 + half_w))
            if y == y_top_63:
                x_l += 1
                x_r -= 1
            self.b63_mask[y, x_l : x_r + 1] = True
            for px in range(x_l, x_r + 1):
                sun_face = (px - x_l) / float(max(1, x_r - x_l))
                rib = 0.88 if (px - x_l) % 2 == 0 else 1.04
                self.b63_gold_face[y, px] = np.clip(sun_face * rib, 0.0, 1.0)
                if y > y_top_63 + 2 and y % 3 == 0 and (px - x_l) % 2 == 1 and self.rng.random() < 0.35:
                    self.b63_windows.append((px, y, float(self.rng.uniform(0, 6.28))))
        self.b63_spire = [(26, 21), (26, 22), (28, 22)]
        self.b63_beacon = (26, 20)

        self.parc1_mask = np.zeros((HORIZON, PW), dtype=bool)
        self.parc1_red_frame = np.zeros((HORIZON, PW), dtype=bool)
        self.parc1_windows: list[tuple[int, int, float]] = []
        for tx0, tx1, ty0 in ((76, 85, 20), (90, 97, 30)):
            self.parc1_mask[ty0:HORIZON, tx0 : tx1 + 1] = True
            self.parc1_red_frame[ty0:HORIZON, tx0] = True
            self.parc1_red_frame[ty0:HORIZON, tx1] = True
            self.parc1_red_frame[ty0, tx0 : tx1 + 1] = True
            for beam_y in range(ty0 + 10, HORIZON - 5, 13):
                self.parc1_red_frame[beam_y, tx0 : tx1 + 1] = True
            for wy in range(ty0 + 2, HORIZON - 2, 2):
                for wx in range(tx0 + 2, tx1 - 1, 2):
                    if self.rng.random() < 0.45:
                        self.parc1_windows.append((wx, wy, float(self.rng.uniform(0, 6.28))))
        self.parc1_beacons = [(76, 19), (85, 19), (90, 29)]

        self.assembly_mask = np.zeros((HORIZON, PW), dtype=bool)
        self.assembly_dome = np.zeros((HORIZON, PW), dtype=bool)
        ax_c = 120.0
        self.assembly_mask[HORIZON - 8 : HORIZON, 113:128] = True
        dome_base = HORIZON - 8
        for y in range(dome_base - 5, dome_base + 1):
            dy = (dome_base + 0.5 - y) / 5.5
            r = 4.6 * math.sqrt(max(0.0, 1.0 - dy * dy))
            xl, xr = int(round(ax_c - r)), int(round(ax_c + r))
            self.assembly_dome[y, xl : xr + 1] = True
        self.assembly_dome[dome_base - 6, 120] = True

    def _build_hangang_railway_bridge(self) -> None:
        self.bridge_mask = np.zeros((PH, PW), dtype=bool)
        self.bridge_rim = np.zeros((PH, PW), dtype=bool)
        self.truss_alpha = np.zeros((PH, PW), dtype=np.float32)

        self.bridge_mask[DECK_Y : DECK_Y + 3, :] = True
        self.bridge_rim[DECK_Y, :] = True

        span = 20
        arch_h = 9.5
        for x0 in range(-2, PW, span):
            x1 = x0 + span
            mid = (x0 + x1) * 0.5
            half = span * 0.5
            for ix in range(max(0, x0), min(PW, x1 + 1)):
                u = (ix - mid) / half
                if abs(u) > 1.0:
                    continue
                ay = DECK_Y - arch_h * (1.0 - u * u) ** 0.78
                iy = int(round(ay))
                if 0 <= iy < DECK_Y:
                    self.bridge_mask[iy, ix] = True
                    if abs(u) < 0.75 and iy > 0:
                        self.bridge_rim[iy, ix] = True
                    local_x = ix - x0
                    if local_x in (4, 8, 12, 16):
                        for ty in range(iy + 1, DECK_Y):
                            self.truss_alpha[ty, ix] = max(self.truss_alpha[ty, ix], 0.52)
                    diag_y = iy + 1 + ((local_x * 2) % max(2, DECK_Y - iy))
                    if iy < diag_y < DECK_Y:
                        self.truss_alpha[diag_y, ix] = max(self.truss_alpha[diag_y, ix], 0.42)

        for px in range(0, PW + 1, span):
            if 0 <= px < PW:
                self.bridge_mask[DECK_Y + 2 : HORIZON + 2, max(0, px - 1) : min(PW, px + 2)] = True

        self.bridge_lamps = list(range(10, PW - 4, 20))

    def _build_traffic_and_birds(self) -> None:
        self.trains = [
            (0.8, -38.0, 10.4, 1, 6),
            (11.0, PW + 6.0, 9.6, -1, 5),
        ]
        self.cars = [
            (14.0, 4.8, 1),
            (58.0, 4.4, 1),
            (104.0, 5.1, 1),
            (32.0, 5.0, -1),
            (92.0, 4.6, -1),
        ]
        self.birds = [
            (18.0, 29.0, 2.0, 0.0),
            (23.0, 27.5, 2.0, 1.3),
            (27.0, 30.0, 2.0, 2.5),
            (58.0, 24.0, 1.6, 0.8),
            (63.0, 25.5, 1.6, 2.1),
        ]

    def _build_yunseul_seeds(self) -> None:
        n = 320
        depths = self.rng.power(0.72, size=n).astype(np.float32)
        ys = HORIZON + 1 + depths * (PH - HORIZON - 15)

        shift_x = 22.0 if self.spot == "lotte" else 20.0
        center_x = self.sun_x + shift_x * (depths ** 1.18)
        spread = 6.0 + 36.0 * (depths ** 1.05)
        xs = center_x + self.rng.normal(0.0, 0.44, size=n) * spread

        self.ys_x = np.clip(xs, 1, PW - 2).astype(np.float32)
        self.ys_y = np.clip(ys, HORIZON + 1, PH - 2).astype(np.float32)
        self.ys_depth = depths
        self.ys_phase = self.rng.uniform(0, 2 * np.pi, size=n).astype(np.float32)
        self.ys_freq = self.rng.uniform(1.25, 3.1, size=n).astype(np.float32)
        self.ys_len = (1.0 + depths * 4.0 * self.rng.uniform(0.55, 1.25, size=n)).astype(np.float32)
        self.ys_warm = self.rng.uniform(0.0, 1.0, size=n).astype(np.float32)

    def _build_embankment_and_bench(self) -> None:
        x = np.arange(PW, dtype=np.float32)
        self.shore_y = 144.5 - 24.5 * smoothstep(25.0, 127.0, x) - 1.5 * np.sin(x * 0.05)
        self.shore_mask = self.yy >= self.shore_y[None, :]
        self.shore_edge = (self.yy >= self.shore_y[None, :] - 0.6) & (self.yy <= self.shore_y[None, :] + 1.6)

        self.bench_x0 = 81
        self.bench_x1 = 107
        self.bench_base_y = 131

        self.reeds: list[tuple[float, float, float, float, float]] = [
            (3.0, 150.0, 13.5, 3.6, 0.2),
            (6.0, 151.0, 10.5, 2.3, 1.1),
            (9.0, 149.5, 14.5, 4.4, 2.0),
            (13.0, 151.0, 9.5, -2.0, 2.9),
            (17.0, 150.5, 11.5, 2.9, 3.8),
            (118.0, 132.0, 8.5, -2.8, 0.7),
            (121.0, 131.0, 11.5, -3.6, 1.9),
            (124.0, 130.0, 9.0, 2.5, 3.1),
            (129.0, 129.0, 12.5, -3.8, 4.2),
            (132.0, 129.5, 10.0, -2.4, 5.1),
        ]

        self.park_lamp = (124, 93)

    def _build_particles(self) -> None:
        n_motes = 24
        self.mote_x = self.rng.uniform(0, PW, size=n_motes).astype(np.float32)
        self.mote_y = self.rng.uniform(42, PH - 4, size=n_motes).astype(np.float32)
        self.mote_vy = self.rng.uniform(0.9, 2.3, size=n_motes).astype(np.float32)
        self.mote_phase = self.rng.uniform(0, 6.28, size=n_motes).astype(np.float32)

        n_snow = 72
        self.snow_x = self.rng.uniform(0, PW, size=n_snow).astype(np.float32)
        self.snow_y = self.rng.uniform(0, PH, size=n_snow).astype(np.float32)
        self.snow_vy = self.rng.uniform(5.0, 10.0, size=n_snow).astype(np.float32)
        self.snow_phase = self.rng.uniform(0, 6.28, size=n_snow).astype(np.float32)

    def render(self, t: float) -> tuple[np.ndarray, dict[str, int]]:
        img = np.zeros((PH, PW, 3), dtype=np.float32)

        sky = self.sky_base.copy()
        self._draw_stars(sky, t)
        self._draw_clouds(sky, t)
        self._draw_birds(sky, t)
        if self.spot == "lotte":
            self._draw_jamsil_lotte_tower(sky, t)
            img[:HORIZON] = sky
            train_windows = self._draw_jamsil_bridge(img, t)
        else:
            self._draw_yeouido_skyline(sky, t)
            img[:HORIZON] = sky
            train_windows = self._draw_hangang_railway_bridge(img, t)

        yunseul_count = self._draw_river_and_yunseul(img, t, train_windows)
        self._draw_embankment_and_bench(img, t)
        self._draw_atmosphere_particles(img, t)

        vx = (self.xx - PW * 0.5) / (PW * 0.5)
        vy = (self.yy - PH * 0.5) / (PH * 0.5)
        vig = 1.0 - 0.16 * np.clip(vx * vx * 0.8 + vy * vy * 0.7 - 0.36, 0.0, 1.0)
        img *= vig[..., None]

        stats = {
            "yunseul": yunseul_count,
            "train": 1 if train_windows else 0,
            "winter": int(self.winter_mode),
        }
        return img, stats

    def _draw_stars(self, sky: np.ndarray, t: float) -> None:
        twinkle = 0.55 + 0.45 * np.sin(t * self.star_speed + self.star_phase)
        for sx, sy, br in zip(self.star_x, self.star_y, self.star_bright * twinkle):
            sky[sy, sx] += np.array([0.82, 0.78, 1.02], dtype=np.float32) * br

    def _draw_clouds(self, sky: np.ndarray, t: float) -> None:
        yy = self.yy[:HORIZON]
        xx = self.xx[:HORIZON]
        for cx0, cy0, rx, ry, spd in self.clouds:
            cx = (cx0 + t * spd) % (PW + rx * 2.5) - rx * 1.25
            d1 = ((xx - cx) / rx) ** 2 + ((yy - cy0) / ry) ** 2
            d2 = ((xx - (cx - rx * 0.44)) / (rx * 0.65)) ** 2 + ((yy - (cy0 + 0.5)) / (ry * 0.8)) ** 2
            d3 = ((xx - (cx + rx * 0.46)) / (rx * 0.60)) ** 2 + ((yy - (cy0 + 0.45)) / (ry * 0.78)) ** 2
            d = np.minimum(np.minimum(d1, d2), d3)
            alpha = (1.0 - smoothstep(0.45, 1.08, d)) * 0.56
            if not np.any(alpha > 0.01):
                continue
            underlit = smoothstep(cy0 - ry * 0.55, cy0 + ry * 0.85, yy)
            sun_prox = np.exp(-((xx - self.sun_x) / 48.0) ** 2)
            top_col = np.array([0.23, 0.14, 0.33], dtype=np.float32)
            rim_col = (
                np.array([0.82, 0.42, 0.44], dtype=np.float32) * (1.0 - sun_prox * 0.55)[..., None]
                + np.array([1.05, 0.68, 0.44], dtype=np.float32) * (sun_prox * 0.55)[..., None]
            )
            cloud_col = top_col * (1.0 - underlit[..., None]) + rim_col * underlit[..., None]
            sky[:] = sky * (1.0 - alpha[..., None]) + cloud_col * alpha[..., None]

    def _draw_birds(self, sky: np.ndarray, t: float) -> None:
        col = np.array([0.19, 0.11, 0.25], dtype=np.float32)
        for bx0, by0, spd, phase in self.birds:
            bx = int((bx0 + t * spd) % (PW + 20) - 10)
            by = int(round(by0 + math.sin(t * 1.4 + phase) * 1.1))
            wing = -1 if math.sin(t * 6.0 + phase) > 0 else 0
            for dx, dy in ((-1, wing), (0, 0), (1, wing)):
                px, py = bx + dx, by + dy
                if 0 <= px < PW and 0 <= py < HORIZON:
                    sky[py, px] = sky[py, px] * 0.25 + col * 0.75

    def _draw_jamsil_lotte_tower(self, sky: np.ndarray, t: float) -> None:
        haze = np.exp(-((self.xx[:HORIZON] - self.sun_x) / 42.0) ** 2)
        hill_col = (
            np.array([0.24, 0.15, 0.30], dtype=np.float32) * (1.0 - haze * 0.50)[..., None]
            + np.array([0.70, 0.42, 0.40], dtype=np.float32) * (haze * 0.50)[..., None]
        )
        sky[self.hill_mask] = sky[self.hill_mask] * 0.32 + hill_col[self.hill_mask] * 0.68

        bg_col = (
            np.array([0.17, 0.11, 0.25], dtype=np.float32) * (1.0 - haze * 0.42)[..., None]
            + np.array([0.48, 0.29, 0.34], dtype=np.float32) * (haze * 0.42)[..., None]
        )
        sky[self.bg_buildings] = sky[self.bg_buildings] * 0.15 + bg_col[self.bg_buildings] * 0.85
        for wx, wy, ph in self.bg_windows:
            glow = 0.62 + 0.38 * math.sin(t * 0.7 + ph)
            sky[wy, wx] = np.array([0.98, 0.72, 0.44], dtype=np.float32) * glow

        sf = self.lotte_sun_face
        alt = 1.0 - np.clip((self.yy[:HORIZON] - 12.0) / float(HORIZON - 12.0), 0.0, 1.0)
        shade_col = (
            np.array([0.18, 0.12, 0.27], dtype=np.float32) * (1.0 - alt * 0.35)[..., None]
            + np.array([0.24, 0.18, 0.36], dtype=np.float32) * (alt * 0.35)[..., None]
        )
        lit_col = (
            np.array([1.02, 0.64, 0.40], dtype=np.float32) * (1.0 - alt * 0.55)[..., None]
            + np.array([0.84, 0.48, 0.58], dtype=np.float32) * (alt * 0.55)[..., None]
        )
        tower_col = shade_col * (1.0 - sf[..., None] * 0.84) + lit_col * (sf[..., None] * 0.84)
        tower_col += np.array([0.36, 0.26, 0.34], dtype=np.float32) * self.lotte_rib[..., None]

        low_haze = smoothstep(34.0, float(HORIZON), self.yy[:HORIZON]) * 0.22
        tower_col = (
            tower_col * (1.0 - low_haze[..., None])
            + np.array([0.78, 0.46, 0.42], dtype=np.float32) * low_haze[..., None]
        )
        la = self.lotte_alpha[self.lotte_mask, None]
        sky[self.lotte_mask] = sky[self.lotte_mask] * (1.0 - la) + tower_col[self.lotte_mask] * la

        band_pulse = 0.86 + 0.14 * math.sin(t * 1.4)
        band_col = np.array([1.08, 0.84, 0.62], dtype=np.float32) * band_pulse
        sky[self.lotte_bands] = sky[self.lotte_bands] * 0.56 + band_col * 0.44

        for wx, wy, ph in self.lotte_windows:
            glow = 0.66 + 0.34 * math.sin(t * 0.85 + ph)
            sky[wy, wx] = np.maximum(sky[wy, wx], np.array([1.12, 0.88, 0.58], dtype=np.float32) * glow)

        beacon_pulse = 0.32 + 0.68 * (0.5 + 0.5 * math.sin(t * 2.7))
        for bx, by in self.lotte_beacons:
            sky[by, bx] = np.array([1.18, 0.25, 0.34], dtype=np.float32) * beacon_pulse

    def _draw_jamsil_bridge(self, img: np.ndarray, t: float) -> list[int]:
        img[self.bridge_mask] = np.array([0.10, 0.06, 0.16], dtype=np.float32)
        ta = self.truss_alpha
        t_mask = ta > 0.01
        if np.any(t_mask):
            img[t_mask] = img[t_mask] * (1.0 - ta[t_mask, None]) + np.array([0.16, 0.10, 0.22], dtype=np.float32) * ta[t_mask, None]

        sun_rim = np.exp(-((self.xx - self.sun_x) / 40.0) ** 2)
        rim_col = (
            np.array([0.24, 0.14, 0.25], dtype=np.float32) * (1.0 - sun_rim)[..., None]
            + np.array([0.74, 0.44, 0.34], dtype=np.float32) * sun_rim[..., None]
        )
        img[self.bridge_rim] = rim_col[self.bridge_rim]

        for lx in self.bridge_lamps:
            img[DECK_Y - 2, lx] = np.array([1.14, 0.82, 0.44], dtype=np.float32)

        for x0, spd, direction in self.cars:
            cx = int((x0 + t * spd * direction) % PW)
            cy = DECK_Y
            if direction > 0:
                img[cy, cx] = np.array([1.16, 1.00, 0.76], dtype=np.float32)
            else:
                img[cy, cx] = np.array([1.10, 0.28, 0.34], dtype=np.float32)

        train_lit_xs: list[int] = []
        body_col = np.array([0.16, 0.12, 0.23], dtype=np.float32)
        line2_green = np.array([0.24, 0.82, 0.48], dtype=np.float32)
        win_col = np.array([1.22, 0.96, 0.60], dtype=np.float32)
        head_col = np.array([1.32, 1.16, 0.84], dtype=np.float32)
        tail_col = np.array([1.18, 0.28, 0.34], dtype=np.float32)

        for t_start, x_start, speed, direction, n_cars in self.trains:
            if t < t_start:
                continue
            dt = t - t_start
            car_len = 5
            gap = 1
            head_x = x_start + dt * speed * direction
            for c in range(n_cars):
                cx0 = int(round(head_x - c * (car_len + gap) - car_len)) if direction > 0 else int(round(head_x + c * (car_len + gap)))
                cx1 = cx0 + car_len
                if cx1 < 0 or cx0 >= PW:
                    continue
                for px in range(max(0, cx0), min(PW, cx1)):
                    img[DECK_Y - 3, px] = body_col
                    img[DECK_Y - 2, px] = body_col
                    local = px - cx0
                    if local in (1, 3):
                        img[DECK_Y - 3, px] = win_col
                        train_lit_xs.append(px)
                    if local in (1, 2, 3):
                        img[DECK_Y - 2, px] = line2_green * 0.72 + body_col * 0.28
                if c == 0:
                    hx = cx1 - 1 if direction > 0 else cx0
                    if 0 <= hx < PW:
                        img[DECK_Y - 2, hx] = head_col
                if c == n_cars - 1:
                    tx = cx0 if direction > 0 else cx1 - 1
                    if 0 <= tx < PW:
                        img[DECK_Y - 2, tx] = tail_col

        return train_lit_xs

    def _draw_yeouido_skyline(self, sky: np.ndarray, t: float) -> None:
        haze = np.exp(-((self.xx[:HORIZON] - self.sun_x) / 40.0) ** 2)
        hill_col = (
            np.array([0.24, 0.15, 0.30], dtype=np.float32) * (1.0 - haze * 0.50)[..., None]
            + np.array([0.70, 0.42, 0.40], dtype=np.float32) * (haze * 0.50)[..., None]
        )
        sky[self.hill_mask] = sky[self.hill_mask] * 0.32 + hill_col[self.hill_mask] * 0.68

        bg_col = (
            np.array([0.17, 0.11, 0.25], dtype=np.float32) * (1.0 - haze * 0.42)[..., None]
            + np.array([0.48, 0.29, 0.34], dtype=np.float32) * (haze * 0.42)[..., None]
        )
        sky[self.bg_buildings] = sky[self.bg_buildings] * 0.16 + bg_col[self.bg_buildings] * 0.84
        for wx, wy, ph in self.bg_windows:
            glow = 0.62 + 0.38 * math.sin(t * 0.7 + ph)
            sky[wy, wx] = np.array([0.96, 0.70, 0.42], dtype=np.float32) * glow

        sf = self.b63_gold_face
        b63_dark = np.array([0.28, 0.16, 0.26], dtype=np.float32)
        b63_gold = np.array([1.02, 0.64, 0.34], dtype=np.float32)
        b63_col = b63_dark * (1.0 - sf[..., None] * 0.85) + b63_gold * (sf[..., None] * 0.85)
        depth_haze = smoothstep(30.0, float(HORIZON), self.yy[:HORIZON]) * 0.22
        b63_col = b63_col * (1.0 - depth_haze[..., None]) + np.array([0.82, 0.46, 0.38], dtype=np.float32) * depth_haze[..., None]
        sky[self.b63_mask] = b63_col[self.b63_mask]

        for wx, wy, ph in self.b63_windows:
            glow = 0.70 + 0.30 * math.sin(t * 0.9 + ph)
            sky[wy, wx] = np.maximum(sky[wy, wx], np.array([1.14, 0.88, 0.52], dtype=np.float32) * glow)

        for sx, sy in self.b63_spire:
            sky[sy, sx] = np.array([0.36, 0.20, 0.28], dtype=np.float32)
        bx, by = self.b63_beacon
        pulse63 = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.8))
        sky[by, bx] = np.array([1.15, 0.24, 0.32], dtype=np.float32) * pulse63

        p1_col = (
            np.array([0.16, 0.10, 0.24], dtype=np.float32) * (1.0 - haze * 0.35)[..., None]
            + np.array([0.42, 0.24, 0.32], dtype=np.float32) * (haze * 0.35)[..., None]
        )
        sky[self.parc1_mask] = sky[self.parc1_mask] * 0.10 + p1_col[self.parc1_mask] * 0.90

        red_col = (
            np.array([0.56, 0.17, 0.25], dtype=np.float32) * (1.0 - haze * 0.42)[..., None]
            + np.array([0.86, 0.30, 0.31], dtype=np.float32) * (haze * 0.42)[..., None]
        )
        sky[self.parc1_red_frame] = sky[self.parc1_red_frame] * 0.12 + red_col[self.parc1_red_frame] * 0.88

        for wx, wy, ph in self.parc1_windows:
            glow = 0.64 + 0.36 * math.sin(t * 0.85 + ph)
            sky[wy, wx] = np.array([1.02, 0.76, 0.46], dtype=np.float32) * glow

        p1_pulse = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.5 + 1.1))
        for bx, by in self.parc1_beacons:
            sky[by, bx] = np.array([1.15, 0.24, 0.32], dtype=np.float32) * p1_pulse

        sky[self.assembly_mask] = sky[self.assembly_mask] * 0.22 + np.array([0.21, 0.14, 0.28], dtype=np.float32) * 0.78
        sky[self.assembly_dome] = sky[self.assembly_dome] * 0.20 + np.array([0.26, 0.31, 0.40], dtype=np.float32) * 0.80

    def _draw_hangang_railway_bridge(self, img: np.ndarray, t: float) -> list[int]:
        ta = self.truss_alpha
        t_mask = ta > 0.01
        if np.any(t_mask):
            sun_warm = np.exp(-((self.xx - self.sun_x) / 36.0) ** 2)
            t_col = (
                np.array([0.14, 0.08, 0.20], dtype=np.float32) * (1.0 - sun_warm * 0.35)[..., None]
                + np.array([0.46, 0.26, 0.28], dtype=np.float32) * (sun_warm * 0.35)[..., None]
            )
            img[t_mask] = img[t_mask] * (1.0 - ta[t_mask, None]) + t_col[t_mask] * ta[t_mask, None]

        train_lit_xs: list[int] = []
        body_col = np.array([0.15, 0.10, 0.21], dtype=np.float32)
        stripe_col = np.array([0.34, 0.44, 0.78], dtype=np.float32)
        win_col = np.array([1.22, 0.96, 0.60], dtype=np.float32)
        head_col = np.array([1.34, 1.18, 0.84], dtype=np.float32)
        tail_col = np.array([1.18, 0.28, 0.34], dtype=np.float32)

        for t_start, x_start, speed, direction, n_cars in self.trains:
            if t < t_start:
                continue
            dt = t - t_start
            car_len = 5
            gap = 1
            head_x = x_start + dt * speed * direction
            for c in range(n_cars):
                cx0 = int(round(head_x - c * (car_len + gap) - car_len)) if direction > 0 else int(round(head_x + c * (car_len + gap)))
                cx1 = cx0 + car_len
                if cx1 < 0 or cx0 >= PW:
                    continue
                for px in range(max(0, cx0), min(PW, cx1)):
                    img[DECK_Y - 2, px] = body_col
                    img[DECK_Y - 1, px] = body_col
                    local = px - cx0
                    if local in (1, 3):
                        img[DECK_Y - 2, px] = win_col
                        train_lit_xs.append(px)
                    elif local == 2:
                        img[DECK_Y - 1, px] = stripe_col
                if c == 0:
                    hx = cx1 - 1 if direction > 0 else cx0
                    if 0 <= hx < PW:
                        img[DECK_Y - 1, hx] = head_col
                if c == n_cars - 1:
                    tx = cx0 if direction > 0 else cx1 - 1
                    if 0 <= tx < PW:
                        img[DECK_Y - 1, tx] = tail_col

        img[self.bridge_mask] = np.array([0.10, 0.06, 0.16], dtype=np.float32)
        sun_rim = np.exp(-((self.xx - self.sun_x) / 40.0) ** 2)
        rim_col = (
            np.array([0.22, 0.13, 0.24], dtype=np.float32) * (1.0 - sun_rim)[..., None]
            + np.array([0.56, 0.30, 0.28], dtype=np.float32) * sun_rim[..., None]
        )
        img[self.bridge_rim] = rim_col[self.bridge_rim]

        for lx in self.bridge_lamps:
            img[DECK_Y - 1, lx] = np.array([1.14, 0.80, 0.44], dtype=np.float32)

        return train_lit_xs

    def _draw_river_and_yunseul(self, img: np.ndarray, t: float, train_lit_xs: list[int]) -> int:
        rows = np.arange(HORIZON, PH, dtype=np.float32)
        depth = (rows - HORIZON) / float(PH - HORIZON)
        dd = depth[:, None]
        xx = self.xx[HORIZON:]

        src_y = np.clip(HORIZON - 1 - (rows - HORIZON) * 0.88, 0, HORIZON - 1).astype(np.int32)
        wave_x = (
            np.sin(rows[:, None] * 0.72 - t * 1.9 + xx * 0.08) * (0.45 + 2.2 * dd)
            + np.sin(rows[:, None] * 1.50 + t * 1.3 - xx * 0.14) * (0.25 + 0.80 * dd)
        )
        src_x = np.clip(np.round(xx + wave_x).astype(np.int32), 0, PW - 1)
        water = np.minimum(img[src_y[:, None], src_x], 0.82).copy()

        tint = np.array([0.66, 0.54, 0.72], dtype=np.float32) * (1.0 - 0.26 * dd[..., None])
        ripple_shade = 0.80 + 0.20 * np.sin(rows[:, None] * 2.25 - t * 2.5 + np.sin(xx * 0.22 + t * 0.75))
        water *= tint * ripple_shade[..., None]

        for lx in self.bridge_lamps:
            dx = np.abs(xx - (lx + np.sin(rows[:, None] * 0.95 - t * 2.2 + lx) * (0.4 + 1.2 * dd)))
            ref = np.exp(-(dx * dx) / (0.65 + 1.4 * dd)) * np.exp(-dd * 4.4)
            ripple_break = 0.5 + 0.5 * np.sin(rows[:, None] * 2.1 - t * 2.8 + lx)
            water += np.array([0.32, 0.20, 0.10], dtype=np.float32) * (ref * ripple_break)[..., None]

        if train_lit_xs:
            for tx in train_lit_xs[::2]:
                dx = np.abs(xx - (tx + np.sin(rows[:, None] * 1.2 - t * 2.6 + tx) * (0.4 + 0.9 * dd)))
                ref = np.exp(-(dx * dx) / (1.0 + 1.2 * dd)) * np.exp(-dd * 5.2)
                water += np.array([0.28, 0.20, 0.10], dtype=np.float32) * ref[..., None]

        shift_x = 22.0 if self.spot == "lotte" else 20.0
        path_cx = self.sun_x + shift_x * (dd ** 1.18)
        path_hw = 6.5 + 32.0 * (dd ** 1.05)
        path_env = np.exp(-((xx - path_cx) / path_hw) ** 2)

        horiz_band = np.sin(rows[:, None] * (3.1 - 1.1 * dd) - t * 2.4 + np.sin(xx * 0.16 - t * 0.85) * 1.1)
        x_break = 0.5 + 0.5 * np.cos(xx * (0.34 - 0.12 * dd) + rows[:, None] * 1.35 + t * 1.2)
        fine_ripple = smoothstep(0.38, 0.92, horiz_band * x_break) * path_env

        ripple_col = (
            np.array([0.92, 0.64, 0.34], dtype=np.float32) * (1.0 - dd * 0.42)[..., None]
            + np.array([0.86, 0.48, 0.46], dtype=np.float32) * (dd * 0.42)[..., None]
        )
        water += ripple_col * (fine_ripple * 0.58)[..., None]

        outer_wave = smoothstep(0.76, 0.98, np.sin(rows[:, None] * 2.1 - t * 1.8 + xx * 0.12))
        water += np.array([0.16, 0.10, 0.15], dtype=np.float32) * (outer_wave * (1.0 - path_env) * 0.45)[..., None]

        img[HORIZON:] = water

        boat_x = ((t * 1.6 + 14.0) % (PW + 28)) - 14.0
        boat_y = HORIZON + 11
        bx_i = int(round(boat_x))
        for dx in range(-4, 5):
            px = bx_i + dx
            if 0 <= px < PW:
                img[boat_y, px] = np.array([0.13, 0.08, 0.18], dtype=np.float32)
                if -2 <= dx <= 2:
                    img[boat_y - 1, px] = np.array([0.19, 0.12, 0.23], dtype=np.float32)
                    if dx % 2 == 0:
                        img[boat_y - 1, px] = np.array([1.12, 0.84, 0.48], dtype=np.float32)
                        img[boat_y + 1, px] += np.array([0.36, 0.22, 0.12], dtype=np.float32)
        for wx_off in range(1, 11):
            px = bx_i - 4 - wx_off
            if 0 <= px < PW:
                fade = (1.0 - wx_off / 11.0) * 0.22
                img[boat_y + 1, px] += np.array([0.88, 0.64, 0.50], dtype=np.float32) * fade

        pulse = np.maximum(0.0, np.sin(t * self.ys_freq + self.ys_phase)) ** 6
        active = 0
        for x_f, y_f, p, slen, warm, d_val in zip(
            self.ys_x, self.ys_y, pulse, self.ys_len, self.ys_warm, self.ys_depth
        ):
            if p < 0.08:
                continue
            iy = int(round(y_f))
            ix = int(round(x_f + math.sin(t * 1.35 + y_f * 0.45) * (0.5 + d_val * 1.1)))
            if iy < HORIZON + 1 or iy >= PH or ix < 0 or ix >= PW or self.shore_mask[iy, ix]:
                continue

            active += 1
            col = (
                np.array([1.28, 1.04, 0.64], dtype=np.float32) * warm
                + np.array([1.14, 0.72, 0.62], dtype=np.float32) * (1.0 - warm)
            )
            half_l = max(0, int(round(slen * 0.5)))
            for dx in range(-half_l, half_l + 1):
                px = ix + dx
                if 0 <= px < PW and not self.shore_mask[iy, px]:
                    falloff = 1.0 - abs(dx) / (half_l + 1.15)
                    img[iy, px] = np.maximum(img[iy, px], col * (0.55 + 0.45 * p) * falloff)

        return active

    def _draw_embankment_and_bench(self, img: np.ndarray, t: float) -> None:
        dist_from_edge = np.clip(self.yy - self.shore_y[None, :], 0.0, 34.0)
        pave_base = (
            np.array([0.16, 0.10, 0.20], dtype=np.float32) * np.exp(-dist_from_edge / 12.0)[..., None]
            + np.array([0.07, 0.05, 0.11], dtype=np.float32) * (1.0 - np.exp(-dist_from_edge / 12.0))[..., None]
        )

        lx, ly = self.park_lamp
        lamp_dist2 = ((self.xx - (lx - 14.0)) / 30.0) ** 2 + ((self.yy - (ly + 38.0)) / 15.0) ** 2
        lamp_pool = np.exp(-lamp_dist2) * 0.22
        pave_base += np.array([0.88, 0.52, 0.30], dtype=np.float32) * lamp_pool[..., None]

        tile_grid = ((self.xx.astype(np.int32) + self.yy.astype(np.int32) * 2) % 7 == 0).astype(np.float32)
        pave_base *= 1.0 - 0.07 * tile_grid[..., None]
        img[self.shore_mask] = pave_base[self.shore_mask]

        edge_shimmer = (
            0.55
            + 0.28 * np.sin(self.xx * 0.35 - t * 2.3)
            + 0.17 * np.cos(self.xx * 0.72 + t * 3.1)
        )
        edge_sun = np.exp(-((self.xx - 78.0) / 38.0) ** 2)
        edge_col = (
            np.array([0.32, 0.19, 0.28], dtype=np.float32) * (1.0 - edge_sun)[..., None]
            + np.array([0.96, 0.60, 0.38], dtype=np.float32) * (edge_sun * edge_shimmer)[..., None]
        )
        img[self.shore_edge] = edge_col[self.shore_edge]

        caustic_mask = self.shore_mask & (dist_from_edge < 7.5) & (self.xx >= 64) & (self.xx <= 116)
        if np.any(caustic_mask):
            caustic = (
                np.exp(-dist_from_edge / 3.6)
                * np.exp(-((self.xx - 91.0) / 18.0) ** 2)
                * (0.55 + 0.45 * np.sin(self.xx * 0.46 - t * 2.6 + self.yy * 0.7))
            )
            img[caustic_mask] += np.array([0.42, 0.24, 0.15], dtype=np.float32) * caustic[caustic_mask, None]

        self._draw_bench(img, t)
        self._draw_park_lamp(img, t)
        self._draw_reeds(img, t)

    def _draw_bench(self, img: np.ndarray, t: float) -> None:
        x0, x1 = self.bench_x0, self.bench_x1
        by = self.bench_base_y

        for sy in range(by + 1, min(PH, by + 5)):
            shift = (sy - by) * 2
            sx0 = max(0, x0 + shift)
            sx1 = min(PW, x1 + shift + 2)
            img[sy, sx0:sx1] *= 0.48

        iron_dark = np.array([0.08, 0.05, 0.12], dtype=np.float32)
        iron_rim = np.array([0.68, 0.40, 0.30], dtype=np.float32)

        for lx in (x0 + 2, x1 - 2):
            img[by - 12 : by + 2, lx : lx + 2] = iron_dark
            front_x = lx - 1 if lx == x0 + 2 else lx + 1
            img[by - 5 : by + 2, front_x] = iron_dark
            arm_x0 = min(lx, front_x) - 1
            arm_x1 = max(lx, front_x) + 2
            img[by - 7, arm_x0:arm_x1] = iron_dark
            if lx == x0 + 2:
                shimmer_arm = 0.72 + 0.28 * math.sin(t * 2.5 + 0.5)
                img[by - 7, arm_x0 : arm_x0 + 3] = iron_rim * shimmer_arm
                img[by - 12 : by - 4, lx] = iron_dark * 0.48 + iron_rim * (0.48 * shimmer_arm)

        mid_x = (x0 + x1) // 2
        img[by - 11 : by + 1, mid_x] = iron_dark

        slat_ys = (by - 12, by - 9, by - 6)
        for idx, sy in enumerate(slat_ys):
            for x in range(x0, x1 + 1):
                sun_side = 1.0 - (x - x0) / float(x1 - x0)
                yunseul_wave = (
                    0.66
                    + 0.22 * math.sin(t * 2.3 - x * 0.24 + idx * 1.1)
                    + 0.12 * math.cos(t * 3.5 + x * 0.40)
                )
                wood_body = (
                    np.array([0.23, 0.13, 0.19], dtype=np.float32) * (1.0 - sun_side * 0.55)
                    + np.array([0.50, 0.26, 0.24], dtype=np.float32) * (sun_side * 0.55)
                )
                rim_boost = (0.35 + 0.65 * sun_side) * yunseul_wave
                wood_top = (
                    wood_body * 0.42
                    + np.array([1.08, 0.68, 0.40], dtype=np.float32) * (0.72 * rim_boost)
                )
                img[sy, x] = wood_top
                img[sy + 1, x] = wood_body * (0.85 + 0.15 * yunseul_wave)

        seat_y = by - 3
        for x in range(x0 - 1, x1 + 2):
            sun_side = np.clip(1.0 - (x - x0) / float(x1 - x0), 0.0, 1.0)
            shimmer = 0.65 + 0.35 * math.sin(t * 2.5 - x * 0.28)
            seat_top = (
                np.array([0.26, 0.15, 0.21], dtype=np.float32)
                + np.array([0.60, 0.35, 0.23], dtype=np.float32) * (sun_side * shimmer)
            )
            img[seat_y, x] = seat_top
            img[seat_y + 1, x] = np.array([0.13, 0.08, 0.15], dtype=np.float32)

    def _draw_park_lamp(self, img: np.ndarray, t: float) -> None:
        lx, ly = self.park_lamp
        base_y = int(round(self.shore_y[lx])) + 7
        pole_col = np.array([0.09, 0.06, 0.14], dtype=np.float32)

        img[ly + 2 : min(PH, base_y), lx + 3] = pole_col
        img[ly + 1, lx + 2] = pole_col
        img[ly, lx : lx + 3] = pole_col

        warm_pulse = 0.94 + 0.06 * math.sin(t * 1.8)
        img[ly + 1, lx] = np.array([1.28, 0.96, 0.56], dtype=np.float32) * warm_pulse
        img[ly + 1, lx + 1] = np.array([1.06, 0.72, 0.38], dtype=np.float32) * warm_pulse

        d2 = (self.xx - lx) ** 2 + (self.yy - (ly + 1)) ** 2
        halo = np.exp(-d2 / 56.0) * 0.26 * warm_pulse
        img += np.array([1.00, 0.62, 0.32], dtype=np.float32) * halo[..., None]

    def _draw_reeds(self, img: np.ndarray, t: float) -> None:
        stem_col = np.array([0.10, 0.06, 0.14], dtype=np.float32)
        tip_col = np.array([0.84, 0.50, 0.38], dtype=np.float32)

        for rx, base_y, h, curve, phase in self.reeds:
            sway = math.sin(t * 1.4 + phase) * 1.5 + math.sin(t * 2.6 + phase * 1.6) * 0.4
            steps = int(h * 1.8)
            for s in range(steps):
                f = s / float(max(1, steps - 1))
                px = int(round(rx + (curve + sway) * (f * f)))
                py = int(round(base_y - f * h))
                if 0 <= px < PW and 0 <= py < PH:
                    if f > 0.76:
                        glow = 0.62 + 0.38 * math.sin(t * 2.0 + phase)
                        img[py, px] = stem_col * 0.30 + tip_col * (0.70 * glow)
                    else:
                        img[py, px] = stem_col

    def _draw_atmosphere_particles(self, img: np.ndarray, t: float) -> None:
        for mx0, my0, vy, ph in zip(self.mote_x, self.mote_y, self.mote_vy, self.mote_phase):
            y = 40.0 + (my0 - t * vy - 40.0) % (PH - 44.0)
            x = (mx0 + math.sin(t * 0.75 + ph) * 4.2 + t * 0.8) % PW
            alpha = (0.30 + 0.70 * (0.5 + 0.5 * math.sin(t * 2.0 + ph))) * 0.48
            ix, iy = int(x), int(y)
            if 0 <= ix < PW and 0 <= iy < PH:
                img[iy, ix] += np.array([1.08, 0.78, 0.58], dtype=np.float32) * alpha

        if self.winter_mode:
            for sx0, sy0, vy, ph in zip(self.snow_x, self.snow_y, self.snow_vy, self.snow_phase):
                y = (sy0 + t * vy) % PH
                x = (sx0 + math.sin(t * 1.3 + ph) * 3.5 + t * 2.0) % PW
                ix, iy = int(x), int(y)
                if 0 <= ix < PW and 0 <= iy < PH:
                    img[iy, ix] = np.maximum(
                        img[iy, ix], np.array([1.06, 0.94, 1.02], dtype=np.float32)
                    )


# ---------------------------------------------------------------------------
# 주석 제거 + 빠른 실시간 타이핑 코드 렌더러 (2:1 비율 1080x1920 릴스 대응)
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
    """주석을 완전히 제거한 순수 파이썬 코드를 빠르게 타이핑하듯 출력하는 엔진."""

    def __init__(self, spot: str, max_chars: int = 66) -> None:
        self.max_chars = max_chars
        self.lines = self._extract_clean_code(spot)
        self.line_events = self._build_typing_timeline(self.lines)
        self.total_duration = self.line_events[-1][1] if self.line_events else 1.0

    def _strip_comments_from_source(self, source: str) -> list[str]:
        raw_lines = source.splitlines()
        cleaned = list(raw_lines)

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

        # 모듈 최상단 독스트링 제거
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
            # 주석 전용 줄이 비워진 경우 불필요한 연속 빈 줄 방지
            if not s:
                if result and result[-1] != "":
                    result.append("")
                continue
            result.append(ln.rstrip())
        return result

    def _extract_clean_code(self, spot: str) -> list[str]:
        try:
            src = Path(__file__).read_text(encoding="utf-8")
        except OSError:
            return ["def hangang_sunset():", "    return True"]

        all_lines = self._strip_comments_from_source(src)

        # 각 장소에 해당하는 핵심 렌더링 함수 순서대로 순수 코드 추출 (주석 0%)
        target_funcs = (
            ("_draw_jamsil_lotte_tower", "_draw_jamsil_bridge", "_draw_river_and_yunseul", "_draw_bench")
            if spot == "lotte"
            else ("_draw_yeouido_skyline", "_draw_hangang_railway_bridge", "_draw_river_and_yunseul", "_draw_bench")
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
                    # 긴 줄이 단어 중간에서 잘리지 않도록 연산자/쉼표 기준으로 자연스럽게 줄바꿈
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
        """각 줄의 시작/종료 시각과 글자별 타이핑 타임스탬프를 사전 계산."""
        events: list[tuple[float, float, int, list[float]]] = []
        cur_t = 0.15

        for idx, line in enumerate(lines):
            start_t = cur_t
            if not line.strip():
                cur_t += 0.06
                events.append((start_t, cur_t, 0, []))
                continue

            indent = len(line) - len(line.lstrip(" "))
            char_times: list[float] = [start_t] * indent

            # 약 105~120 chars/sec 의 빠르고 박진감 넘치는 라이브 코딩 리듬
            for ci in range(indent, len(line)):
                ch = line[ci]
                if ch == " ":
                    step = 0.0045
                elif ch in "()[]{},.:":
                    step = 0.0085
                else:
                    jitter = ((idx * 17 + ci * 31) % 7) * 0.0009
                    step = 0.0068 + jitter
                cur_t += step
                char_times.append(cur_t)

            # 줄바꿈 순간 경쾌한 엔터 리듬
            cur_t += 0.030
            events.append((start_t, cur_t, indent, char_times))

        return events

    def get_typed_state(self, t: float) -> tuple[list[tuple[int, str]], int, float]:
        """시각 t에 타이핑 완료/진행 중인 줄 목록, 현재 커서 줄 인덱스, 부드러운 스크롤 오프셋 계산."""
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
                # 현재 타이핑 중인 줄의 표시 글자 수 계산
                count = indent
                for ct in char_times[indent:]:
                    if loop_t >= ct:
                        count += 1
                    else:
                        break
                typed_lines.append((idx + 1, line[:count]))
                active_idx = idx
                break

        # 부드러운 연속 줄 진행값 (스크롤이 툭툭 끊기지 않고 매끄럽게 밀려 올라감)
        start_t, end_t, _, _ = self.line_events[active_idx]
        line_prog = float(np.clip((loop_t - start_t) / max(0.01, end_t - start_t), 0.0, 1.0))
        smooth_cursor_row = active_idx + line_prog
        return typed_lines, active_idx, smooth_cursor_row


class DotBloomApp:
    def __init__(self, spot: str = "lotte", show_code: bool = True, winter_mode: bool = False, reels_hd: bool = False) -> None:
        pygame.init()
        self.spot = spot
        self.show_code = show_code
        self.reels_hd = reels_hd
        self.scene = HangangSunsetScene(spot=spot, winter_mode=winter_mode)

        # 2:1 (아트 : 코드) 정밀 비율
        # - 릴스 Full HD: 1080x1920 = 아트 1248px (CELL=8) + 상태바 48px + 코드 624px (정확히 2:1!)
        # - 데스크톱 창 : 405x720  = 아트  468px (CELL=3) + 상태바 18px + 코드 234px (정확히 2:1!)
        self.cell = 8 if reels_hd else 3
        self.art_w = PW * self.cell
        self.art_h = PH * self.cell
        self.bar_h = 48 if reels_hd else 18
        self.code_h = (self.art_h // 2)

        self.dot_mask = self._build_dot_mask(self.cell)
        self.max_chars = 82
        self.typer = LiveCodeTyper(spot=spot, max_chars=self.max_chars)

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

    def switch_spot(self, new_spot: str) -> None:
        self.spot = new_spot
        self.scene = HangangSunsetScene(spot=new_spot, winter_mode=self.scene.winter_mode)
        self.typer = LiveCodeTyper(spot=new_spot, max_chars=self.max_chars)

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

    def render_art_surface(self, img_hdr: np.ndarray) -> pygame.Surface:
        levels = 28.0
        dithered = np.clip(img_hdr + self.scene.bayer * (0.85 / levels), 0.0, 1.0)
        quant = np.round(dithered * levels) / levels
        pix_u8 = (quant * 255.0).astype(np.uint8)

        small_surf = pygame.surfarray.make_surface(np.transpose(pix_u8, (1, 0, 2)))
        art_surf = pygame.transform.scale(small_surf, (self.art_w, self.art_h))
        art_surf.blit(self.dot_mask, (0, 0), special_flags=pygame.BLEND_MULT)

        shine = np.clip((img_hdr - 0.64) * 1.10, 0.0, 1.0)
        shine_u8 = (shine * 255.0).astype(np.uint8)
        shine_small = pygame.surfarray.make_surface(np.transpose(shine_u8, (1, 0, 2)))
        shine_full = pygame.transform.smoothscale(shine_small, (self.art_w, self.art_h))

        scale_div = 2 if self.reels_hd else 1
        bloom_tight = self._blur_surface(shine_full, 4 * scale_div, gain=0.54)
        bloom_wide = self._blur_surface(shine_full, 13 * scale_div, gain=0.40)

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
        art_surf = self.render_art_surface(img_hdr)

        if not self.show_code:
            return art_surf

        total_h = self.art_h + self.bar_h + self.code_h
        frame = pygame.Surface((self.art_w, total_h))
        frame.fill((8, 7, 15))
        frame.blit(art_surf, (0, 0))

        # 슬림 상태 표시줄
        pygame.draw.rect(frame, (12, 10, 22), (0, self.art_h, self.art_w, self.bar_h))
        border_w = 2 if self.reels_hd else 1
        pygame.draw.line(frame, (46, 32, 58), (0, self.art_h), (self.art_w, self.art_h), border_w)
        pygame.draw.line(
            frame,
            (30, 22, 42),
            (0, self.art_h + self.bar_h - border_w),
            (self.art_w, self.art_h + self.bar_h - border_w),
            border_w,
        )

        pad_x = 24 if self.reels_hd else 10
        pad_y = 13 if self.reels_hd else 4
        snow_tag = " · snow" if stats["winter"] else ""
        if self.spot == "lotte":
            train_tag = " · line 2" if stats["train"] else ""
            left_txt = f"ttukseom -> jamsil   lotte tower · yunseul {stats['yunseul']:3d}{train_tag}{snow_tag}"
        else:
            train_tag = " · line 1" if stats["train"] else ""
            left_txt = f"nodeul -> yeouido   63 · yunseul {stats['yunseul']:3d}{train_tag}{snow_tag}"
        right_txt = "paused" if paused else f"seoul · {FPS} fps"

        frame.blit(self.font_ui.render(left_txt, True, (210, 160, 138)), (pad_x, self.art_h + pad_y))
        r_surf = self.font_ui.render(right_txt, True, (150, 128, 170))
        frame.blit(r_surf, (self.art_w - r_surf.get_width() - pad_x, self.art_h + pad_y))

        # 하단 실시간 타이핑 코드 영역 (아트 대비 정확히 2:1 높이)
        code_area = pygame.Surface((self.art_w, self.code_h))
        code_area.fill((8, 7, 15))

        typed_lines, active_idx, smooth_cursor_row = self.typer.get_typed_state(t)

        # 활성 타이핑 커서가 코드 패널의 약 72% 높이에 머물도록 부드럽게 자동 스크롤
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
                pygame.draw.rect(code_area, (20, 15, 34), (0, y - 2, self.art_w, self.line_h + 2))

            num_col = (156, 126, 176) if is_active else (74, 62, 92)
            ln_surf = self.font_code.render(f"{ln_num:3d}", True, num_col)
            code_area.blit(ln_surf, (self.num_x, y))

            end_x = self._blit_highlighted_code(code_area, txt, self.code_x, y)

            # 현재 타이핑 중인 끝단에 은은하게 숨 쉬는 웜 골드 커서
            if is_active:
                cursor_alpha = 0.68 + 0.32 * math.sin(t * 10.0)
                cw = 11 if self.reels_hd else 5
                ch = self.line_h - (6 if self.reels_hd else 3)
                cur_col = (
                    int(244 * cursor_alpha),
                    int(192 * cursor_alpha),
                    int(132 * cursor_alpha),
                )
                pygame.draw.rect(code_area, cur_col, (end_x + (3 if self.reels_hd else 1), y + 2, cw, ch))

        # 상/하단 부드러운 페이드 마스크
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
        seconds: float = 6.0,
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
            raw = pygame.image.tobytes(surf, "RGB")
            img = Image.frombytes("RGB", surf.get_size(), raw)
            # 이미 Bayer 디더링이 적용된 도트 아트이므로 추가 디더링 없이 팔레트 양자화
            quant = img.quantize(
                colors=max_colors,
                method=Image.Quantize.FASTOCTREE,
                dither=Image.Dither.NONE,
            )
            frames.append(quant)
            if (i + 1) % report_step == 0 or i + 1 == n_frames:
                pct = int(round((i + 1) * 100 / n_frames))
                print(f"  [GIF] {i + 1}/{n_frames} frames ({pct}%)", flush=True)

        duration_ms = max(20, int(round(1000.0 / float(fps))))
        frames[0].save(
            out,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return out

    def export_mp4(
        self,
        path: str | Path,
        seconds: float = 20.0,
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
            fade_out_start = max(0.0, seconds - 2.0)
            cmd += [
                "-ss", f"{audio_start:.2f}",
                "-t", f"{seconds:.2f}",
                "-i", str(audio_p),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-af", f"afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_start:.2f}:d=2.0",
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
        pygame.display.set_caption("Han River Sunset — 2:1 Live Code Typing")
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
                    elif event.key == pygame.K_l:
                        self.switch_spot("yeouido" if self.spot == "lotte" else "lotte")
                        t = 0.0
                    elif event.key == pygame.K_c:
                        self.show_code = not self.show_code
                        new_h = self.art_h + self.bar_h + self.code_h if self.show_code else self.art_h
                        screen = pygame.display.set_mode((self.art_w, new_h))
                    elif event.key == pygame.K_w:
                        self.scene.winter_mode = not self.scene.winter_mode
                    elif event.key == pygame.K_s:
                        out = Path(__file__).parent / "output" / f"hangang_{self.spot}_{shot_idx:02d}.png"
                        self.save_png(out, t)
                        print(f"[PNG 저장 완료] {out}")
                        shot_idx += 1
                    elif event.key == pygame.K_m:
                        out = Path(__file__).parent / "output" / f"hangang_{self.spot}_reels_20s.mp4"
                        print(f"[1080x1920 20초 릴스 MP4 렌더링 중: {self.spot}]")
                        hd_app = DotBloomApp(
                            spot=self.spot,
                            show_code=self.show_code,
                            winter_mode=self.scene.winter_mode,
                            reels_hd=True,
                        )
                        hd_app.export_mp4(out, seconds=20.0, fps=FPS)
                        print(f"[릴스 MP4 저장 완료] {out}")

            if not paused:
                t += dt

            frame = self.render_frame(t, paused=paused)
            screen.blit(frame, (0, 0))
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="서울 한강 노을 2:1 릴스 애니메이션 (실시간 코드 타이핑)")
    parser.add_argument("--spot", choices=("lotte", "yeouido"), default="lotte", help="한강 뷰 선택 (lotte / yeouido)")
    parser.add_argument("--preview", type=str, help="프리뷰 PNG 저장 경로")
    parser.add_argument("--gif", type=str, help="웹/블로그용 루프 GIF 저장 경로")
    parser.add_argument("--gif-fps", type=int, default=12, help="GIF 프레임레이트(기본 12fps)")
    parser.add_argument("--mp4", type=str, help="1080x1920 릴스 MP4 저장 경로")
    parser.add_argument("--audio", type=str, help="MP4에 합성할 로컬 오디오 파일")
    parser.add_argument("--audio-start", type=float, default=0.0, help="오디오 시작 지점(초)")
    parser.add_argument("--seconds", type=float, default=None, help="영상 길이(초, 기본 MP4 20초 / GIF 6초)")
    parser.add_argument("--time", type=float, default=8.4, help="프리뷰 시각(초)")
    parser.add_argument("--reels", action="store_true", help="1080x1920 Full HD 9:16 해상도로 렌더링")
    parser.add_argument("--art-only", action="store_true", help="하단 코드 패널 없이 아트만 출력")
    parser.add_argument("--winter", action="store_true", help="겨울 눈발 효과 활성화")
    args = parser.parse_args()

    use_reels_hd = args.reels or bool(args.mp4)
    app = DotBloomApp(
        spot=args.spot,
        show_code=not args.art_only,
        winter_mode=args.winter,
        reels_hd=use_reels_hd,
    )

    if args.preview:
        out = app.save_png(args.preview, t=args.time)
        print(f"Preview saved: {out}")
        pygame.quit()
        return

    if args.gif:
        gif_sec = args.seconds if args.seconds is not None else 6.0
        out = app.export_gif(args.gif, seconds=gif_sec, fps=max(1, args.gif_fps))
        print(f"GIF saved: {out}")
        pygame.quit()
        return

    if args.mp4:
        mp4_sec = args.seconds if args.seconds is not None else 20.0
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
