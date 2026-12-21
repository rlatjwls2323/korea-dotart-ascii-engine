"""
scene_hanriver_4seasons.py — 2K QHD(1440x2560, 288x184) 서울 한강 사계절 모핑 ASCII 릴스 (v3)
  - 3단 입체 서울 스카이라인: 다중 산 능선 + 비대칭 계단식·경사지붕·안테나 초고층 빌딩군 + 롯데월드타워 + 올림픽대교 스타일 사선 케이블 주탑!
  - 여유로운 24초 사계절 호흡 (계절당 6.0초: 4.4초 선명 감상 + 1.6초 부드러운 크로스페이드) + 씬 내부 계절 마이크로 타이틀
  - 우측 강변 벤치에 앉은 **고양이 + 사계절 맞춤 의상 & 디테일**:
      * Spring (봄 · 벚꽃)   : 벚꽃 머리핀 + 연노랑 봄 반다나 스카프 + 흩날리는 벚꽃잎 + 벤치 꽃잎
      * Summer (여름 · 녹음) : 밀짚 썬햇(민트 리본) + 시원한 스카이블루 바캉스 스카프 + 반딧불이
      * Autumn (가을 · 단풍) : 머스타드 니트 스웨터 + 와인색 머플러 + 바닥 낙엽 더미
      * Winter (겨울 · 첫눈) : 빨간 산타 모자(흰 방울) + 레드·크림 줄무늬 목도리·겨울 코트 + 하얀 입김!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import engine_core as ec


META: dict[str, Any] = {
    "title_kr": "서울 한강 사계절 모핑 & 고양이",
    "title_en": "4 SEASONS",
    "title_en2": "IN PYTHON",
    "sub_global": "PYTHON | 한강 사계절 모핑 & 고양이 2K 아스키아트",
    "sub_poster": "봄·여름·가을·겨울 한강과 벤치 고양이 · Python",
    "drop_t": 5.0,
    "seconds": 20.0,
    "cta_keyword": "seasons",
    "audio_recs": [
        "Cigarettes After Sex - Apocalypse",
        "wave to earth - seasons",
        "wave to earth - love.",
        "Joe Hisaishi - One Summer's Day (Piano)",
    ],
    "caption": (
        'Watching Seoul change across 4 seasons with a little cat 🐱🌸☀️🍁❄️\n'
        'Comment "seasons" and I\'ll send you the Python code!\n\n'
        "#asciiart #python #seoul #cat #creativecoding"
    ),
    "pinned_comment": (
        "52,992 ASCII chars · 4 seasons & 4 seasonal cat outfits in one pure Python script ✨\n"
        "Which outfit fits the cat best? Spring / Summer / Autumn / Winter? 👇"
    ),
}

COLS, ROWS = ec.COLS, ec.ROWS  # 288, 184
HORIZON = 96                   # 원경 수면 시작선
BANK_Y = 142                   # 강변 산책로 제방 시작선 (벤치+고양이가 시원하게 크게 보이도록!)
LAMP_X, LAMP_Y = 260, 88       # 우측 감성 공원 가로등

# 사계절 팔레트 (확실히 구분되는 색온도·하늘·조명·날씨!)
SEASONS = [
    {
        "name": "spring · sakura",
        "tag": "SPRING",
        "accent": (255, 178, 208),
        "sky": [
            (0.00, (0.16, 0.14, 0.34)),
            (0.32, (0.44, 0.25, 0.50)),
            (0.62, (0.82, 0.44, 0.60)),
            (0.86, (1.02, 0.70, 0.76)),
            (1.00, (1.10, 0.86, 0.82)),
        ],
        "sun_col": (1.20, 0.92, 0.82),
        "sun_glow": (0.38, 0.19, 0.26),
        "water_top": (0.58, 0.38, 0.52),
        "water_bot": (0.12, 0.10, 0.24),
        "foliage_dark": (0.38, 0.12, 0.25),
        "foliage_mid": (0.80, 0.40, 0.58),
        "foliage_hi": (1.04, 0.72, 0.86),
        "bldg_far": (0.24, 0.20, 0.38),
        "bldg_mid": (0.18, 0.16, 0.32),
        "tower_col": (0.32, 0.26, 0.46),
        "particle_col": (1.14, 0.70, 0.88),
        "snow_cover": 0.0,
        "leaf_pile": 0.0,
        "petal_pile": 1.0,
        "lamp_power": 0.68,
        "star_power": 0.18,
        "cloud_tint": (1.06, 0.78, 0.86),
    },
    {
        "name": "summer · golden",
        "tag": "SUMMER",
        "accent": (98, 240, 178),
        "sky": [
            (0.00, (0.03, 0.12, 0.30)),
            (0.32, (0.06, 0.30, 0.54)),
            (0.60, (0.16, 0.54, 0.64)),
            (0.84, (0.72, 0.76, 0.50)),
            (1.00, (1.08, 0.88, 0.46)),
        ],
        "sun_col": (1.24, 1.02, 0.54),
        "sun_glow": (0.38, 0.30, 0.10),
        "water_top": (0.14, 0.48, 0.54),
        "water_bot": (0.03, 0.12, 0.24),
        "foliage_dark": (0.04, 0.24, 0.14),
        "foliage_mid": (0.12, 0.56, 0.30),
        "foliage_hi": (0.46, 0.86, 0.46),
        "bldg_far": (0.12, 0.24, 0.38),
        "bldg_mid": (0.10, 0.18, 0.30),
        "tower_col": (0.18, 0.32, 0.46),
        "particle_col": (1.22, 1.08, 0.40),
        "snow_cover": 0.0,
        "leaf_pile": 0.0,
        "petal_pile": 0.0,
        "lamp_power": 0.60,
        "star_power": 0.12,
        "cloud_tint": (0.98, 0.98, 0.88),
    },
    {
        "name": "autumn · maple",
        "tag": "AUTUMN",
        "accent": (255, 162, 68),
        "sky": [
            (0.00, (0.08, 0.04, 0.20)),
            (0.28, (0.30, 0.10, 0.32)),
            (0.56, (0.72, 0.22, 0.26)),
            (0.82, (1.02, 0.48, 0.22)),
            (1.00, (1.16, 0.72, 0.30)),
        ],
        "sun_col": (1.26, 0.76, 0.32),
        "sun_glow": (0.46, 0.20, 0.08),
        "water_top": (0.68, 0.28, 0.18),
        "water_bot": (0.12, 0.06, 0.14),
        "foliage_dark": (0.38, 0.08, 0.05),
        "foliage_mid": (0.86, 0.28, 0.09),
        "foliage_hi": (1.12, 0.66, 0.18),
        "bldg_far": (0.24, 0.14, 0.26),
        "bldg_mid": (0.18, 0.11, 0.20),
        "tower_col": (0.30, 0.18, 0.28),
        "particle_col": (1.22, 0.50, 0.14),
        "snow_cover": 0.0,
        "leaf_pile": 1.0,
        "petal_pile": 0.0,
        "lamp_power": 0.96,
        "star_power": 0.40,
        "cloud_tint": (1.10, 0.58, 0.32),
    },
    {
        "name": "winter · first snow",
        "tag": "WINTER",
        "accent": (148, 220, 255),
        "sky": [
            (0.00, (0.02, 0.04, 0.13)),
            (0.36, (0.05, 0.10, 0.24)),
            (0.68, (0.11, 0.21, 0.42)),
            (0.90, (0.22, 0.35, 0.58)),
            (1.00, (0.40, 0.54, 0.76)),
        ],
        "sun_col": (0.88, 0.98, 1.18),
        "sun_glow": (0.10, 0.18, 0.36),
        "water_top": (0.14, 0.24, 0.44),
        "water_bot": (0.03, 0.06, 0.15),
        "foliage_dark": (0.18, 0.26, 0.42),
        "foliage_mid": (0.50, 0.64, 0.84),
        "foliage_hi": (0.86, 0.94, 1.08),
        "bldg_far": (0.13, 0.19, 0.34),
        "bldg_mid": (0.10, 0.15, 0.28),
        "tower_col": (0.18, 0.26, 0.44),
        "particle_col": (0.98, 1.06, 1.22),
        "snow_cover": 1.0,
        "leaf_pile": 0.0,
        "petal_pile": 0.0,
        "lamp_power": 1.38,
        "star_power": 1.0,
        "cloud_tint": (0.40, 0.52, 0.72),
    },
]


def _lerp_c(a: tuple[float, float, float], b: tuple[float, float, float], f: float) -> np.ndarray:
    return (1.0 - f) * np.array(a, dtype=np.float32) + f * np.array(b, dtype=np.float32)


def _eval_stops(stops: list[tuple[float, tuple[float, float, float]]], v: np.ndarray) -> np.ndarray:
    out = np.zeros((*v.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        v0, c0 = stops[i]
        v1, c1 = stops[i + 1]
        m = (v >= v0) & (v <= v1 if i == len(stops) - 2 else v < v1)
        if np.any(m):
            f = np.clip((v[m] - v0) / (v1 - v0 + 1e-6), 0.0, 1.0)
            f = 0.5 - 0.5 * np.cos(f * np.pi)
            out[m] = np.array(c0, np.float32) * (1.0 - f[:, None]) + np.array(c1, np.float32) * f[:, None]
    return out


def _draw_line_mask(mask: np.ndarray, x0: float, y0: float, x1: float, y1: float, thick: float = 0.8) -> None:
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2.0) + 2
    h, w = mask.shape
    for i in range(steps):
        u = i / float(max(1, steps - 1))
        px = x0 + (x1 - x0) * u
        py = y0 + (y1 - y0) * u
        ix, iy = int(round(px)), int(round(py))
        if thick <= 0.9:
            if 0 <= iy < h and 0 <= ix < w:
                mask[iy, ix] = True
        else:
            r = int(math.ceil(thick))
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if ox * ox + oy * oy <= thick * thick:
                        ny, nx = iy + oy, ix + ox
                        if 0 <= ny < h and 0 <= nx < w:
                            mask[ny, nx] = True


def build_hanriver_4seasons() -> dict[str, Any]:
    """입체 다중 레이어 서울 스카이라인 + 사선 케이블 대교 + 강변 고목 + 벤치 지오메트리."""
    rng = np.random.default_rng(20261224)
    yy, xx = np.mgrid[0:ROWS, 0:COLS]

    # 1) 다중 산 능선 (북한산·아차산 겹겹이 대각선 리듬!)
    ridge_far = 79.0 - 9.5 * np.exp(-((xx[0] - 246.0) / 56.0) ** 2) - 6.0 * np.exp(-((xx[0] - 118.0) / 42.0) ** 2) + 2.8 * np.sin(xx[0] * 0.045)
    ridge_near = 85.0 - 5.2 * np.exp(-((xx[0] - 150.0) / 38.0) ** 2) - 4.0 * np.exp(-((xx[0] - 266.0) / 44.0) ** 2) + 2.2 * np.cos(xx[0] * 0.068)
    m_ridge_far = (yy >= ridge_far[None, :]) & (yy < HORIZON)
    m_ridge_near = (yy >= ridge_near[None, :]) & (yy < HORIZON)

    # 2) 다층·비대칭 서울 초고층 빌딩군 (계단식·사선 지붕·유리 커튼월·첨탑·옥상 전광판!)
    # kind: 0=빈칸, 1=원경 빌딩, 2=중경 빌딩, 3=롯데월드타워, 4=옥상 지붕 눈/하이라이트
    bldg_map = np.zeros((ROWS, COLS), dtype=np.int32)
    bldg_win = np.zeros((ROWS, COLS), dtype=bool)
    bldg_win_warm = np.zeros((ROWS, COLS), dtype=bool)
    bldg_accent = np.zeros((ROWS, COLS), dtype=bool)  # 수직 네온/LED 라인
    roof_edge = np.zeros((ROWS, COLS), dtype=bool)

    def add_bldg(x0: int, x1: int, y_top: int, layer: int, style: str = "step", spire: int = 0, vert_led: bool = False) -> None:
        w = x1 - x0
        if w < 4:
            return
        for ry in range(y_top, HORIZON):
            # 건물 형태 다양화 (수평 네모 반복 탈피!)
            xl, xr = x0, x1
            if style == "slant_l":
                if ry < y_top + 9:
                    xl = x0 + int((y_top + 9 - ry) * (w * 0.72) / 9.0)
            elif style == "slant_r":
                if ry < y_top + 9:
                    xr = x1 - int((y_top + 9 - ry) * (w * 0.72) / 9.0)
            elif style == "step":
                if ry < y_top + 6:
                    xl, xr = x0 + max(1, w // 4), x1 - max(1, w // 4)
                elif ry < y_top + 13:
                    xl, xr = x0 + max(1, w // 9), x1 - max(1, w // 9)
            elif style == "arch":
                if ry < y_top + 7:
                    f = (y_top + 7 - ry) / 7.0
                    inset = int(round((w * 0.45) * (1.0 - math.sqrt(max(0.0, 1.0 - f * f)))))
                    xl, xr = x0 + inset, x1 - inset
            elif style == "twin":
                if ry < y_top + 10:
                    mid = (x0 + x1) // 2
                    bldg_map[ry, x0 : mid - 1] = layer
                    bldg_map[ry, mid + 2 : x1] = layer
                    continue
            if xr > xl:
                bldg_map[ry, max(0, xl) : min(COLS, xr)] = layer
                if ry == y_top:
                    roof_edge[ry, max(0, xl) : min(COLS, xr)] = True
        # 첨탑 안테나
        if spire > 0:
            xm = (x0 + x1) // 2
            for sy in range(max(4, y_top - spire), y_top):
                bldg_map[sy, xm] = layer
            if y_top - spire >= 4:
                bldg_accent[y_top - spire, xm] = True
        # 유리 창문 패턴 (세로 커튼월 / 수평 오피스 띠 / 따뜻한 주거 창 혼합)
        if style == "slant_l" or style == "slant_r" or vert_led:
            for wy in range(y_top + 4, HORIZON - 2, 2):
                for wx in range(x0 + 2, x1 - 2, 2):
                    if bldg_map[wy, wx] == layer and rng.random() < (0.48 if layer == 2 else 0.36):
                        bldg_win[wy, wx] = True
                        if rng.random() < 0.35:
                            bldg_win_warm[wy, wx] = True
            if vert_led:
                for edge_x in (x0 + 1, x1 - 2):
                    for wy in range(y_top + 3, HORIZON - 4):
                        if bldg_map[wy, edge_x] == layer:
                            bldg_accent[wy, edge_x] = True
        else:
            for wy in range(y_top + 3, HORIZON - 2, 3):
                lit_band = rng.random() < 0.72
                for wx in range(x0 + 2, x1 - 2, 3):
                    if lit_band and bldg_map[wy, wx] == layer and rng.random() < 0.65:
                        bldg_win[wy, wx : min(x1 - 1, wx + 2)] = True
                        bldg_win_warm[wy, wx : min(x1 - 1, wx + 2)] = True

    # 원경 레이어 (부드럽게 상승하는 비대칭 도시 스카이라인)
    far_specs = [
        (74, 88, 76, "step", 4, False),
        (92, 108, 69, "slant_r", 0, False),
        (114, 129, 64, "arch", 7, False),
        (134, 151, 56, "step", 10, True),
        (156, 174, 52, "slant_l", 6, False),
        (202, 220, 48, "twin", 8, True),   # 여의도 파크원·트레이드타워 감성!
        (225, 244, 58, "slant_r", 6, False),
        (248, 266, 62, "step", 5, False),
        (268, 286, 68, "arch", 0, False),
    ]
    for x0, x1, yt, st, sp, vl in far_specs:
        add_bldg(x0, x1, yt, layer=1, style=st, spire=sp, vert_led=vl)

    # 중경 레이어 (더 입체적이고 높낮이 리듬이 극적인 빌딩군!)
    mid_specs = [
        (82, 95, 79, "slant_l", 0, False),
        (102, 118, 73, "step", 5, True),
        (124, 138, 78, "flat", 0, False),
        (146, 162, 66, "slant_r", 0, True),
        (210, 226, 63, "step", 6, True),
        (232, 248, 71, "slant_l", 4, False),
        (254, 272, 74, "step", 0, False),
    ]
    for x0, x1, yt, st, sp, vl in mid_specs:
        add_bldg(x0, x1, yt, layer=2, style=st, spire=sp, vert_led=vl)

    # 3) 롯데월드타워 (x=186 중심, y=14..96 — 압도적인 수직 존재감 + 사선 유리 리브 + 정상 V자 틈!)
    tx_c = 186.0
    t_top, t_bot = 14, HORIZON
    tower_mask = np.zeros((ROWS, COLS), dtype=bool)
    tower_rib = np.zeros((ROWS, COLS), dtype=bool)
    tower_win = np.zeros((ROWS, COLS), dtype=bool)
    for ry in range(t_top, t_bot):
        u = (ry - t_top) / float(t_bot - t_top)
        hw = 2.6 + 10.6 * (u ** 0.86)
        xl, xr = int(round(tx_c - hw)), int(round(tx_c + hw))
        tower_mask[ry, xl : xr + 1] = True
        if ry < t_top + 11:
            tower_mask[ry, int(round(tx_c))] = False
        # 우아한 대각선 외벽 유리 리브!
        tower_rib[ry, xl] = True
        tower_rib[ry, xr] = True
        if ry % 4 == 0:
            tower_rib[ry, xl : xr + 1] = True
        if ry >= t_top + 6 and ry % 2 == 0:
            for wx in range(xl + 2, xr - 1, 2):
                if rng.random() < 0.52:
                    tower_win[ry, wx] = True

    # 4) 올림픽대교 스타일 사선 케이블 주탑 + 원근 대교 (수평 단조로움 완전 탈피!)
    pylon_mask = np.zeros((ROWS, COLS), dtype=bool)
    cable_mask = np.zeros((ROWS, COLS), dtype=bool)
    # 대교 주탑(x=108 중심, 높이 y=46..93 역V자 경사 주탑 + 대칭 사선 강철 케이블 14가닥!)
    px_c, py_top, py_bot = 108.0, 44.0, 94.0
    _draw_line_mask(pylon_mask, px_c - 6.0, py_bot, px_c, py_top, thick=1.1)
    _draw_line_mask(pylon_mask, px_c + 6.0, py_bot, px_c, py_top, thick=1.1)
    _draw_line_mask(pylon_mask, px_c - 3.6, 72.0, px_c + 3.6, 72.0, thick=0.9)
    for k in range(1, 8):
        dx = 10.0 + k * 7.8
        cy0 = py_top + k * 2.1
        _draw_line_mask(cable_mask, px_c, cy0, px_c - dx, 92.0, thick=0.45)
        _draw_line_mask(cable_mask, px_c, cy0, px_c + dx, 92.0, thick=0.45)

    # 5) 좌측 히어로 강변 고목 (아치형으로 뻗은 굵은 줄기 + 풍성한 회화적 잎 군집)
    trunk_mask = np.zeros((ROWS, COLS), dtype=bool)
    canopy_val = np.zeros((ROWS, COLS), dtype=np.float32)

    def draw_branch(x0: float, y0: float, x1: float, y1: float, r0: float, r1: float) -> None:
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2.5) + 4
        for i in range(steps):
            u = i / float(max(1, steps - 1))
            bx = x0 + (x1 - x0) * u + math.sin(u * math.pi) * (2.6 if y1 < y0 - 20 else 0.8)
            by = y0 + (y1 - y0) * u
            rad = r0 + (r1 - r0) * u
            ix0, ix1 = max(0, int(bx - rad - 1)), min(COLS, int(bx + rad + 2))
            iy0, iy1 = max(0, int(by - rad - 1)), min(ROWS, int(by + rad + 2))
            sy, sx = np.mgrid[iy0:iy1, ix0:ix1]
            trunk_mask[iy0:iy1, ix0:ix1] |= ((sx - bx) ** 2 + (sy - by) ** 2) <= rad * rad

    draw_branch(40, 148, 48, 92, 5.2, 3.2)
    draw_branch(48, 92, 56, 60, 3.2, 1.9)
    draw_branch(50, 82, 88, 50, 2.3, 0.85)
    draw_branch(46, 78, 16, 52, 2.1, 0.85)
    draw_branch(56, 60, 114, 38, 1.7, 0.65)
    draw_branch(56, 60, 40, 30, 1.5, 0.65)
    draw_branch(72, 60, 96, 56, 1.1, 0.55)
    draw_branch(32, 60, 12, 34, 1.2, 0.55)

    # 겨울에 잎이 떨어지고 드러나는 유기적인 곡선 잔가지 (올림픽대교 주탑 시야 깔끔하게 확보!)
    twig_mask = np.zeros((ROWS, COLS), dtype=bool)
    twig_specs = [
        (40, 30, 26, 20, 0.7), (40, 30, 52, 17, 0.7), (40, 30, 46, 24, 0.5),
        (56, 60, 66, 36, 0.8), (66, 36, 60, 20, 0.6), (66, 36, 80, 23, 0.6),
        (88, 50, 102, 30, 0.7), (88, 50, 110, 42, 0.6), (88, 50, 84, 32, 0.6),
        (114, 38, 130, 28, 0.6), (114, 38, 130, 40, 0.5),
        (72, 60, 92, 68, 0.5), (96, 56, 100, 48, 0.5),
        (32, 60, 18, 68, 0.6), (16, 52, 6, 46, 0.6), (16, 52, 10, 60, 0.5),
        (12, 34, 6, 24, 0.5), (12, 34, 24, 26, 0.5),
        (50, 82, 68, 75, 0.6), (46, 78, 28, 74, 0.6),
        (72, 58, 74, 42, 0.55),
    ]
    for tx0, ty0, tx1, ty1, tt in twig_specs:
        # 미세한 유기적 곡선(자연스러운 나뭇가지 굴곡!)
        mx = (tx0 + tx1) * 0.5 + (ty0 - ty1) * 0.08
        my = (ty0 + ty1) * 0.5 - 1.6
        _draw_line_mask(twig_mask, tx0, ty0, mx, my, thick=tt)
        _draw_line_mask(twig_mask, mx, my, tx1, ty1, thick=max(0.45, tt * 0.85))

    # 물리적으로 가지 '윗면'에만 쌓이는 눈꽃 선 (기둥 윗부분 y<82, 가파른 줄기 측면 제외!)
    all_wood = trunk_mask | twig_mask
    wood_snow_cap = np.zeros((ROWS, COLS), dtype=bool)
    wood_snow_cap[1:, :] = all_wood[1:, :] & (~all_wood[:-1, :]) & (yy[1:, :] < 84)
    # 굵은 수직 줄기 왼쪽 벽면 대신 위쪽 가지 윗면에 부드럽게 얹히도록 정제
    wood_snow_cap &= ~(trunk_mask & (yy > 64) & (xx < 52))

    clusters = [
        (28, 38, 26, 14), (56, 28, 30, 15), (92, 34, 28, 14),
        (120, 44, 22, 11), (20, 56, 22, 11), (70, 52, 25, 12),
        (108, 58, 18, 9), (138, 50, 13, 8), (42, 66, 17, 8),
    ]
    noise_f = (
        0.42 * np.sin(xx * 0.34 + yy * 0.24)
        + 0.30 * np.cos(xx * 0.72 - yy * 0.56)
        + 0.28 * rng.uniform(-1.0, 1.0, (ROWS, COLS))
    ).astype(np.float32)

    for cx, cy, rx, ry in clusters:
        d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        local = np.clip(1.0 - d + noise_f * 0.46, 0.0, 1.0)
        canopy_val = np.maximum(canopy_val, local)
    canopy_val = np.where((noise_f < -0.52) & (canopy_val < 0.74), 0.0, canopy_val)

    # 겨울 꼬마전구는 잎 더미가 아니라 실제 '앙상한 가지/잔가지 위'에만 예쁘게 걸리도록 배치!
    fairy_pts: list[tuple[int, int]] = []
    f_ys, f_xs = np.nonzero(all_wood & (yy >= 18) & (yy <= 86))
    if len(f_ys) > 0:
        pick = rng.choice(len(f_ys), size=min(36, len(f_ys)), replace=False)
        fairy_pts = [(int(f_ys[i]), int(f_xs[i])) for i in pick]

    # 6) 구름 & 파티클 & 별 & 바닥 잎/꽃잎 더미 시드
    cloud_mask = np.zeros((HORIZON, COLS), dtype=np.float32)
    for cx, cy, rx, ry in [(78, 22, 34, 5), (228, 28, 42, 6), (146, 46, 26, 4), (36, 16, 22, 4)]:
        y0, y1 = max(0, cy - ry - 2), min(HORIZON, cy + ry + 2)
        x0, x1 = max(0, cx - rx - 2), min(COLS, cx + rx + 2)
        sy, sx = np.mgrid[y0:y1, x0:x1]
        d = ((sx - cx) / rx) ** 2 + ((sy - cy) / ry) ** 2
        cloud_mask[y0:y1, x0:x1] = np.maximum(cloud_mask[y0:y1, x0:x1], np.clip(1.0 - d + 0.22 * np.sin(sx * 0.19), 0.0, 1.0))

    n_p = 280
    p_x0 = rng.uniform(0, COLS, n_p).astype(np.float32)
    p_y0 = rng.uniform(0, BANK_Y + 34, n_p).astype(np.float32)
    p_vx = rng.uniform(4.0, 12.0, n_p).astype(np.float32)
    p_vy = rng.uniform(3.8, 10.8, n_p).astype(np.float32)
    p_ph = rng.uniform(0, ec.TAU, n_p).astype(np.float32)

    n_s = 100
    st_r = rng.integers(3, 62, n_s)
    st_c = rng.integers(6, COLS - 6, n_s)
    st_ph = rng.uniform(0, ec.TAU, n_s).astype(np.float32)

    # 제방 바닥에 쌓인 꽃잎/낙엽 점 180개
    n_gr = 180
    gr_r = rng.integers(BANK_Y + 2, ROWS - 2, n_gr)
    gr_c = rng.integers(4, COLS - 4, n_gr)

    return {
        "m_ridge_far": m_ridge_far, "m_ridge_near": m_ridge_near,
        "bldg_map": bldg_map, "bldg_win": bldg_win, "bldg_win_warm": bldg_win_warm,
        "bldg_accent": bldg_accent, "roof_edge": roof_edge,
        "tower_mask": tower_mask, "tower_rib": tower_rib, "tower_win": tower_win, "tx_c": tx_c,
        "pylon_mask": pylon_mask, "cable_mask": cable_mask, "px_c": px_c,
        "trunk_mask": trunk_mask, "twig_mask": twig_mask, "wood_snow_cap": wood_snow_cap,
        "canopy_val": canopy_val, "fairy_pts": fairy_pts,
        "cloud_mask": cloud_mask,
        "p_x0": p_x0, "p_y0": p_y0, "p_vx": p_vx, "p_vy": p_vy, "p_ph": p_ph,
        "st_r": st_r, "st_c": st_c, "st_ph": st_ph,
        "gr_r": gr_r, "gr_c": gr_c,
    }


def _draw_bench_cat(
    char_buf: np.ndarray,
    rgb_buf: np.ndarray,
    seat_y: int,
    cat_cx: int,
    season_idx: int,
    t: float,
) -> None:
    """우측 벤치 위에 앉은 통통하고 귀여운 치즈태비 고양이 + 계절별 맞춤 의상 (5x9 셀 비율 1.8:1 보정!).
    - Spring(0): 연노랑 봄 반다나 스카프 + 귀 옆 핑크 벚꽃 핀
    - Summer(1): 노란 밀짚 썬햇(민트 리본) + 시원한 스카이블루 바캉스 스카프
    - Autumn(2): 머스타드 니트 스웨터 + 와인색 머플러 (바람에 살짝 흔들림)
    - Winter(3): 빨간 산타 모자(흰 털·방울) + 레드·크림 줄무늬 목도리·겨울 코트 + 하얀 입김!
    """
    ry0, ry1 = max(0, seat_y - 24), min(ROWS, seat_y + 4)
    rx0, rx1 = max(0, cat_cx - 28), min(COLS, cat_cx + 28)
    yy, xx = np.mgrid[ry0:ry1, rx0:rx1]

    def put_pix(y: int, x: int, g_idx: int, col: tuple[float, float, float]) -> None:
        if 0 <= y < ROWS and 0 <= x < COLS:
            char_buf[y, x] = g_idx
            rgb_buf[y, x] = np.array(col, dtype=np.float32)

    fur_base = np.array([1.02, 0.72, 0.42], dtype=np.float32)
    fur_dark = np.array([0.66, 0.36, 0.18], dtype=np.float32)
    fur_cream = np.array([1.16, 1.04, 0.88], dtype=np.float32)

    # 5x9 글자 비율(세로가 가로의 1.8배!)을 보정한 둥글고 통통한 앉은 고양이 실루엣
    breath = 0
    head_y = seat_y - 10 - breath
    head_x = cat_cx - 3

    # 1) 통통한 배/몸통 (가로 폭 넓게, 높이 아담하게!)
    body = (((xx - (cat_cx + 2)) / 13.8) ** 2 + ((yy - (seat_y - 3.6)) / 5.4) ** 2) <= 1.0
    chest = (((xx - (cat_cx - 4.5)) / 5.6) ** 2 + ((yy - (seat_y - 3.0)) / 3.8) ** 2) <= 1.0
    stripe = (np.sin((yy - seat_y) * 1.4 + (xx - cat_cx) * 0.28) > 0.52) & (~chest)
    sub_c = char_buf[ry0:ry1, rx0:rx1]
    sub_r = rgb_buf[ry0:ry1, rx0:rx1]

    sub_c[body] = 9  # '#'
    sub_r[body] = fur_base
    sub_r[body & stripe] = fur_dark
    sub_r[body & chest] = fur_cream

    # 앞발 2개 (벤치 위에 톡 올려놓은 둥근 발)
    for fx in (cat_cx - 9, cat_cx - 2):
        for dx_f in range(4):
            put_pix(seat_y, fx + dx_f, 9, tuple(fur_cream))
            put_pix(seat_y + 1, fx + dx_f, 8, tuple(fur_cream * 0.90))

    # 2) 실시간 살랑거리는 꼬리 (오른쪽 바깥으로 동그랗게 말린 S자!)
    sway = math.sin(t * 2.6) * 3.0
    for i in range(16):
        u = i / 15.0
        tx = int(round(cat_cx + 14.0 + u * 8.0 + math.sin(u * math.pi) * (3.2 + sway * u)))
        ty = int(round(seat_y - 0.5 - u * 7.8))
        t_col = fur_dark if (i // 3) % 2 == 1 else fur_base
        for ox in (0, 1, 2):
            put_pix(ty, tx + ox, 9, tuple(t_col))

    # 3) 계절별 몸통 의상 (가을 머스타드 스웨터 / 겨울 버건디·크림 겨울 코트!)
    if season_idx == 2:
        sw_m = body & (yy >= seat_y - 7) & (yy <= seat_y - 1)
        knit = ((xx + yy) % 2 == 0) & sw_m
        sub_c[sw_m] = 9
        sub_r[sw_m] = np.array([1.08, 0.72, 0.14], np.float32)
        sub_r[knit] = np.array([0.82, 0.46, 0.08], np.float32)
    elif season_idx == 3:
        ct_m = body & (yy >= seat_y - 7) & (yy <= seat_y - 1)
        trim = ct_m & ((yy == seat_y - 1) | (yy == seat_y - 7))
        sub_c[ct_m] = 9
        sub_r[ct_m] = np.array([0.98, 0.18, 0.24], np.float32)
        sub_r[trim] = np.array([1.18, 1.18, 1.22], np.float32)

    # 4) 동글동글한 얼굴 (가로 10.5, 세로 3.8 -> 1.8배 비율 반영 시 완벽한 원형!)
    head = (((xx - head_x) / 10.5) ** 2 + ((yy - head_y) / 3.8) ** 2) <= 1.0
    sub_c[head] = 9
    sub_r[head] = fur_base
    # 뾰족한 고양이 귀 2개 (가로 넓게 세로 아담하게!)
    for ex_off in (-7, 6):
        for dy_e in range(1, 4):
            hw_e = max(0, 4 - dy_e)
            for dx_e in range(-hw_e, hw_e + 1):
                is_inner = (dy_e <= 2) and (abs(dx_e) <= 1)
                col_e = (1.10, 0.68, 0.72) if is_inner else tuple(fur_dark if dy_e == 3 else fur_base)
                put_pix(head_y - 2 - dy_e, head_x + ex_off + dx_e, 8, col_e)

    # 반짝이는 동그란 눈(깜빡임 애니메이션!) + 분홍 코 + 수염!
    blink = math.sin(t * 1.15) > 0.96
    for ex_d in (-5, 3):
        if blink:
            put_pix(head_y, head_x + ex_d, ec.IDX_DASH, (0.14, 0.10, 0.10))
            put_pix(head_y, head_x + ex_d + 1, ec.IDX_DASH, (0.14, 0.10, 0.10))
        else:
            put_pix(head_y, head_x + ex_d, ec.IDX_AT, (0.08, 0.06, 0.06))
            put_pix(head_y, head_x + ex_d + 1, ec.IDX_AT, (0.08, 0.06, 0.06))
            put_pix(head_y - 1, head_x + ex_d, ec.IDX_DOT, (1.20, 1.20, 1.22))
    put_pix(head_y + 1, head_x - 1, ec.IDX_STAR, (1.12, 0.56, 0.64))
    put_pix(head_y + 1, head_x, ec.IDX_STAR, (1.12, 0.56, 0.64))
    # 볼 양옆 얇은 수염
    for wx_d in (-13, -12, -11, 10, 11, 12):
        put_pix(head_y + 1, head_x + wx_d, ec.IDX_DASH, (1.04, 0.98, 0.90))

    # 5) 목 악세서리(스카프/머플러) + 머리 위 계절별 모자·핀!
    neck_y = head_y + 3
    flutter = 1 if math.sin(t * 3.4) > 0.2 else 0
    if season_idx == 0:  # SPRING: 연노랑 봄 반다나 + 오른쪽 귀 옆 핑크 벚꽃 핀!
        for sx_d in range(-9, 10):
            put_pix(neck_y, head_x + sx_d, 9, (1.24, 1.08, 0.34))
        for sx_d in range(-5, 3):
            put_pix(neck_y + 1, head_x + sx_d, 8, (1.20, 0.96, 0.28))
        for sx_d in range(-2, 1):
            put_pix(neck_y + 2, head_x + sx_d, 8, (1.14, 0.88, 0.22))
        # 크고 선명한 핑크 벚꽃 핀 (오른쪽 귀 앞!)
        for fy_p, fx_p in ((0, -2), (0, -1), (0, 1), (0, 2), (-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)):
            put_pix(head_y - 3 + fy_p, head_x + 6 + fx_p, ec.IDX_STAR, (1.38, 0.66, 0.92))
        put_pix(head_y - 3, head_x + 6, ec.IDX_AT, (1.30, 1.18, 0.42))

    elif season_idx == 1:  # SUMMER: 넓은 노란 밀짚 썬햇(민트 리본) + 스카이블루 바캉스 스카프!
        for sx_d in range(-9, 10):
            put_pix(neck_y, head_x + sx_d, 9, (0.34, 1.00, 1.22))
        for ti in (1, 2):
            put_pix(neck_y + ti, head_x + 7 + ti + flutter, 8, (0.28, 0.90, 1.16))
            put_pix(neck_y + ti, head_x + 8 + ti + flutter, 8, (0.28, 0.90, 1.16))
        hat_y = head_y - 3
        for hx_d in range(-15, 16):
            put_pix(hat_y, head_x + hx_d, 8, (1.22, 1.00, 0.44))
        for hx_d in range(-9, 10):
            put_pix(hat_y - 1, head_x + hx_d, 9, (0.22, 1.10, 0.88))  # 민트 리본!
        for hy_d, hw_h in ((2, 8), (3, 6)):
            for hx_d in range(-hw_h, hw_h + 1):
                put_pix(hat_y - hy_d, head_x + hx_d, 9, (1.26, 1.06, 0.48))

    elif season_idx == 2:  # AUTUMN: 와인색 포근한 머플러(바람에 날리는 꼬리!)
        for sx_d in range(-10, 11):
            col_s = (1.02, 0.18, 0.30) if (sx_d // 2) % 2 == 0 else (0.76, 0.12, 0.22)
            put_pix(neck_y, head_x + sx_d, 9, col_s)
        for ti in (1, 2, 3):
            for ox in (0, 1, 2):
                put_pix(neck_y + ti, head_x + 7 + ti + flutter + ox, 8, (0.98, 0.18, 0.28))

    elif season_idx == 3:  # WINTER: 빨간 산타 모자(흰 털·방울) + 레드·크림 줄무늬 목도리 + 하얀 입김!
        for sx_d in range(-10, 11):
            col_s = (1.22, 1.22, 1.26) if (sx_d // 2) % 2 == 0 else (1.22, 0.20, 0.26)
            put_pix(neck_y, head_x + sx_d, 9, col_s)
        for ti in (1, 2, 3):
            c_t = (1.22, 1.22, 1.26) if ti % 2 == 0 else (1.22, 0.20, 0.26)
            for ox in (0, 1, 2):
                put_pix(neck_y + ti, head_x + 7 + ti + flutter + ox, 8, c_t)
        hat_y = head_y - 3
        for hx_d in range(-10, 11):
            put_pix(hat_y, head_x + hx_d, ec.IDX_AT, (1.22, 1.24, 1.30))
        for row_h, (l_off, r_off) in ((1, (-8, 8)), (2, (-5, 9)), (3, (-1, 11))):
            for hx_d in range(l_off, r_off + 1):
                put_pix(hat_y - row_h, head_x + hx_d, 9, (1.28, 0.18, 0.24))
        for by_p, bx_p in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)):
            put_pix(hat_y - 2 + by_p, head_x + 11 + bx_p, ec.IDX_AT, (1.24, 1.26, 1.32))
        u_bp = (t * 0.65) % 1.0
        bp_x = int(round(head_x - 13 - u_bp * 10.0))
        bp_y = int(round(head_y - u_bp * 3.5))
        if u_bp < 0.78:
            br_p = math.sin(u_bp / 0.78 * math.pi) * 0.94
            put_pix(bp_y, bp_x, ec.IDX_CIRCLE if u_bp < 0.45 else ec.IDX_DOT, (0.94 * br_p, 1.02 * br_p, 1.18 * br_p))


class HanRiver4SeasonsScene:
    def __init__(self, drop_t: float = 5.0, cycle_sec: float = 20.0) -> None:
        self.drop_t = float(drop_t)
        self.cycle_sec = float(cycle_sec)  # 계절당 5.0초 (3.65초 선명 감상 + 1.35초 모핑!)
        self.data = build_hanriver_4seasons()
        self.yy, self.xx = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)

    def _season_blend(self, t: float) -> tuple[dict[str, Any], dict[str, Any], float, int]:
        seg = self.cycle_sec / 4.0  # 6.0초
        pos = (t % self.cycle_sec) / seg
        idx = int(pos) % 4
        nxt = (idx + 1) % 4
        frac = pos - int(pos)
        # 앞 4.4초(0..0.73)는 한 계절을 뚜렷하게 감상, 뒤 1.6초 동안 다음 계절로 서서히 용해!
        morph = float(ec.smoothstep(0.73, 1.00, frac))
        return SEASONS[idx], SEASONS[nxt], morph, idx

    def _blend_dict(self, s0: dict[str, Any], s1: dict[str, Any], f: float) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in ("sun_col", "sun_glow", "water_top", "water_bot", "foliage_dark", "foliage_mid", "foliage_hi", "bldg_far", "bldg_mid", "tower_col", "particle_col", "cloud_tint"):
            out[k] = _lerp_c(s0[k], s1[k], f)
        for k in ("snow_cover", "leaf_pile", "petal_pile", "lamp_power", "star_power"):
            out[k] = float((1.0 - f) * s0[k] + f * s1[k])
        return out

    def render_ascii_buffers(self, t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        s0, s1, mf, s_idx = self._season_blend(t)
        active_s_idx = s_idx if mf < 0.5 else (s_idx + 1) % 4
        pal = self._blend_dict(s0, s1, mf)
        d = self.data

        char_buf = np.zeros((ROWS, COLS), dtype=np.int32)
        rgb_buf = np.zeros((ROWS, COLS, 3), dtype=np.float32)

        # 1) 하늘 + 석양/겨울 초승달 + 흐르는 구름
        v_sky = np.clip(self.yy[:HORIZON] / float(HORIZON), 0.0, 1.0)
        sky = _eval_stops(s0["sky"], v_sky) * (1.0 - mf) + _eval_stops(s1["sky"], v_sky) * mf

        sun_x, sun_y = 148.0, 74.0
        sun_vis = float(1.0 - pal["snow_cover"] * 0.90)
        dist_s = np.sqrt((self.xx[:HORIZON] - sun_x) ** 2 + (self.yy[:HORIZON] - sun_y) ** 2)
        if sun_vis > 0.05:
            sky += (pal["sun_glow"] * sun_vis)[None, None, :] * np.exp(-(dist_s / 34.0) ** 2)[:, :, None]
            sky += (pal["sun_col"] * 0.48 * sun_vis)[None, None, :] * np.exp(-(dist_s / 11.5) ** 2)[:, :, None]
        disc = (dist_s <= 6.0) & (sun_vis > 0.25)
        sky[disc] = np.maximum(sky[disc], pal["sun_col"])

        cm = np.roll(d["cloud_mask"], int(round(t * 2.2)) % COLS, axis=1)
        sky = sky * (1.0 - cm[:, :, None] * 0.34) + pal["cloud_tint"][None, None, :] * (cm[:, :, None] * 0.40)

        sky_lum = 0.299 * sky[:, :, 0] + 0.587 * sky[:, :, 1] + 0.114 * sky[:, :, 2]
        char_sky = np.clip((sky_lum * 6.0).astype(np.int32), 1, 6)
        char_sky[cm > 0.32] = np.clip(char_sky[cm > 0.32] + 1, 2, 7)
        char_sky[disc] = ec.IDX_AT
        char_buf[:HORIZON] = char_sky
        rgb_buf[:HORIZON] = sky

        if pal["star_power"] > 0.05:
            tw_s = (0.55 + 0.45 * np.sin(t * 2.6 + d["st_ph"])) * pal["star_power"]
            for sr, sc, sb in zip(d["st_r"], d["st_c"], tw_s):
                if sb > 0.18:
                    char_buf[sr, sc] = ec.IDX_STAR if sb > 0.62 else ec.IDX_DOT
                    rgb_buf[sr, sc] = np.maximum(rgb_buf[sr, sc], np.array([0.84, 0.92, 1.14], np.float32) * sb)
            if pal["snow_cover"] > 0.20:
                mx, my = 240, 26
                dm_out = np.sqrt((self.xx[:56] - mx) ** 2 + (self.yy[:56] - my) ** 2)
                dm_cut = np.sqrt((self.xx[:56] - (mx - 3.6)) ** 2 + (self.yy[:56] - (my - 1.6)) ** 2)
                moon_m = (dm_out <= 7.2) & (dm_cut >= 6.4)
                halo_m = np.exp(-(dm_out / 16.0) ** 2) * 0.28 * pal["snow_cover"]
                rgb_buf[:56] += np.array([0.62, 0.78, 1.05], np.float32)[None, None, :] * halo_m[:, :, None]
                char_buf[:56][moon_m] = ec.IDX_AT
                rgb_buf[:56][moon_m] = np.array([0.98, 1.04, 1.18], np.float32) * pal["snow_cover"]

        # 2) 한강 수면 + 섬세한 수평 윤슬 + 롯데월드타워·사선 케이블 주탑 반영
        wy = self.yy[HORIZON:BANK_Y]
        wx = self.xx[HORIZON:BANK_Y]
        wv = np.clip((wy - HORIZON) / float(BANK_Y - HORIZON), 0.0, 1.0)
        water = pal["water_top"][None, None, :] * (1.0 - wv[:, :, None]) + pal["water_bot"][None, None, :] * wv[:, :, None]

        rip_a = 0.5 + 0.5 * np.sin(wy * 1.45 - t * 3.1 + np.sin(wx * 0.09 + wy * 0.14) * 1.1)
        rip_b = 0.5 + 0.5 * np.cos(wx * 0.26 - t * 1.8 + wy * 0.92)
        rip_mask = (rip_a * rip_b) ** 1.6
        sun_col_y = np.exp(-((wx - sun_x) / (11.0 + wv * 40.0)) ** 2) * (0.35 + 0.65 * (1.0 - wv * 0.65))
        yunseul = sun_col_y * (0.16 + 1.12 * rip_mask) * (0.45 + 0.55 * sun_vis)
        water += pal["sun_col"][None, None, :] * yunseul[:, :, None] * 0.60

        tx_ref = np.exp(-((wx - d["tx_c"]) / (3.8 + wv * 10.0)) ** 2) * (0.20 + 0.45 * rip_mask)
        water += np.array([0.84, 0.80, 0.98], np.float32)[None, None, :] * tx_ref[:, :, None] * 0.34
        py_ref = np.exp(-((wx - d["px_c"]) / (3.2 + wv * 7.0)) ** 2) * (0.18 + 0.38 * rip_mask)
        water += np.array([0.92, 0.90, 1.04], np.float32)[None, None, :] * py_ref[:, :, None] * 0.24
        lp_ref = np.exp(-((wx - LAMP_X) / (5.0 + wv * 16.0)) ** 2) * (0.22 + 0.78 * rip_mask) * pal["lamp_power"]
        water += np.array([1.22, 0.88, 0.34], np.float32)[None, None, :] * lp_ref[:, :, None] * 0.40

        w_lum = 0.299 * water[:, :, 0] + 0.587 * water[:, :, 1] + 0.114 * water[:, :, 2]
        char_w = np.where(rip_mask > 0.36, ec.IDX_DASH, ec.IDX_DOT)
        char_w = np.where(w_lum > 0.30, np.clip((w_lum * 7.0).astype(np.int32), 2, 6), char_w)
        char_w[yunseul > 0.46] = ec.IDX_DASH
        char_w[yunseul > 0.68] = ec.IDX_PLUS
        char_w[yunseul > 0.88] = ec.IDX_STAR
        char_buf[HORIZON:BANK_Y] = char_w
        rgb_buf[HORIZON:BANK_Y] = water

        # 3) 원경 다중 산 능선 + 비대칭 2단 서울 스카이라인 + 롯데월드타워!
        char_buf[d["m_ridge_far"]] = ec.IDX_COLON
        rgb_buf[d["m_ridge_far"]] = pal["bldg_far"] * 0.68
        char_buf[d["m_ridge_near"]] = ec.IDX_DASH
        rgb_buf[d["m_ridge_near"]] = pal["bldg_far"] * 0.82

        bm = d["bldg_map"]
        m_b1 = bm == 1
        m_b2 = bm == 2
        char_buf[m_b1] = 4
        rgb_buf[m_b1] = pal["bldg_far"]
        char_buf[m_b2] = 5
        rgb_buf[m_b2] = pal["bldg_mid"]

        # 건물 옥상 겨울 눈라인!
        if pal["snow_cover"] > 0.15:
            char_buf[d["roof_edge"]] = 8
            rgb_buf[d["roof_edge"]] = np.array([0.92, 0.98, 1.12], np.float32) * pal["snow_cover"]

        # 유리 커튼월 창문 & 수직 LED 액센트 라인!
        m_bw_cool = d["bldg_win"] & (~d["bldg_win_warm"])
        m_bw_warm = d["bldg_win_warm"]
        char_buf[m_bw_cool] = ec.IDX_COLON
        rgb_buf[m_bw_cool] = np.array([0.62, 0.86, 1.12], np.float32) * (0.68 + 0.32 * pal["lamp_power"])
        char_buf[m_bw_warm] = ec.IDX_PLUS
        rgb_buf[m_bw_warm] = np.array([1.28, 1.02, 0.56], np.float32) * (0.72 + 0.32 * pal["lamp_power"])
        char_buf[d["bldg_accent"]] = ec.IDX_PIPE
        rgb_buf[d["bldg_accent"]] = np.array([0.46, 0.98, 1.24], np.float32) * (0.70 + 0.35 * pal["lamp_power"])

        # 롯데월드타워 (시그니처 유리 리브 + 대각 테이퍼 + 정상 항공등!)
        char_buf[d["tower_mask"]] = 6
        rgb_buf[d["tower_mask"]] = pal["tower_col"] * 1.12
        char_buf[d["tower_rib"]] = 8
        rgb_buf[d["tower_rib"]] = pal["tower_col"] * 1.56
        char_buf[d["tower_win"]] = ec.IDX_PLUS
        rgb_buf[d["tower_win"]] = np.array([1.36, 1.22, 0.86], np.float32) * (0.82 + 0.25 * pal["lamp_power"])
        if math.sin(t * 4.0) > 0.0:
            char_buf[13:15, int(d["tx_c"]) - 1 : int(d["tx_c"]) + 2] = ec.IDX_AT
            rgb_buf[13:15, int(d["tx_c"]) - 1 : int(d["tx_c"]) + 2] = np.array([1.55, 0.28, 0.34], np.float32)

        # 4) 올림픽대교 사선 케이블 주탑 + 잠실대교 상판 + 2호선 초록 열차!
        char_buf[d["cable_mask"]] = ec.IDX_DOT
        rgb_buf[d["cable_mask"]] = np.array([0.78, 0.88, 1.08], np.float32) * (0.58 + 0.35 * pal["lamp_power"])
        char_buf[d["pylon_mask"]] = 9
        rgb_buf[d["pylon_mask"]] = _lerp_c((0.68, 0.72, 0.86), (0.98, 1.02, 1.14), pal["snow_cover"])
        # 주탑 꼭대기 붉은/황금 표지등
        char_buf[43:45, int(d["px_c"]) - 1 : int(d["px_c"]) + 2] = ec.IDX_AT
        rgb_buf[43:45, int(d["px_c"]) - 1 : int(d["px_c"]) + 2] = np.array([1.48, 0.92, 0.36], np.float32)

        DECK_Y = 92
        char_buf[DECK_Y : DECK_Y + 4, :] = 6
        rgb_buf[DECK_Y : DECK_Y + 4, :] = _lerp_c((0.28, 0.30, 0.44), (0.82, 0.88, 1.06), pal["snow_cover"] * 0.72)
        for px in range(16, COLS, 28):
            char_buf[DECK_Y + 4 : HORIZON + 2, px : px + 3] = 7
            rgb_buf[DECK_Y + 4 : HORIZON + 2, px : px + 3] = pal["tower_col"] * 0.80
            char_buf[DECK_Y - 1, px + 1] = ec.IDX_AT
            rgb_buf[DECK_Y - 1, px + 1] = np.array([1.48, 1.18, 0.56], np.float32) * pal["lamp_power"]

        tr_x = int(((t * 36.0) % (COLS + 70)) - 50)
        x0, x1 = max(0, tr_x), min(COLS, tr_x + 48)
        if x1 > x0:
            char_buf[DECK_Y - 3 : DECK_Y, x0:x1] = 8
            rgb_buf[DECK_Y - 3 : DECK_Y, x0:x1] = np.array([0.82, 0.92, 0.98], np.float32)
            rgb_buf[DECK_Y - 1, x0:x1] = np.array([0.16, 1.22, 0.54], np.float32)
            for cx_w in range(x0 + 2, x1 - 2, 4):
                rgb_buf[DECK_Y - 2, cx_w : cx_w + 2] = np.array([1.48, 1.24, 0.62], np.float32)
            char_buf[HORIZON + 1 : HORIZON + 4, x0:x1] = ec.IDX_DASH
            rgb_buf[HORIZON + 1 : HORIZON + 4, x0:x1] = np.maximum(
                rgb_buf[HORIZON + 1 : HORIZON + 4, x0:x1],
                np.array([0.88, 1.08, 0.72], np.float32) * 0.46,
            )

        # 5) 강변 제방 · 산책로 (계절별 눈/낙엽/벚꽃잎 더미!) · 난간 · 벤치 · 가로등!
        char_buf[BANK_Y:, :] = 5
        bank_base = _lerp_c((0.18, 0.17, 0.24), (0.76, 0.84, 1.04), pal["snow_cover"] * 0.88)
        bank_grad = np.clip(1.0 - (self.yy[BANK_Y:] - BANK_Y) / float(ROWS - BANK_Y) * 0.42, 0.48, 1.0)[:, :, None]
        rgb_buf[BANK_Y:, :] = bank_base[None, None, :] * bank_grad

        # 제방 위 떨어진 계절 장식 (봄 꽃잎 / 가을 낙엽!)
        if pal["petal_pile"] > 0.15:
            for gr, gc in zip(d["gr_r"], d["gr_c"]):
                char_buf[gr, gc] = ec.IDX_DOT
                rgb_buf[gr, gc] = np.array([1.06, 0.64, 0.82], np.float32) * (0.55 + 0.45 * pal["petal_pile"])
        if pal["leaf_pile"] > 0.15:
            for idx_g, (gr, gc) in enumerate(zip(d["gr_r"], d["gr_c"])):
                char_buf[gr, gc] = ec.IDX_PLUS if idx_g % 3 == 0 else ec.IDX_DOT
                lc = (1.14, 0.42, 0.14) if idx_g % 2 == 0 else (1.18, 0.78, 0.22)
                rgb_buf[gr, gc] = np.array(lc, np.float32) * (0.55 + 0.45 * pal["leaf_pile"])

        char_buf[BANK_Y - 4, :] = ec.IDX_DASH
        rgb_buf[BANK_Y - 4, :] = _lerp_c((0.36, 0.36, 0.48), (0.94, 0.98, 1.12), pal["snow_cover"])
        for rx_p in range(6, COLS, 16):
            char_buf[BANK_Y - 4 : BANK_Y, rx_p] = ec.IDX_PIPE
            rgb_buf[BANK_Y - 4 : BANK_Y, rx_p] = (0.34, 0.34, 0.46)

        # 우측 감성 공원 벤치 (고양이가 크게 앉을 수 있게 시원한 폭 x=174..248!)
        bx0, bx1, by0 = 176, 246, BANK_Y + 7
        bench_col = _lerp_c((0.46, 0.28, 0.18), (0.86, 0.92, 1.08), pal["snow_cover"] * 0.72)
        char_buf[by0 : by0 + 4, bx0:bx1] = 8
        char_buf[by0 + 6 : by0 + 10, bx0 - 2 : bx1 + 2] = 8
        rgb_buf[by0 : by0 + 4, bx0:bx1] = bench_col
        rgb_buf[by0 + 6 : by0 + 10, bx0 - 2 : bx1 + 2] = bench_col * 0.90
        char_buf[by0 : by0 + 18, bx0 + 4 : bx0 + 7] = 7
        char_buf[by0 : by0 + 18, bx1 - 7 : bx1 - 4] = 7
        rgb_buf[by0 : by0 + 18, bx0 + 4 : bx0 + 7] = (0.20, 0.20, 0.28)
        rgb_buf[by0 : by0 + 18, bx1 - 7 : bx1 - 4] = (0.20, 0.20, 0.28)

        # 가로등 + 따뜻한 황금빛 원형 풀
        char_buf[LAMP_Y + 3 : BANK_Y + 12, LAMP_X : LAMP_X + 2] = ec.IDX_PIPE
        rgb_buf[LAMP_Y + 3 : BANK_Y + 12, LAMP_X : LAMP_X + 2] = (0.26, 0.28, 0.38)
        char_buf[LAMP_Y - 1 : LAMP_Y + 3, LAMP_X - 2 : LAMP_X + 4] = ec.IDX_AT
        rgb_buf[LAMP_Y - 1 : LAMP_Y + 3, LAMP_X - 2 : LAMP_X + 4] = np.array([1.68, 1.32, 0.56], np.float32) * pal["lamp_power"]
        d_lp = np.sqrt((self.xx[BANK_Y:] - LAMP_X) ** 2 + ((self.yy[BANK_Y:] - (BANK_Y + 4)) * 1.4) ** 2)
        lp_pool = np.exp(-(d_lp / 58.0) ** 2) * 0.36 * pal["lamp_power"]
        rgb_buf[BANK_Y:] += np.array([1.18, 0.78, 0.30], np.float32)[None, None, :] * lp_pool[:, :, None]

        # ★ 벤치 위 고양이 + 계절별 맞춤 의상!! (시선: 한강·롯데타워 방향!)
        _draw_bench_cat(char_buf, rgb_buf, seat_y=by0 + 5, cat_cx=214, season_idx=active_s_idx, t=t)

        # 6) 좌측 강변 고목 + 잔디/눈 언덕 받침
        mound = (((self.xx - 42.0) / 28.0) ** 2 + ((self.yy - 150.0) / 11.0) ** 2 <= 1.0) & (self.yy >= BANK_Y - 1)
        char_buf[mound] = 6
        rgb_buf[mound] = _lerp_c(pal["foliage_dark"], (0.76, 0.86, 1.02), pal["snow_cover"] * 0.85) * 0.90

        # 기본 줄기 + 잔가지 (겨울에 잎이 떨어지면서 잔가지가 선명하게 드러남!)
        char_buf[d["trunk_mask"]] = 9
        rgb_buf[d["trunk_mask"]] = _lerp_c((0.24, 0.16, 0.16), (0.28, 0.24, 0.30), pal["snow_cover"])
        char_buf[d["twig_mask"]] = 8
        rgb_buf[d["twig_mask"]] = _lerp_c((0.22, 0.15, 0.15), (0.34, 0.32, 0.42), pal["snow_cover"])

        # 겨울 가지 윗면에만 물리적으로 소복이 쌓인 하얀 눈꽃 선!
        if pal["snow_cover"] > 0.15:
            cap_br = (pal["snow_cover"] - 0.15) / 0.85
            char_buf[d["wood_snow_cap"]] = ec.IDX_PLUS
            rgb_buf[d["wood_snow_cap"]] = np.array([1.02, 1.10, 1.24], np.float32) * (0.45 + 0.55 * cap_br)

        # 계절 잎/꽃 수관: 봄·여름·가을은 풍성하게 유지 -> 겨울 전환(snow_cover)에 따라 서서히 낙엽 져서 0% 맨가지로!
        leaf_keep = max(0.0, 1.0 - float(ec.smoothstep(0.04, 0.72, pal["snow_cover"])))
        cv = d["canopy_val"]
        m_can = cv > 0.22
        if np.any(m_can) and leaf_keep > 0.02:
            sway = 0.5 + 0.5 * np.sin(self.xx[m_can] * 0.22 + self.yy[m_can] * 0.15 + t * 2.2)
            v_leaf = np.clip((cv[m_can] - 0.22) / 0.78 * 0.84 + sway * 0.18, 0.0, 1.0)
            col_l = np.where(
                v_leaf[:, None] < 0.5,
                pal["foliage_dark"][None, :] * (1.0 - v_leaf[:, None] * 2.0) + pal["foliage_mid"][None, :] * (v_leaf[:, None] * 2.0),
                pal["foliage_mid"][None, :] * (1.0 - (v_leaf[:, None] - 0.5) * 2.0) + pal["foliage_hi"][None, :] * ((v_leaf[:, None] - 0.5) * 2.0),
            )
            if leaf_keep < 0.99:
                # 가을 -> 겨울 모핑 구간: 바깥쪽 잎부터 자연스럽게 탈락!
                drop_thresh = 0.22 + (1.0 - leaf_keep) * 0.85
                shed_mask = cv[m_can] > drop_thresh
                ys_c, xs_c = np.nonzero(m_can)
                ys_c, xs_c, col_l, v_leaf = ys_c[shed_mask], xs_c[shed_mask], col_l[shed_mask], v_leaf[shed_mask]
                if len(ys_c) > 0:
                    char_buf[ys_c, xs_c] = np.where(v_leaf > 0.75, ec.IDX_STAR, np.where(v_leaf > 0.48, 8, 5))
                    rgb_buf[ys_c, xs_c] = col_l * (0.45 + 0.55 * leaf_keep)
            else:
                char_buf[m_can] = np.where(v_leaf > 0.78, ec.IDX_STAR, np.where(v_leaf > 0.52, 8, np.where(v_leaf > 0.30, 5, ec.IDX_COLON)))
                rgb_buf[m_can] = col_l

        # 겨울 앙상한 가지 위에만 따뜻하게 감긴 꼬마전구 점등!
        if pal["snow_cover"] > 0.35:
            fp_pw = (pal["snow_cover"] - 0.35) / 0.65
            for idx_f, (fr, fc) in enumerate(d["fairy_pts"]):
                tw_f = 0.65 + 0.35 * math.sin(t * 4.5 + idx_f * 1.1)
                char_buf[fr, fc] = ec.IDX_AT
                rgb_buf[fr, fc] = np.array([1.58, 1.24, 0.56], np.float32) * (tw_f * fp_pw)

        # 7) 공중 계절 파티클 (여름 반딧불이는 위로 은은히 부유!)
        dir_y = -0.35 if active_s_idx == 1 else 1.0
        px = (d["p_x0"] + t * d["p_vx"] + np.sin(t * 1.8 + d["p_ph"]) * 6.5) % COLS
        py = (d["p_y0"] + t * d["p_vy"] * dir_y) % (BANK_Y + 34)
        for ix_p, iy_p, ph_p in zip(px.astype(np.int32), py.astype(np.int32), d["p_ph"]):
            if 0 <= iy_p < ROWS and 0 <= ix_p < COLS:
                tw_p = 0.62 + 0.38 * math.sin(t * 4.0 + ph_p)
                char_buf[iy_p, ix_p] = ec.IDX_STAR if tw_p > 0.76 else ec.IDX_DOT
                rgb_buf[iy_p, ix_p] = np.maximum(rgb_buf[iy_p, ix_p], pal["particle_col"] * (0.75 + 0.42 * tw_p))

        # 8) 추적형 4점 별빛 렌즈 플레어 (가로등 + 롯데타워 정상)
        flares = [
            ((LAMP_X + 1) / COLS, (LAMP_Y + 1) / ROWS, 0.066, (1.00, 0.80, 0.34), 0.76 * pal["lamp_power"]),
        ]
        if pal["snow_cover"] > 0.25 or math.sin(t * 4.0) > 0.25:
            flares.append((d["tx_c"] / COLS, 14 / ROWS, 0.044, (1.00, 0.40, 0.42), 0.54))

        return char_buf, rgb_buf, {
            "rot_deg": (t * 15.0) % 360.0,
            "is_lit": 1,
            "reveal": 0.34,
            "flash": 0.0,
            "letters": int(np.sum(char_buf > 0)),
            "hud_extra": s0["name"] if mf < 0.5 else s1["name"],
            "flares": flares,
            "flares_rgb": True,
        }


def create_app(drop_t: float = 5.0, reels_hd: bool = True) -> ec.Ascii2KRenderer:
    scene = HanRiver4SeasonsScene(drop_t=drop_t, cycle_sec=20.0)
    return ec.Ascii2KRenderer(
        scene=scene,
        source_path=__file__,
        app_label="hanriver_4seasons.py · 2K",
        mode_cold="han river",
        mode_lit="seoul",
        accent_rgb=(255, 178, 208),
        aura_top_rgb=(0.07, 0.06, 0.11),
        aura_bot_rgb=(0.13, 0.08, 0.04),
        show_code=True,
        reels_hd=reels_hd,
    )
