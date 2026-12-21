"""
snowglobe_3d_ascii.py — 100% 오리지널 3D ASCII 북극 오로라 스노우볼 릴스 (2K QHD 1440x2560 · 288x184 초고밀도)
  - 3D 반투명 유리 돔 (오로라 시안 프레넬 림 + 좌상단 곡면 반사 호로 내부가 투명하게 비치는 진짜 3D 유리구!)
  - 원목 몰딩 받침대 + 황금 브라스 링/명판 + 바닥 반사광
  - 돔 내부 미니어처 겨울 세계:
      * 눈 덮인 박공지붕 알파인 통나무 오두막 + 굴뚝 연기 + 따뜻한 황금 창문
      * 3D 미니 크리스마스 전나무 (60개 꼬마전구 + 추적형 4점 별빛 플레어) + 보조 소나무
      * 미니 가로등 (추적형 별빛 플레어) + 빨간 목도리 3D 눈사람
      * 돔 상단 하늘에 실시간으로 일렁이는 민트·시안·바이올렛 3D ASCII 북극 오로라 커튼!
  - 비트 드롭 연출 (--drop, 기본 5.0초):
      * 0.0 ~ drop : 고요하고 깊은 북극밤 달빛 실루엣 (초반 1초 즉각 인지 + 극적인 명도 대비)
      * drop '짠!' : 북극 오로라 커튼 점화 + 황금 오두막/가로등/트리 폭발 + 640개 3D 소용돌이 눈보라!

조작 키 (실시간 창):
  [SPACE] 일시정지 / 재생
  [R]     처음(t=0)부터 다시 재생
  [D]     드롭 1.2초 직전으로 점프
  [C]     하단 코드 패널 ON / OFF
  [S]     현재 화면 PNG 저장 (output/)
  [M]     2K QHD(1440x2560) 18초 릴스 MP4 내보내기 (output/)
  [ESC]   종료

CLI 예시:
  python snowglobe_3d_ascii.py --mp4 output/snowglobe_3d_18s.mp4 --seconds 18 --drop 5.0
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
from typing import Any

import numpy as np

if any(flag in sys.argv for flag in ("--preview", "--gif", "--mp4")):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
from PIL import Image, ImageFilter


# ---------------------------------------------------------------------------
# 2K QHD (1440x2560) 초고밀도 ASCII 그리드 (288x184 = 52,992글자) & 아이폰 세이프존
# ---------------------------------------------------------------------------
TAU = 2.0 * math.pi
FPS = 30

COLS, ROWS = 288, 184
CELL_W_HD, CELL_H_HD = 5, 9
ART_W_HD = COLS * CELL_W_HD             # 1440 (2K QHD!)
ART_H_HD = ROWS * CELL_H_HD             # 1656 (64.7% 아트 비율)
BAR_H_HD = 84
CODE_H_HD = 2560 - ART_H_HD - BAR_H_HD  # 820 (총 2560 = 정확히 9:16!)

# 아이폰 19.5:9 좌우 크롭(~10%) & 우측 아이콘 회피 안전 여백
SAFE_PAD_X_HD = 150
SAFE_CODE_CHARS = 60

SHADE_RAMP = " .:-=+*xX%#@"
N_RAMP = len(SHADE_RAMP)
EXTRA_CHARS = "/\\|o"
ALL_CHARS = SHADE_RAMP + EXTRA_CHARS
IDX_DOT = ALL_CHARS.index(".")
IDX_COLON = ALL_CHARS.index(":")
IDX_DASH = ALL_CHARS.index("-")
IDX_PLUS = ALL_CHARS.index("+")
IDX_STAR = ALL_CHARS.index("*")
IDX_PIPE = ALL_CHARS.index("|")
IDX_CIRCLE = ALL_CHARS.index("o")
IDX_AT = ALL_CHARS.index("@")

# 파트 ID 상수
K_TABLE = 0
K_BASE_WOOD = 1
K_BASE_BRASS = 2
K_SNOW_TERRAIN = 3
K_CABIN_WALL = 4
K_CABIN_ROOF = 5
K_CABIN_WINDOW = 6
K_CHIMNEY = 7
K_PINE = 8
K_PINE_LIGHT = 9
K_LAMP_POST = 10
K_LAMP_BULB = 11
K_SNOWMAN = 12
K_GLASS = 13

DOME_CY = 1.12
DOME_R = 0.88


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    th = math.pi * (3.0 - math.sqrt(5.0)) * i
    return np.stack([r * np.cos(th), y, r * np.sin(th)], axis=-1).astype(np.float32)


class Parts:
    """수십만 3D 포인트 클라우드(좌표·법선·색상·파트종류·위상·광택) 컨테이너."""

    def __init__(self) -> None:
        self.P: list[np.ndarray] = []
        self.N: list[np.ndarray] = []
        self.C: list[np.ndarray] = []
        self.K: list[np.ndarray] = []
        self.PH: list[np.ndarray] = []
        self.SH: list[np.ndarray] = []

    def add(
        self,
        p: np.ndarray,
        n: np.ndarray,
        col: np.ndarray | tuple[float, float, float],
        kind: int,
        ph: np.ndarray | float = 0.0,
        shine: np.ndarray | float = 0.0,
    ) -> None:
        p_arr = np.asarray(p, dtype=np.float32).reshape(-1, 3)
        m = len(p_arr)
        if m == 0:
            return
        n_arr = unit(np.broadcast_to(np.asarray(n, dtype=np.float32), (m, 3)).copy())
        c_arr = np.broadcast_to(np.asarray(col, dtype=np.float32), (m, 3)).copy()
        k_arr = np.full(m, kind, dtype=np.int32)
        ph_arr = np.broadcast_to(np.asarray(ph, dtype=np.float32), (m,)).copy()
        sh_arr = np.broadcast_to(np.asarray(shine, dtype=np.float32), (m,)).copy()
        self.P.append(p_arr)
        self.N.append(n_arr)
        self.C.append(c_arr)
        self.K.append(k_arr)
        self.PH.append(ph_arr)
        self.SH.append(sh_arr)

    def pack(self) -> dict[str, np.ndarray]:
        return {
            "P": np.concatenate(self.P, axis=0),
            "N": np.concatenate(self.N, axis=0),
            "C": np.concatenate(self.C, axis=0),
            "K": np.concatenate(self.K, axis=0),
            "PH": np.concatenate(self.PH, axis=0),
            "SH": np.concatenate(self.SH, axis=0),
        }


# ---------------------------------------------------------------------------
# 3D 스노우볼 전체 지오메트리 빌더 (2K 초고밀도 · 구멍 0% · 약 18만 3D 포인트)
# ---------------------------------------------------------------------------
def build_snowglobe_3d() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(20261224)
    q = Parts()

    # 1) 어두운 나무 테이블 반사면 (스노우볼 아래 은은한 원근 받침)
    gx = np.linspace(-1.65, 1.65, 148, dtype=np.float32)
    gz = np.linspace(-1.65, 1.65, 148, dtype=np.float32)
    xx, zz = np.meshgrid(gx, gz)
    rr = np.sqrt(xx * xx + zz * zz)
    m_tab = (rr <= 1.62) & (rr >= 0.78)
    p_tab = np.stack([xx[m_tab], np.zeros(np.sum(m_tab), np.float32), zz[m_tab]], axis=-1)
    fade_t = np.clip(1.0 - (rr[m_tab] / 1.62) ** 1.7, 0.05, 1.0)
    t_col = np.array([0.28, 0.34, 0.48], dtype=np.float32)[None, :] * fade_t[:, None]
    q.add(p_tab, (0.0, 1.0, 0.0), t_col, K_TABLE, ph=rr[m_tab] * 3.0, shine=0.18)

    # 2) 3D 조각 원목 스노우볼 받침대 (y = 0.00 .. 0.40, 2K 고밀도 몰딩 곡선 + 브라스 명판!)
    ny_b, na_b = 104, 240
    ys_b = np.linspace(0.0, 0.40, ny_b, dtype=np.float32)
    # 아래가 넓고 중간에 우아한 몰딩 홈이 들어간 클래식 스노우볼 받침대 프로파일
    frac_b = ys_b / 0.40
    rad_b = (
        0.84 - 0.14 * (frac_b ** 0.85)
        + 0.032 * np.exp(-((frac_b - 0.12) / 0.07) ** 2)
        - 0.022 * np.exp(-((frac_b - 0.55) / 0.14) ** 2)
        + 0.028 * np.exp(-((frac_b - 0.92) / 0.06) ** 2)
    )
    dr_dy = np.gradient(rad_b, ys_b)
    aa_b, yy_b = np.meshgrid(np.linspace(0.0, TAU, na_b, endpoint=False, dtype=np.float32), ys_b)
    rr_b = np.broadcast_to(rad_b[:, None], aa_b.shape)
    dr_b = np.broadcast_to(dr_dy[:, None], aa_b.shape)

    px_b = rr_b * np.cos(aa_b)
    pz_b = rr_b * np.sin(aa_b)
    p_base = np.stack([px_b, yy_b, pz_b], axis=-1).reshape(-1, 3)
    n_base = unit(np.stack([np.cos(aa_b), -dr_b, np.sin(aa_b)], axis=-1).reshape(-1, 3))

    # 황금 브라스 링 (상단/하단 띠) + 정면 황금 명판
    y_flat = yy_b.ravel()
    a_flat = aa_b.ravel()
    is_ring = (np.abs(y_flat - 0.055) < 0.016) | (np.abs(y_flat - 0.365) < 0.016)
    # 정면 명판 (-z 방향이 a ≈ 3*pi/2 = 4.712)
    da_front = np.abs(((a_flat - 1.5 * math.pi + math.pi) % TAU) - math.pi)
    is_plaque = (da_front < 0.34) & (y_flat > 0.12) & (y_flat < 0.27)
    is_brass = is_ring | is_plaque

    wood_grain = (0.78 + 0.22 * np.sin(y_flat * 42.0 + np.sin(a_flat * 3.0) * 1.4))[:, None]
    wood_col = np.array([0.46, 0.22, 0.14], dtype=np.float32)[None, :] * wood_grain
    brass_col = np.array([1.18, 0.88, 0.38], dtype=np.float32)

    q.add(p_base[~is_brass], n_base[~is_brass], wood_col[~is_brass], K_BASE_WOOD, shine=0.22)
    q.add(p_base[is_brass], n_base[is_brass], brass_col, K_BASE_BRASS, shine=0.92)

    # 3) 유리 돔 내부 눈 덮인 겨울 언덕 지형 (y ≈ 0.40 .. 0.48, 2K 고밀도!)
    ns_r, ns_a = 60, 200
    sr_v = np.linspace(0.0, 0.72, ns_r, dtype=np.float32)
    sa_v = np.linspace(0.0, TAU, ns_a, endpoint=False, dtype=np.float32)
    srr, saa = np.meshgrid(sr_v, sa_v)
    sx_t = (srr * np.cos(saa)).ravel()
    sz_t = (srr * np.sin(saa)).ravel()
    sr_f = srr.ravel()
    # 부드러운 눈 언덕 + 돔 바닥 곡면 결합
    sy_t = 0.41 + 0.055 * np.exp(-(sr_f / 0.48) ** 2) + 0.018 * np.sin(sx_t * 4.5) * np.cos(sz_t * 4.0)
    p_snow = np.stack([sx_t, sy_t, sz_t], axis=-1)
    n_snow = unit(np.stack([-sx_t * 0.25, np.ones_like(sx_t), -sz_t * 0.25], axis=-1))
    snow_col = np.array([0.84, 0.90, 1.02], dtype=np.float32)
    q.add(p_snow, n_snow, snow_col, K_SNOW_TERRAIN, shine=0.18)

    # 4) 3D 알파인 통나무 오두막 (좌측-중앙에 아늑하게 배치, yaw=20°)
    cab_cx, cab_cy, cab_cz = -0.15, 0.45, -0.02
    cab_yaw = math.radians(22.0)
    ccy, csy = math.cos(cab_yaw), math.sin(cab_yaw)

    def cab_rot(pts_l: np.ndarray) -> np.ndarray:
        x, y, z = pts_l[:, 0], pts_l[:, 1], pts_l[:, 2]
        return np.stack([x * ccy + z * csy + cab_cx, y + cab_cy, -x * csy + z * ccy + cab_cz], axis=-1)

    def cab_rot_n(n_l: tuple[float, float, float]) -> tuple[float, float, float]:
        nx, ny, nz = n_l
        return (nx * ccy + nz * csy, ny, -nx * csy + nz * ccy)

    cw, ch, cd = 0.44, 0.28, 0.38
    # 4개 외벽 (구멍 0% 초고밀도 격자 + 통나무 홈 + 따뜻한 창문  cutout!)
    wall_faces = [
        # (u_axis, v_axis, center_offset, normal, u_len, v_len, face_name)
        ((1, 0, 0), (0, 1, 0), (0, ch/2, -cd/2), (0, 0, -1), cw, ch, "front"),
        ((1, 0, 0), (0, 1, 0), (0, ch/2, cd/2),  (0, 0, 1),  cw, ch, "back"),
        ((0, 0, 1), (0, 1, 0), (cw/2, ch/2, 0),  (1, 0, 0),  cd, ch, "right"),
        ((0, 0, 1), (0, 1, 0), (-cw/2, ch/2, 0), (-1, 0, 0), cd, ch, "left"),
    ]
    for ua, va, off, n_l, ul, vl, fname in wall_faces:
        nu = max(48, int(ul * 210))
        nv = max(38, int(vl * 180))
        gu, gv = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(-0.5, 0.5, nv))
        gu, gv = gu.ravel().astype(np.float32), gv.ravel().astype(np.float32)
        pts_l = np.array(off, np.float32)[None, :] + gu[:, None] * (np.array(ua, np.float32) * ul)[None, :] + gv[:, None] * (np.array(va, np.float32) * vl)[None, :]

        # 창문 & 현관문 영역 마스킹
        if fname == "front":
            # 정면: 왼쪽 따뜻한 창문 + 오른쪽 아치/사각 현관문 + 문 위 작은 창
            win_l = (gu > -0.34) & (gu < -0.08) & (gv > -0.06) & (gv < 0.30)
            mullion_l = win_l & ((np.abs(gu + 0.21) < 0.022) | (np.abs(gv - 0.12) < 0.028))
            win_r = (gu > 0.10) & (gu < 0.32) & (gv > 0.02) & (gv < 0.30)
            mullion_r = win_r & ((np.abs(gu - 0.21) < 0.022) | (np.abs(gv - 0.16) < 0.028))
            is_win = (win_l & (~mullion_l)) | (win_r & (~mullion_r))
        elif fname in ("left", "right"):
            win_s = (np.abs(gu) < 0.19) & (gv > -0.04) & (gv < 0.30)
            mul_s = win_s & ((np.abs(gu) < 0.024) | (np.abs(gv - 0.13) < 0.028))
            is_win = win_s & (~mul_s)
        else:
            win_b = (np.abs(gu) < 0.16) & (gv > 0.0) & (gv < 0.28)
            is_win = win_b

        # 통나무 가로 줄무늬 질감
        log_shade = (0.76 + 0.24 * np.cos(gv * 28.0))[:, None]
        w_col = np.array([0.52, 0.30, 0.18], dtype=np.float32)[None, :] * log_shade
        pts_w = cab_rot(pts_l)
        n_w = cab_rot_n(n_l)
        q.add(pts_w[~is_win], n_w, w_col[~is_win], K_CABIN_WALL, shine=0.10)
        if np.any(is_win):
            q.add(pts_w[is_win], n_w, (1.48, 1.06, 0.44), K_CABIN_WINDOW, shine=1.10)

    # 박공 삼각형 앞/뒤 벽 + 다락방 작은 불빛 창문
    roof_h = 0.25
    for gz_sign, gn_l in ((-1.0, (0, 0, -1)), (1.0, (0, 0, 1))):
        gx_t, gy_t = np.meshgrid(np.linspace(-cw / 2, cw / 2, 58), np.linspace(0.0, roof_h, 38))
        gx_f, gy_f = gx_t.ravel().astype(np.float32), gy_t.ravel().astype(np.float32)
        in_tri = np.abs(gx_f) <= (cw * 0.5) * (1.0 - gy_f / roof_h)
        gx_f, gy_f = gx_f[in_tri], gy_f[in_tri]
        pts_l = np.stack([gx_f, ch + gy_f, np.full_like(gx_f, gz_sign * cd * 0.5)], axis=-1)
        is_attic = (np.abs(gx_f) < 0.048) & (gy_f > 0.05) & (gy_f < 0.14)
        pts_w = cab_rot(pts_l)
        n_w = cab_rot_n(gn_l)
        q.add(pts_w[~is_attic], n_w, (0.48, 0.27, 0.16), K_CABIN_WALL, shine=0.10)
        if np.any(is_attic):
            q.add(pts_w[is_attic], n_w, (1.48, 1.06, 0.44), K_CABIN_WINDOW, shine=1.10)

    # 두툼한 흰 눈이 쌓인 경사 지붕 (좌/우 2면 + 처마 돌출)
    over_x, over_z = 0.06, 0.05
    slope_len = math.hypot(cw * 0.5 + over_x, roof_h + 0.03)
    for side in (-1.0, 1.0):
        us, vs = np.meshgrid(np.linspace(0.0, 1.0, 56), np.linspace(-cd * 0.5 - over_z, cd * 0.5 + over_z, 66))
        us, vs = us.ravel().astype(np.float32), vs.ravel().astype(np.float32)
        rx_l = side * us * (cw * 0.5 + over_x)
        ry_l = ch + roof_h + 0.025 - us * (roof_h + 0.05)
        rz_l = vs
        # 지붕 눈 표면의 자연스러운 미세 굴곡
        ry_l += 0.012 * np.sin(us * math.pi)
        n_slope = cab_rot_n((side * roof_h / slope_len, (cw * 0.5 + over_x) / slope_len, 0.0))
        q.add(cab_rot(np.stack([rx_l, ry_l, rz_l], axis=-1)), n_slope, (0.94, 0.97, 1.08), K_CABIN_ROOF, shine=0.28)

    # 돌 굴뚝 (지붕 우측 상단 + 굴뚝 꼭대기 연기 시작 좌표 반환!)
    chim_x, chim_z, chim_y0, chim_y1 = 0.11, 0.04, ch + 0.12, ch + roof_h + 0.13
    cw_c = 0.075
    for ua, va, off, n_l in (
        ((1, 0, 0), (0, 1, 0), (chim_x, (chim_y0 + chim_y1)/2, chim_z - cw_c/2), (0, 0, -1)),
        ((1, 0, 0), (0, 1, 0), (chim_x, (chim_y0 + chim_y1)/2, chim_z + cw_c/2), (0, 0, 1)),
        ((0, 0, 1), (0, 1, 0), (chim_x + cw_c/2, (chim_y0 + chim_y1)/2, chim_z), (1, 0, 0)),
        ((0, 0, 1), (0, 1, 0), (chim_x - cw_c/2, (chim_y0 + chim_y1)/2, chim_z), (-1, 0, 0)),
    ):
        gu, gv = np.meshgrid(np.linspace(-0.5, 0.5, 20), np.linspace(-0.5, 0.5, 30))
        gu, gv = gu.ravel().astype(np.float32), gv.ravel().astype(np.float32)
        pts_l = np.array(off, np.float32)[None, :] + gu[:, None] * (np.array(ua, np.float32) * cw_c)[None, :] + gv[:, None] * (np.array(va, np.float32) * (chim_y1 - chim_y0))[None, :]
        q.add(cab_rot(pts_l), cab_rot_n(n_l), (0.44, 0.24, 0.22), K_CHIMNEY, shine=0.08)
    chimney_top_world = cab_rot(np.array([[chim_x, chim_y1 + 0.02, chim_z]], dtype=np.float32))[0]

    # 5) 돔 내부 미니 3D 크리스마스 소나무 2그루 (오두막 오른쪽 + 뒤쪽)
    pine_specs = [
        (0.32, 0.44, -0.02, 0.62, 0.25, True),   # 메인 미니 트리 (전구 45개 점등!)
        (0.16, 0.43, 0.34,  0.42, 0.17, False),  # 보조 소나무
    ]
    light_pal = [
        (1.48, 1.16, 0.52),
        (1.42, 0.34, 0.40),
        (1.44, 1.32, 0.96),
    ]
    for px0, py0, pz0, ph, pr, with_lights in pine_specs:
        # 작은 기둥
        ht, at = np.meshgrid(np.linspace(0.0, 0.11, 14), np.linspace(0.0, TAU, 24, endpoint=False))
        pt = np.stack([px0 + 0.03 * np.cos(at), py0 + ht, pz0 + 0.03 * np.sin(at)], axis=-1).reshape(-1, 3)
        nt = np.stack([np.cos(at), np.zeros_like(at), np.sin(at)], axis=-1).reshape(-1, 3)
        q.add(pt, nt, (0.38, 0.22, 0.12), K_BASE_WOOD, shine=0.05)

        # 14단 솔잎 가지 (2K 초고밀도!)
        for ti, fy in enumerate(np.linspace(0.12, 1.0, 14, dtype=np.float32)):
            r_tier = pr * (1.08 - 0.96 * fy) ** 1.02
            nb = int(7 + 7 * (1.0 - fy))
            for b in range(nb):
                ang = TAU * b / nb + ti * 0.618 * TAU
                n_p = int(58 + 165 * r_tier)
                s = (rng.random(n_p) ** 0.6).astype(np.float32)
                d = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float32)
                sd = np.array([-math.sin(ang), 0.0, math.cos(ang)], dtype=np.float32)
                sp = (0.015 + 0.045 * s) * rng.normal(0.0, 1.0, n_p).astype(np.float32)
                sl = s * r_tier
                yy = py0 + 0.08 + fy * (ph - 0.08) - 0.20 * (sl * sl) + rng.normal(0.0, 0.012, n_p).astype(np.float32)
                p = np.array([px0, 0.0, pz0], np.float32)[None, :] + d[None, :] * sl[:, None] + sd[None, :] * sp[:, None]
                p[:, 1] = yy
                nrm = tuple((d * 0.72 + np.array([0.0, 0.58, 0.0], np.float32)).tolist())
                is_sn = (s > 0.58) & (rng.random(n_p) < 0.14)
                col_g = np.array([0.08, 0.42, 0.22], np.float32) * (0.45 + 0.55 * s)[:, None]
                q.add(p[~is_sn], nrm, col_g[~is_sn], K_PINE, shine=0.08)
                if np.any(is_sn):
                    q.add(p[is_sn], (0.0, 1.0, 0.0), (0.90, 0.96, 1.08), K_SNOW_TERRAIN, shine=0.22)

        if with_lights:
            for li in range(60):
                fl = (li + 0.5) / 60.0
                ang = TAU * 5.2 * fl
                rl = pr * (1.06 - 0.94 * fl) * 1.04
                yl = py0 + 0.10 + fl * (ph - 0.12)
                lp = np.array([[px0 + rl * math.cos(ang), yl, pz0 + rl * math.sin(ang)]], dtype=np.float32)
                q.add(lp, (0.0, 1.0, 0.0), light_pal[li % len(light_pal)], K_PINE_LIGHT, ph=float(rng.uniform(0, TAU)), shine=1.2)
            # 미니 트리 꼭대기 작은 황금 별
            tree_star_world = np.array([px0, py0 + ph + 0.03, pz0], dtype=np.float32)
            st_u = fib_sphere(72) * 0.036 + tree_star_world
            q.add(st_u, fib_sphere(72), (1.58, 1.32, 0.54), K_PINE_LIGHT, ph=0.0, shine=1.35)

    # 6) 오두막 앞 아늑한 미니 가로등 (드롭 순간 따뜻한 랜턴 + 4점 별빛 플레어 점등!)
    lx, ly, lz = 0.12, 0.44, -0.34
    hp, ap = np.meshgrid(np.linspace(0.0, 0.34, 34), np.linspace(0.0, TAU, 20, endpoint=False))
    p_post = np.stack([lx + 0.015 * np.cos(ap), ly + hp, lz + 0.015 * np.sin(ap)], axis=-1).reshape(-1, 3)
    n_post = np.stack([np.cos(ap), np.zeros_like(ap), np.sin(ap)], axis=-1).reshape(-1, 3)
    q.add(p_post, n_post, (0.16, 0.17, 0.24), K_LAMP_POST, shine=0.35)
    lamp_bulb_world = np.array([lx, ly + 0.36, lz], dtype=np.float32)
    bulb_u = fib_sphere(130)
    q.add(bulb_u * 0.042 + lamp_bulb_world, bulb_u, (1.62, 1.24, 0.56), K_LAMP_BULB, shine=1.40)

    # 7) 오두막 앞 귀여운 3D 미니 눈사람 (빨간 목도리 · 2K 고밀도!)
    sm_x, sm_y, sm_z = -0.32, 0.44, -0.32
    s_u = fib_sphere(420)
    q.add(s_u * 0.085 + np.array([sm_x, sm_y + 0.07, sm_z], np.float32), s_u, (0.94, 0.97, 1.06), K_SNOWMAN, shine=0.22)
    q.add(s_u * 0.060 + np.array([sm_x, sm_y + 0.19, sm_z], np.float32), s_u, (0.96, 0.98, 1.08), K_SNOWMAN, shine=0.22)
    # 빨간 목도리 링
    sc_a = np.linspace(0.0, TAU, 100, dtype=np.float32)
    p_sc = np.stack([sm_x + 0.062 * np.cos(sc_a), np.full_like(sc_a, sm_y + 0.138), sm_z + 0.062 * np.sin(sc_a)], axis=-1)
    q.add(p_sc, np.stack([np.cos(sc_a), np.zeros_like(sc_a), np.sin(sc_a)], axis=-1), (1.18, 0.18, 0.24), K_SNOWMAN, shine=0.25)

    # 8) 3D 반투명 유리 돔 껍질 (2K 고밀도 32,000 피보나치 구면 점 -> 프레넬 림 + 좌상단 곡면 반사!)
    g_u = fib_sphere(32000)
    # 받침대 위쪽(y >= 0.37) 유리 돔 부분만 남김
    g_pos = g_u * DOME_R + np.array([0.0, DOME_CY, 0.0], dtype=np.float32)
    in_dome_shell = g_pos[:, 1] >= 0.37
    q.add(g_pos[in_dome_shell], g_u[in_dome_shell], (0.76, 0.92, 1.18), K_GLASS, shine=1.25)

    anchors = {
        "chimney_top": chimney_top_world,
        "lamp_bulb": lamp_bulb_world,
        "tree_star": tree_star_world,
    }
    return q.pack(), anchors


# ---------------------------------------------------------------------------
# 3D 북극 오로라 스노우볼 소프트웨어 ASCII 렌더러 (프레넬 유리 + 오로라 커튼 + 소용돌이 눈보라)
# ---------------------------------------------------------------------------
class SnowGlobe3DScene:
    def __init__(self, drop_t: float = 5.0) -> None:
        self.drop_t = float(drop_t)
        self.data, self.anchors = build_snowglobe_3d()
        self.chimney_top = self.anchors["chimney_top"]
        self.lamp_bulb = self.anchors["lamp_bulb"]
        self.tree_star = self.anchors["tree_star"]

        # 돔 내부 640개 3D 소용돌이 눈보라 & 오로라 스타더스트 (2K 고밀도 · 유리 돔 안쪽 유지!)
        rng = np.random.default_rng(1225)
        n_vortex = 640
        self.v_ang0 = rng.uniform(0.0, TAU, n_vortex).astype(np.float32)
        self.v_rad0 = (0.12 + 0.72 * np.sqrt(rng.random(n_vortex))).astype(np.float32)
        self.v_y0 = rng.uniform(0.46, DOME_CY + DOME_R - 0.07, n_vortex).astype(np.float32)
        self.v_omega = rng.uniform(1.3, 2.8, n_vortex).astype(np.float32)
        self.v_vy = rng.uniform(0.14, 0.38, n_vortex).astype(np.float32)
        self.v_ph = rng.uniform(0.0, TAU, n_vortex).astype(np.float32)
        v_roll = rng.random(n_vortex)
        self.v_kind = np.where(v_roll < 0.20, 1, np.where(v_roll < 0.44, 2, 0))  # 0:흰눈 1:황금 2:오로라민트

        # 굴뚝 연기 입자 34개
        self.smoke_ph = np.linspace(0.0, 1.0, 34, endpoint=False, dtype=np.float32)

        # 바깥쪽 어두운 겨울밤 별
        n_bg = 150
        self.bg_r = rng.integers(8, ROWS - 16, size=n_bg)
        self.bg_c = rng.integers(18, COLS - 18, size=n_bg)
        self.bg_ph = rng.uniform(0.0, TAU, size=n_bg).astype(np.float32)
        self.bg_br = rng.uniform(0.24, 0.72, size=n_bg).astype(np.float32)

        # 오로라 커튼용 돔 정규화 좌표 사전 계산 (프레임당 <1ms 벡터 연산!)
        focal = 256.0
        aspect_x = CELL_H_HD / float(CELL_W_HD)
        cy_screen = ROWS * 0.562
        cam_dist = 4.60
        pivot_y = 1.00
        self.dome_cr = cy_screen - (DOME_CY - pivot_y) * math.cos(math.radians(12.0)) * (focal / cam_dist)
        self.dome_cc = COLS * 0.5
        self.dome_rx = (DOME_R * (focal / cam_dist)) * aspect_x
        self.dome_ry = DOME_R * (focal / cam_dist)
        rr_g, cc_g = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
        self.rr_g = rr_g
        self.cc_g = cc_g
        self.nx_d = (cc_g - self.dome_cc) / self.dome_rx
        self.ny_d = (rr_g - self.dome_cr) / self.dome_ry
        self.r_dome = np.sqrt(self.nx_d * self.nx_d + self.ny_d * self.ny_d)

    def render_ascii_buffers(self, t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        P = self.data["P"]
        N = self.data["N"]
        C = self.data["C"]
        K = self.data["K"]
        PH_a = self.data["PH"]
        SH = self.data["SH"]

        dt = t - self.drop_t
        is_lit = dt >= 0.0
        pre_charge = float(smoothstep(self.drop_t - 0.90, self.drop_t, t)) if not is_lit else 1.0
        reveal = float(smoothstep(0.0, 0.24, dt)) if is_lit else 0.0
        flash = float(0.95 * math.exp(-dt / 0.38)) if is_lit else 0.0

        # 360° 우아한 비트 싱크 회전:
        # - 0..drop_t: 정면 히어로 각도(-36° -> -6°)로 고요히 드리프트 (첫 1초부터 즉각 인지!)
        # - drop_t..18s: 정면에서 오로라·눈보라가 터지며 360° 우아한 턴테이블 일주 (18s 매끄러운 루프!)
        if self.drop_t > 0.1 and not is_lit:
            rot_deg = (-36.0 + 30.0 * (t / self.drop_t)) % 360.0
        else:
            rot_deg = (-6.0 + max(0.0, dt) * 25.4) % 360.0
        ang = math.radians(rot_deg)
        ca, sa = math.cos(ang), math.sin(ang)

        # 2K QHD(288x184) 정석 위->아래 12° 카메라 피치 + 아이폰 다이내믹 아일랜드 세이프존!
        pitch = math.radians(12.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        pivot_y = 1.00
        cam_dist = 4.60
        focal = 256.0
        aspect_x = CELL_H_HD / float(CELL_W_HD)  # 9 / 5 = 1.80
        cy_screen = ROWS * 0.562

        # 1) 모든 정적 3D 포인트 회전 + 카메라 변환
        px, py, pz = P[:, 0], P[:, 1] - pivot_y, P[:, 2]
        nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]

        is_glass = K == K_GLASS
        rx = np.where(is_glass, px, px * ca + pz * sa)
        rz = np.where(is_glass, pz, -px * sa + pz * ca)
        y_cam = py * cp + rz * sp
        z_cam = -py * sp + rz * cp + cam_dist

        nrx = np.where(is_glass, nx, nx * ca + nz * sa)
        nrz = np.where(is_glass, nz, -nx * sa + nz * ca)
        nry = ny * cp + nrz * sp
        nrz2 = -ny * sp + nrz * cp

        v_len = np.sqrt(rx * rx + y_cam * y_cam + z_cam * z_cam)
        vx, vy, vz = -rx / v_len, -y_cam / v_len, -z_cam / v_len
        ndotv = nrx * vx + nry * vy + nrz2 * vz

        is_solid = (
            (K == K_BASE_WOOD) | (K == K_BASE_BRASS) | (K == K_CABIN_WALL)
            | (K == K_CABIN_ROOF) | (K == K_CABIN_WINDOW) | (K == K_CHIMNEY)
            | (K == K_SNOWMAN) | (K == K_LAMP_BULB)
        )
        lx, ly, lz = -0.36, 0.62, -0.70
        hx, hy, hz = lx, ly, lz - 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
        ndoth = np.maximum(0.0, nrx * hx + nry * hy + nrz2 * hz)

        # 유리 돔 프레넬 림 + 좌상단 곡면 반사 초승달 호 -> 내부 100% 투명!
        glass_rim = (ndotv > 0.0) & (ndotv < 0.33)
        ang_gl = np.arctan2(nry, nrx)
        glass_arc = (ndotv > 0.44) & (ndotv < 0.56) & (ang_gl > 1.92) & (ang_gl < 2.66)
        glass_keep = glass_rim | glass_arc

        keep = np.where(is_glass, glass_keep, (~is_solid) | (ndotv > -0.04))

        inv_z = focal / np.maximum(z_cam, 0.4)
        cols_f = COLS * 0.5 + rx * inv_z * aspect_x
        rows_f = cy_screen - y_cam * inv_z
        ci = np.rint(cols_f).astype(np.int32)
        ri = np.rint(rows_f).astype(np.int32)
        in_view = keep & (ci >= 0) & (ci < COLS) & (ri >= 0) & (ri < ROWS) & (z_cam > 0.6)

        ci_v, ri_v, z_v = ci[in_view], ri[in_view], z_cam[in_view]
        nrx_v, nry_v, nrz_v = nrx[in_view], nry[in_view], nrz2[in_view]
        ndotv_v, ndoth_v = ndotv[in_view], ndoth[in_view]
        ang_gl_v = ang_gl[in_view]
        C_v, K_v, PH_v, SH_v = C[in_view], K[in_view], PH_a[in_view], SH[in_view]
        P_v = P[in_view]

        # 2) 도안 3(북극 오로라 돔) 고대비 이중 테마 퐁 조명:
        #    - 드롭 전(0..drop): 고요하고 깊은 북극밤 달빛 (의도적 저조도로 0:05 변신 임팩트 극대화!)
        #    - 드롭 후(drop..18s): 찬란한 북극 오로라 민트/바이올렛 + 황금 오두막 강렬한 보색 폭발!
        diff = np.maximum(0.0, nrx_v * lx + nry_v * ly + nrz_v * lz)
        rim = np.maximum(0.0, nrx_v * 0.72 + nry_v * 0.28 + nrz_v * (-0.63))
        front_fill = np.maximum(0.0, -nrz_v)
        spec = (ndoth_v ** 22) * SH_v

        light_tint = (
            np.array([0.42, 0.56, 0.92], dtype=np.float32) * (1.0 - reveal)
            + np.array([1.22, 1.06, 0.92], dtype=np.float32) * reveal
        )
        amb = 0.22 + 0.16 * reveal + 0.12 * flash
        shade = amb + 0.72 * diff + 0.24 * rim + 0.18 * front_fill
        rgb = C_v * shade[:, None] * light_tint[None, :]
        rgb += np.array([1.18, 1.16, 1.12], dtype=np.float32)[None, :] * (spec * (0.45 + 0.65 * reveal + 0.35 * flash))[:, None]

        # 원목 받침대 & 브라스 명판
        m_wood = (K_v == K_BASE_WOOD) | (K_v == K_CABIN_WALL)
        if np.any(m_wood):
            w_boost = (0.28 + 0.14 * reveal) + 0.48 * diff[m_wood] + 0.36 * front_fill[m_wood] + 0.22 * rim[m_wood]
            rgb[m_wood] = C_v[m_wood] * w_boost[:, None] * light_tint[None, :]
        m_brass = K_v == K_BASE_BRASS
        if np.any(m_brass):
            b_boost = (0.30 + 0.24 * reveal) + 0.58 * diff[m_brass] + 0.42 * front_fill[m_brass] + 0.72 * spec[m_brass]
            b_tint = np.array([0.52, 0.60, 0.80], np.float32) * (1.0 - reveal) + np.array([1.32, 1.12, 0.78], np.float32) * reveal
            rgb[m_brass] = C_v[m_brass] * b_boost[:, None] * b_tint[None, :]

        # A) 오두막 창문: 드롭 전 꺼진 밤유리 -> 드롭 순간 타오르는 황금 난로빛!
        m_win = K_v == K_CABIN_WINDOW
        if np.any(m_win):
            flicker = 0.92 + 0.08 * math.sin(t * 5.4)
            cold_win = np.array([0.10, 0.16, 0.32], dtype=np.float32)
            warm_win = np.array([1.72, 1.24, 0.44], dtype=np.float32) * (flicker + 0.60 * flash)
            rgb[m_win] = cold_win * (1.0 - reveal) + warm_win * reveal

        # B) 미니 가로등 & 미니 트리 전구 60개
        m_bulb = K_v == K_LAMP_BULB
        if np.any(m_bulb):
            cold_b = np.array([0.16, 0.24, 0.42], dtype=np.float32) * (1.0 + 0.6 * pre_charge)
            warm_b = np.array([1.76, 1.34, 0.54], dtype=np.float32) * (1.0 + 0.70 * flash)
            rgb[m_bulb] = cold_b * (1.0 - reveal) + warm_b * reveal

        m_pl = K_v == K_PINE_LIGHT
        if np.any(m_pl):
            tw = 0.65 + 0.35 * np.sin(t * 4.8 + PH_v[m_pl])
            pre_glint = 0.14 * pre_charge
            pwr_l = np.where(is_lit, reveal * (1.08 + 0.58 * tw) + 0.72 * flash, pre_glint)
            rgb[m_pl] = C_v[m_pl] * pwr_l[:, None]

        # C) 눈 언덕 & 오두막 눈지붕: 2K 블룸에서도 뭉개지지 않게 정밀 톤매핑 + 황금 등불 & 오로라 반사!
        m_snow_all = (K_v == K_SNOW_TERRAIN) | (K_v == K_CABIN_ROOF)
        if np.any(m_snow_all):
            s_val = np.clip(0.26 + 0.44 * diff[m_snow_all] + 0.14 * rim[m_snow_all], 0.22, 0.84)
            sh_c = np.array([0.20, 0.32, 0.62], dtype=np.float32) * (1.0 - reveal) + np.array([0.36, 0.58, 0.74], dtype=np.float32) * reveal
            hi_c = np.array([0.50, 0.64, 0.92], dtype=np.float32) * (1.0 - reveal) + np.array([0.84, 0.82, 0.78], dtype=np.float32) * reveal
            t_mix = np.clip((s_val - 0.22) / 0.62, 0.0, 1.0)[:, None]
            rgb[m_snow_all] = (sh_c[None, :] * (1.0 - t_mix) + hi_c[None, :] * t_mix) * (0.64 + 0.34 * s_val[:, None])

        m_sn = K_v == K_SNOW_TERRAIN
        if np.any(m_sn) and (reveal > 0.01 or flash > 0.01):
            d2_cab = (P_v[m_sn, 0] + 0.02) ** 2 + (P_v[m_sn, 2] + 0.26) ** 2
            warm_pool = np.exp(-d2_cab / 0.17) * (0.28 * reveal + 0.14 * flash)
            rgb[m_sn] += np.array([1.08, 0.68, 0.22], dtype=np.float32)[None, :] * warm_pool[:, None]
            # 바깥쪽 눈 언덕 테두리에 오로라 민트-시안 반사광 터치!
            r_outer = np.sqrt(P_v[m_sn, 0] ** 2 + P_v[m_sn, 2] ** 2)
            au_bounce = np.clip((r_outer - 0.40) / 0.32, 0.0, 1.0) * 0.18 * reveal
            rgb[m_sn] += np.array([0.18, 1.05, 0.98], dtype=np.float32)[None, :] * au_bounce[:, None]
            rgb[m_sn] = np.minimum(rgb[m_sn], 0.94)

        # D) 테이블 반사광 (드롭 후 황금 브라스 + 은은한 오로라 림 반사)
        m_tab = K_v == K_TABLE
        if np.any(m_tab) and (reveal > 0.01 or flash > 0.01):
            r2_t = P_v[m_tab, 0] ** 2 + P_v[m_tab, 2] ** 2
            t_glow = np.exp(-((np.sqrt(r2_t) - 0.90) / 0.38) ** 2) * (0.58 * reveal + 0.45 * flash)
            rgb[m_tab] += np.array([1.18, 0.78, 0.34], dtype=np.float32)[None, :] * t_glow[:, None]

        # E) 반투명 3D 유리 돔 프레넬 림 + 좌상단 곡면 반사 (드롭 후 찬란한 오로라 시안-민트 림으로 변신!)
        m_gl = K_v == K_GLASS
        if np.any(m_gl):
            nv_g = ndotv_v[m_gl]
            ag_g = ang_gl_v[m_gl]
            fres = np.where(nv_g < 0.33, (1.0 - np.clip(nv_g / 0.33, 0.0, 1.0)) ** 1.32, 0.0)
            arc_r = np.exp(-((nv_g - 0.50) / 0.042) ** 2)
            arc_a = np.exp(-((ag_g - 2.28) / 0.24) ** 2)
            arc_g = np.where((nv_g >= 0.44) & (nv_g <= 0.56) & (ag_g > 1.92) & (ag_g < 2.66), arc_r * arc_a * 0.92, 0.0)
            g_cold = np.array([0.46, 0.64, 1.02], dtype=np.float32)
            # 돔 상단은 바이올렛-시안, 측면은 에메랄드-크리스탈로 빛나는 오로라 유리 림!
            g_warm = np.array([0.74, 1.48, 1.56], dtype=np.float32)
            g_tint = g_cold * (1.0 - reveal) + g_warm * reveal
            rim_pwr = (0.36 + 0.58 * reveal + 0.24 * pre_charge + 0.42 * flash) * fres
            arc_pwr = (0.42 + 0.68 * reveal + 0.25 * flash) * arc_g
            rgb[m_gl] = g_tint[None, :] * (rim_pwr + arc_pwr)[:, None]

        # 3) 벡터화 Z-버퍼 합성
        non_glass = ~m_gl
        order = np.argsort(z_v[non_glass])[::-1]
        ri_s = ri_v[non_glass][order]
        ci_s = ci_v[non_glass][order]
        rgb_s = rgb[non_glass][order]
        k_s = K_v[non_glass][order]

        char_buf = np.zeros((ROWS, COLS), dtype=np.int32)
        rgb_buf = np.zeros((ROWS, COLS, 3), dtype=np.float32)
        z_buf = np.full((ROWS, COLS), 99.0, dtype=np.float32)

        # 밤하늘 배경 별
        bg_tw = 0.50 + 0.50 * np.sin(t * 2.2 + self.bg_ph)
        bg_boost = 0.65 + 0.55 * reveal
        for br_i, bc_i, bb in zip(self.bg_r, self.bg_c, self.bg_br * bg_tw * bg_boost):
            char_buf[br_i, bc_i] = IDX_DOT if bb < 0.46 else IDX_STAR
            rgb_buf[br_i, bc_i] = np.array([0.66, 0.80, 1.04], dtype=np.float32) * bb

        lum_s = 0.299 * rgb_s[:, 0] + 0.587 * rgb_s[:, 1] + 0.114 * rgb_s[:, 2]
        glyph_s = np.clip((lum_s * (N_RAMP - 1) * 1.10).astype(np.int32), 1, N_RAMP - 1)

        tab_m = k_s == K_TABLE
        glyph_s[tab_m] = np.clip((lum_s[tab_m] * 4.4).astype(np.int32), 1, 5)
        snow_m = (k_s == K_SNOW_TERRAIN) | (k_s == K_CABIN_ROOF)
        glyph_s[snow_m] = np.clip((lum_s[snow_m] * (N_RAMP - 1) * 0.86).astype(np.int32), 2, N_RAMP - 1)
        base_m = (k_s == K_BASE_WOOD) | (k_s == K_BASE_BRASS) | (k_s == K_CABIN_WALL)
        glyph_s[base_m] = np.clip(4 + (lum_s[base_m] * 6.2).astype(np.int32), 4, N_RAMP - 2)
        win_m = (k_s == K_CABIN_WINDOW) | (k_s == K_LAMP_BULB)
        glyph_s[win_m] = np.where(lum_s[win_m] > 0.82, IDX_AT, 5)
        pl_m = k_s == K_PINE_LIGHT
        glyph_s[pl_m] = np.where(lum_s[pl_m] > 0.72, IDX_AT, IDX_STAR)

        char_buf[ri_s, ci_s] = glyph_s
        rgb_buf[ri_s, ci_s] = rgb_s
        z_buf[ri_s, ci_s] = z_v[non_glass][order]

        # 3.5) 돔 상단 하늘 실시간 3D ASCII 북극 오로라 커튼 (에메랄드 민트 -> 아크틱 시안 -> 코스믹 바이올렛!)
        au_power = reveal + 0.18 * pre_charge * (1.0 - reveal) + 0.45 * flash
        if au_power > 0.02:
            nx_d, ny_d, r_d = self.nx_d, self.ny_d, self.r_dome
            in_sky = (r_d < 0.935) & (ny_d < 0.22)
            # 살아 숨 쉬듯 물결치는 이중 오로라 리본 곡선
            w1 = 0.19 * np.sin(nx_d * 3.1 + t * 0.85) + 0.075 * np.sin(nx_d * 6.2 - t * 1.30) - 0.28
            w2 = 0.20 * np.sin(nx_d * 2.4 - t * 0.62 + 1.1) + 0.06 * np.cos(nx_d * 5.0 + t * 1.05) - 0.04
            # 실제 오로라 커튼처럼 아래 경계는 선명하게 빛나고 위쪽으로 부드럽게 길게 퍼지는 비대칭 드레이프!
            dy1 = ny_d - w1
            sig1 = np.where(dy1 < 0.0, 0.36, 0.11)
            band1 = np.exp(-((dy1 / sig1) ** 2))
            dy2 = ny_d - w2
            sig2 = np.where(dy2 < 0.0, 0.32, 0.12)
            band2 = np.exp(-((dy2 / sig2) ** 2))
            dome_fade = np.clip(1.06 - r_d * 0.92, 0.0, 1.0)
            stripes = 0.72 + 0.28 * np.sin(self.cc_g * 0.34 + np.sin(self.rr_g * 0.14 - t * 1.15) * 1.6 + t * 1.35)
            au_str = np.where(in_sky, np.clip((band1 + 0.82 * band2) * dome_fade * stripes * au_power, 0.0, 1.50), 0.0)

            # 높이별 3색 북극 오로라 스펙트럼: 하단 에메랄드 민트 -> 중단 아크틱 시안 -> 상단 코스믹 바이올렛/마젠타!
            h_u = np.clip((ny_d + 0.74) / 0.92, 0.0, 1.0)
            # h_u=1(아래): emerald(0.14, 1.58, 0.96), h_u=0.52(중간): cyan(0.28, 1.18, 1.58), h_u=0(위): violet-magenta(1.22, 0.38, 1.62)
            au_r = np.where(h_u > 0.52, 0.28 - 0.29 * (h_u - 0.52), 1.22 - 1.81 * h_u)
            au_g = np.where(h_u > 0.52, 1.18 + 0.83 * (h_u - 0.52), 0.38 + 1.54 * h_u)
            au_b = np.where(h_u > 0.52, 1.58 - 1.29 * (h_u - 0.52), 1.62 - 0.08 * h_u)
            au_rgb = np.stack([au_r, au_g, au_b], axis=-1).astype(np.float32) * au_str[:, :, None]

            # 빈 돔 하늘 셀에만 오로라 ASCII 문자 배치 (오두막/트리 가림 ZERO!)
            au_empty = (au_str > 0.15) & (z_buf > 50.0)
            au_gl = np.where(
                au_str > 0.92, IDX_PLUS,
                np.where(au_str > 0.62, IDX_PIPE, np.where(au_str > 0.36, IDX_COLON, IDX_DOT)),
            )
            char_buf[au_empty] = au_gl[au_empty]
            rgb_buf[au_empty] = np.maximum(rgb_buf[au_empty], au_rgb[au_empty])

        # 4) 돔 내부 굴뚝 연기(3D 상승 곡선, 돔 천장 안쪽 유지!)
        ct_x, ct_y, ct_z = float(self.chimney_top[0]), float(self.chimney_top[1]), float(self.chimney_top[2])
        for ph_s in self.smoke_ph:
            u_sm = (ph_s + t * 0.22) % 1.0
            sy_w = ct_y + u_sm * 0.58
            sx_w = ct_x + math.sin(u_sm * 6.5 + t * 1.6) * (0.03 + 0.06 * u_sm) + 0.05 * u_sm
            sz_w = ct_z + math.cos(u_sm * 5.2 + t * 1.2) * (0.03 + 0.05 * u_sm)
            if math.sqrt(sx_w * sx_w + (sy_w - DOME_CY) ** 2 + sz_w * sz_w) > DOME_R - 0.06:
                continue
            srx = sx_w * ca + sz_w * sa
            srz = -sx_w * sa + sz_w * ca
            syc = (sy_w - pivot_y) * cp + srz * sp
            szc = -(sy_w - pivot_y) * sp + srz * cp + cam_dist
            sc_i = int(round(COLS * 0.5 + srx * (focal / szc) * aspect_x))
            sr_i = int(round(cy_screen - syc * (focal / szc)))
            if 0 <= sr_i < ROWS and 0 <= sc_i < COLS and szc < z_buf[sr_i, sc_i]:
                fade_s = math.sin(u_sm * math.pi) * (0.40 + 0.42 * reveal)
                char_buf[sr_i, sc_i] = IDX_CIRCLE if u_sm < 0.45 else IDX_DOT
                sm_c = np.array([0.64, 0.76, 0.94], np.float32) * (1.0 - 0.35 * reveal) + np.array([1.05, 0.94, 0.84], np.float32) * (0.35 * reveal)
                rgb_buf[sr_i, sc_i] = np.maximum(rgb_buf[sr_i, sc_i], sm_c * fade_s)

        # 5) 돔 내부 640개 3D 소용돌이 눈보라 & 오로라 스타더스트!
        vortex_speed = 0.22 + 1.38 * reveal + 1.90 * flash
        n_active_snow = 640 if is_lit else 68
        sl_idx = slice(0, n_active_snow)
        v_ang = self.v_ang0[sl_idx] + t * self.v_omega[sl_idx] * vortex_speed
        v_y = 0.46 + (self.v_y0[sl_idx] - 0.46 - t * self.v_vy[sl_idx] + 0.55 * math.sin(t * 0.8) * reveal) % (DOME_CY + DOME_R - 0.54)
        max_r_y = np.sqrt(np.maximum(0.01, (DOME_R - 0.05) ** 2 - (v_y - DOME_CY) ** 2))
        v_r = np.minimum(self.v_rad0[sl_idx] * max_r_y / 0.84, max_r_y * 0.96)
        vx_w = v_r * np.cos(v_ang)
        vz_w = v_r * np.sin(v_ang)

        vrx = vx_w * ca + vz_w * sa
        vrz = -vx_w * sa + vz_w * ca
        vyc = (v_y - pivot_y) * cp + vrz * sp
        vzc = -(v_y - pivot_y) * sp + vrz * cp + cam_dist
        vinv = focal / np.maximum(vzc, 0.5)
        vci = np.rint(COLS * 0.5 + vrx * vinv * aspect_x).astype(np.int32)
        vri = np.rint(cy_screen - vyc * vinv).astype(np.int32)
        v_ok = (vci >= 0) & (vci < COLS) & (vri >= 0) & (vri < ROWS)

        active_snow = 0
        for ri_n, ci_n, z_n, vk, ph_n in zip(vri[v_ok], vci[v_ok], vzc[v_ok], self.v_kind[sl_idx][v_ok], self.v_ph[sl_idx][v_ok]):
            if z_n < z_buf[ri_n, ci_n] + 0.06:
                active_snow += 1
                tw_n = 0.65 + 0.35 * math.sin(t * 5.2 + ph_n)
                close_n = z_n < cam_dist - 0.08
                char_buf[ri_n, ci_n] = IDX_STAR if (close_n and (is_lit or tw_n > 0.8)) else IDX_DOT
                if is_lit and vk == 1:
                    sc_col = np.array([1.58, 1.24, 0.52], dtype=np.float32) * (tw_n + 0.45 * flash)
                elif is_lit and vk == 2:
                    sc_col = np.array([0.48, 1.48, 1.44], dtype=np.float32) * (tw_n + 0.40 * flash)
                else:
                    br_s = (0.55 if not is_lit else 0.92) + 0.36 * tw_n + 0.32 * flash
                    sc_col = np.array([0.92, 1.00, 1.20], dtype=np.float32) * br_s
                rgb_buf[ri_n, ci_n] = np.maximum(rgb_buf[ri_n, ci_n], sc_col)

        # 6) 마지막 레이어: 반투명 3D 유리 돔 오로라-시안 프레넬 림 + 좌상단 곡면 광택 오버레이!
        if np.any(m_gl):
            ri_g, ci_g, rgb_g = ri_v[m_gl], ci_v[m_gl], rgb[m_gl]
            lum_g = 0.299 * rgb_g[:, 0] + 0.587 * rgb_g[:, 1] + 0.114 * rgb_g[:, 2]
            g_glyph = np.where(lum_g > 0.62, IDX_PLUS, np.where(lum_g > 0.30, IDX_COLON, IDX_DOT))
            for r_i, c_i, g_i, c_val in zip(ri_g, ci_g, g_glyph, rgb_g):
                if char_buf[r_i, c_i] == 0 or g_i >= IDX_PLUS:
                    char_buf[r_i, c_i] = g_i
                rgb_buf[r_i, c_i] = np.maximum(rgb_buf[r_i, c_i], c_val)

        # 7) 3D 추적형 4점 별빛 렌즈 플레어 좌표 계산 (가로등·미니트리 별 + 상단 오로라 트윈 스파클!)
        flares: list[tuple[float, float, float, tuple[float, float, float], float]] = []
        if reveal > 0.02 or flash > 0.02:
            def proj_3d_flare(pt: np.ndarray, rad_s: float, col_f: tuple[float, float, float], str_f: float) -> None:
                fx, fy, fz = float(pt[0]), float(pt[1]) - pivot_y, float(pt[2])
                frx = fx * ca + fz * sa
                frz = -fx * sa + fz * ca
                fyc = fy * cp + frz * sp
                fzc = -fy * sp + frz * cp + cam_dist
                finv = focal / max(fzc, 0.5)
                fc = COLS * 0.5 + frx * finv * aspect_x
                fr = cy_screen - fyc * finv
                ci0, ri0 = int(round(fc)), int(round(fr))
                if 2 <= ci0 < COLS - 2 and 2 <= ri0 < ROWS - 2:
                    # 앞면에 보일 때만 밝게 빛나고 오두막 뒤로 숨으면 자연스럽게 감쇠!
                    z_near = float(np.min(z_buf[ri0 - 2 : ri0 + 3, ci0 - 2 : ci0 + 3]))
                    vis = 1.0 if fzc <= z_near + 0.24 else 0.22
                    flares.append((fc / COLS, fr / ROWS, rad_s, col_f, str_f * vis * (reveal + 0.55 * flash)))

            proj_3d_flare(self.lamp_bulb, 0.072, (1.00, 0.78, 0.28), 0.96)
            proj_3d_flare(self.tree_star, 0.066, (1.00, 0.90, 0.44), 0.88)

            # 돔 상단 오로라 커튼 위를 부드럽게 유영하는 에메랄드/바이올렛 별빛 2개!
            au_nx1 = -0.26 + 0.14 * math.sin(t * 0.55)
            au_ny1 = -0.44 + 0.08 * math.cos(t * 0.72)
            tw_a1 = 0.65 + 0.35 * math.sin(t * 3.4)
            flares.append((
                (self.dome_cc + au_nx1 * self.dome_rx) / COLS,
                (self.dome_cr + au_ny1 * self.dome_ry) / ROWS,
                0.062, (0.32, 1.00, 0.88), 0.72 * tw_a1 * (reveal + 0.45 * flash),
            ))
            au_nx2 = 0.28 + 0.12 * math.cos(t * 0.48)
            au_ny2 = -0.58 + 0.07 * math.sin(t * 0.64)
            tw_a2 = 0.65 + 0.35 * math.sin(t * 3.9 + 1.8)
            flares.append((
                (self.dome_cc + au_nx2 * self.dome_rx) / COLS,
                (self.dome_cr + au_ny2 * self.dome_ry) / ROWS,
                0.056, (0.82, 0.48, 1.00), 0.66 * tw_a2 * (reveal + 0.45 * flash),
            ))

        stats: dict[str, Any] = {
            "rot_deg": rot_deg,
            "vortex_snow": active_snow,
            "letters": int(np.sum(char_buf > 0)),
            "is_lit": 1 if is_lit else 0,
            "reveal": reveal,
            "flash": flash,
            "flares": flares,
        }
        return char_buf, rgb_buf, stats


# ---------------------------------------------------------------------------
# 실시간 코드 타이핑 엔진 (아이폰 세이프존 max_chars=60 완벽 맞춤!)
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
    "mod": (146, 188, 234),
    "num": (244, 198, 128),
    "str": (236, 174, 146),
    "func": (238, 162, 136),
    "op": (144, 128, 166),
    "ident": (212, 206, 224),
    "ws": (212, 206, 224),
}


class LiveCodeTyper:
    def __init__(self, max_chars: int = SAFE_CODE_CHARS) -> None:
        self.max_chars = max_chars
        self.lines = self._extract_clean_code()
        self.line_events = self._build_typing_timeline(self.lines)
        self.total_duration = self.line_events[-1][1] if self.line_events else 1.0

    def _strip_comments(self, source: str) -> list[str]:
        cleaned = list(source.splitlines())
        try:
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                if tok.type == tokenize.COMMENT:
                    row, col = tok.start[0] - 1, tok.start[1]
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
            return ["def build_snowglobe_3d():", "    return True"]

        all_lines = self._strip_comments(src)
        target_defs = ("def build_snowglobe_3d(", "    def render_ascii_buffers(")
        selected: list[str] = []

        for header in target_defs:
            start = next((i for i, ln in enumerate(all_lines) if ln.startswith(header)), -1)
            if start < 0:
                continue
            dedent_n = 4 if header.startswith("    ") else 0
            end = start + 1
            while end < len(all_lines):
                ln = all_lines[end]
                if dedent_n == 0 and (ln.startswith("def ") or ln.startswith("class ")):
                    break
                if dedent_n == 4 and (ln.startswith("    def ") or ln.startswith("class ")):
                    break
                end += 1
            for ln in all_lines[start:end]:
                dln = ln[dedent_n:] if dedent_n and ln.startswith(" " * dedent_n) else ln
                if len(dln) <= self.max_chars:
                    selected.append(dln)
                else:
                    indent_len = len(dln) - len(dln.lstrip(" "))
                    cont = " " * (indent_len + 4)
                    rem = dln
                    first = True
                    while len(rem) > self.max_chars:
                        lim = self.max_chars if first else (self.max_chars - len(cont))
                        cut = max(rem.rfind(", ", 0, lim), rem.rfind(" + ", 0, lim), rem.rfind(" * ", 0, lim))
                        if cut <= indent_len + 6:
                            cut = rem.rfind(" ", 0, lim)
                        if cut <= indent_len + 4:
                            cut = lim
                        head = rem[: cut + (1 if rem[cut : cut + 1] == "," else 0)].rstrip()
                        selected.append(head if first else cont + head.lstrip())
                        rem = rem[cut + (1 if rem[cut : cut + 1] == "," else 0) :].lstrip()
                        first = False
                    if rem:
                        selected.append(rem if first else cont + rem)
            if selected and selected[-1] != "":
                selected.append("")
        return selected if selected else all_lines[:80]

    def _build_typing_timeline(self, lines: list[str]) -> list[tuple[float, float, int, list[float]]]:
        events: list[tuple[float, float, int, list[float]]] = []
        cur_t = 0.06
        for idx, line in enumerate(lines):
            start_t = cur_t
            if not line.strip():
                cur_t += 0.04
                events.append((start_t, cur_t, 0, []))
                continue
            indent = len(line) - len(line.lstrip(" "))
            char_times: list[float] = [start_t] * indent
            for ci in range(indent, len(line)):
                ch = line[ci]
                if ch == " ":
                    step = 0.0038
                elif ch in "()[]{},.:":
                    step = 0.0072
                else:
                    step = 0.0058 + ((idx * 17 + ci * 31) % 7) * 0.0007
                cur_t += step
                char_times.append(cur_t)
            cur_t += 0.024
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
        prog = float(np.clip((loop_t - start_t) / max(0.01, end_t - start_t), 0.0, 1.0))
        return typed_lines, active_idx, active_idx + prog


# ---------------------------------------------------------------------------
# 2K QHD 글리프 아틀라스 + 3단 광학 블룸 + 4점 별빛 플레어 + 아이폰 세이프존 앱
# ---------------------------------------------------------------------------
def add_star_flare_np(
    arr: np.ndarray,
    cx: float,
    cy: float,
    radius: int,
    color: tuple[float, float, float],
    strength: float,
) -> None:
    """실시간 4점 별빛 렌즈 플레어 + 소프트 방사형 할로 합성."""
    if strength <= 0.01 or radius < 4:
        return
    h, w, _ = arr.shape
    x0 = max(0, int(cx - radius))
    x1 = min(w, int(cx + radius + 1))
    y0 = max(0, int(cy - radius))
    y1 = min(h, int(cy + radius + 1))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    core = np.exp(-((dist / (radius * 0.21)) ** 2)) * 0.88
    halo = np.exp(-((dist / (radius * 0.56)) ** 2)) * 0.42
    sp_w = max(1.6, radius * 0.026)
    spike_h = np.exp(-((np.abs(dy) / sp_w) ** 2)) * np.exp(-((np.abs(dx) / (radius * 0.88)) ** 1.25))
    spike_v = np.exp(-((np.abs(dx) / sp_w) ** 2)) * np.exp(-((np.abs(dy) / (radius * 0.88)) ** 1.25))
    val = (core + halo + 0.78 * (spike_h + spike_v)) * strength
    col = np.array(color, dtype=np.float32)[None, None, :]
    arr[y0:y1, x0:x1] += val[:, :, None] * col


class SnowGlobe3DApp:
    def __init__(self, drop_t: float = 5.0, show_code: bool = True, reels_hd: bool = False) -> None:
        pygame.init()
        self.drop_t = drop_t
        self.show_code = show_code
        self.reels_hd = reels_hd
        self.scene = SnowGlobe3DScene(drop_t=drop_t)

        if reels_hd:
            self.cw, self.ch = CELL_W_HD, CELL_H_HD
            self.art_w = ART_W_HD
            self.art_h = ART_H_HD
            self.bar_h = BAR_H_HD
            self.code_h = CODE_H_HD
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 24)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 23)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 9, bold=True)
            self.line_h = 36
            self.fade_h = 38
            # 아이폰 19.5:9 세이프존 적용 (2K 기준 좌우 150px 안전 여백!)
            self.pad_x = SAFE_PAD_X_HD
            self.num_x = SAFE_PAD_X_HD
            self.code_x = SAFE_PAD_X_HD + 66
        else:
            self.cw, self.ch = 2, 4
            self.art_w = COLS * self.cw
            self.art_h = ROWS * self.ch
            self.bar_h = 38
            self.code_h = 250
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 10)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 9)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 5, bold=True)
            self.line_h = 15
            self.fade_h = 16
            self.pad_x = 40
            self.num_x = 40
            self.code_x = 68

        self.glyph_masks = self._build_glyph_atlas(self.cw, self.ch)
        self.typer = LiveCodeTyper(max_chars=SAFE_CODE_CHARS)

        # 오로라 상단 & 오두막 하단 방사형 대기 아우라 마스크 사전 계산
        yy, xx = np.mgrid[0:self.art_h, 0:self.art_w].astype(np.float32)
        self._aura_top = np.exp(-(((xx - self.art_w * 0.50) / (self.art_w * 0.36)) ** 2 + ((yy - self.art_h * 0.35) / (self.art_h * 0.24)) ** 2))[:, :, None]
        self._aura_bot = np.exp(-(((xx - self.art_w * 0.49) / (self.art_w * 0.27)) ** 2 + ((yy - self.art_h * 0.64) / (self.art_h * 0.20)) ** 2))[:, :, None]

    def _load_font(self, names: tuple[str, ...], size: int, bold: bool = False) -> pygame.font.Font:
        for name in names:
            path = pygame.font.match_font(name, bold=bold)
            if path:
                return pygame.font.Font(path, size)
        return pygame.font.SysFont("monospace", size, bold=bold)

    def _build_glyph_atlas(self, cw: int, ch: int) -> np.ndarray:
        masks = np.zeros((len(ALL_CHARS), ch, cw), dtype=np.float32)
        for idx, ch_str in enumerate(ALL_CHARS):
            if ch_str == " ":
                continue
            s = self.font_glyph.render(ch_str, True, (255, 255, 255))
            cell = pygame.Surface((cw, ch))
            cell.fill((0, 0, 0))
            cell.blit(s, ((cw - s.get_width()) // 2, (ch - s.get_height()) // 2))
            arr = pygame.surfarray.array3d(cell)
            m = np.transpose(arr[:, :, 0], (1, 0)).astype(np.float32) / 255.0
            masks[idx] = np.clip(m * 1.24, 0.0, 1.0)
        return masks

    def _blur_surface(self, surf: pygame.Surface, divisor: int, gain: float) -> pygame.Surface:
        w, h = surf.get_size()
        sw, sh = max(2, w // divisor), max(2, h // divisor)
        small = pygame.transform.smoothscale(surf, (sw, sh))
        blurred = pygame.transform.smoothscale(small, (w, h))
        if gain < 0.99:
            arr = pygame.surfarray.pixels3d(blurred)
            arr[:] = (arr.astype(np.float32) * gain).astype(np.uint8)
            del arr
        return blurred

    def render_ascii_surface(self, char_buf: np.ndarray, rgb_buf: np.ndarray, stats: dict[str, Any]) -> pygame.Surface:
        masks = self.glyph_masks[char_buf]
        clamped = np.clip(rgb_buf, 0.0, 1.45)
        img_grid = masks[..., None] * clamped[:, :, None, None, :]
        grid_h, grid_w = ROWS * self.ch, COLS * self.cw
        canvas_f = img_grid.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        base_arr = np.full((self.art_h, self.art_w, 3), np.array([4.0 / 255.0, 5.0 / 255.0, 12.0 / 255.0], np.float32), dtype=np.float32)
        y_off = max(0, (self.art_h - grid_h) // 2)
        h_cp = min(grid_h, self.art_h - y_off)
        w_cp = min(grid_w, self.art_w)
        base_arr[y_off : y_off + h_cp, :w_cp] = np.maximum(base_arr[y_off : y_off + h_cp, :w_cp], canvas_f[:h_cp, :w_cp])

        reveal = float(stats["reveal"])
        flash = float(stats["flash"])

        # 3단 시네마틱 가우시안 광학 블룸 (발광체 중심 추출로 눈밭/눈사람 디테일은 또렷하게 보존!)
        hi_thresh = 0.24 if reveal < 0.1 else 0.50
        hi = np.clip((base_arr - hi_thresh) / (1.0 - hi_thresh), 0.0, 1.0)
        hw, hh = max(2, self.art_w // 2), max(2, self.art_h // 2)
        qw, qh = max(2, self.art_w // 4), max(2, self.art_h // 4)
        hi_pil = Image.fromarray(np.clip(hi * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        hi_half = hi_pil.resize((hw, hh), Image.Resampling.BILINEAR)
        hi_quad = hi_half.resize((qw, qh), Image.Resampling.BILINEAR)

        r1 = 4.5 if self.reels_hd else 2.2
        r2 = 13.0 if self.reels_hd else 6.0
        r3 = 22.0 if self.reels_hd else 10.0

        g1 = np.asarray(hi_half.filter(ImageFilter.GaussianBlur(radius=r1)).resize((self.art_w, self.art_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        if reveal > 0.01 or flash > 0.01:
            g2 = np.asarray(hi_half.filter(ImageFilter.GaussianBlur(radius=r2)).resize((self.art_w, self.art_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            g3 = np.asarray(hi_quad.filter(ImageFilter.GaussianBlur(radius=r3)).resize((self.art_w, self.art_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            comp = (
                base_arr * (1.03 + 0.06 * reveal + 0.06 * flash)
                + g1 * (0.40 + 0.34 * reveal + 0.22 * flash)
                + g2 * (0.72 * reveal + 0.30 * flash)
                + g3 * (0.82 * reveal + 0.34 * flash)
            )
            # 돔 상단 북극 오로라 에메랄드-바이올렛 대기광 + 하단 오두막 황금빛 대기광!
            comp += self._aura_top * np.array([0.09, 0.23, 0.28], dtype=np.float32)[None, None, :] * (reveal + 0.42 * flash)
            comp += self._aura_bot * np.array([0.21, 0.12, 0.03], dtype=np.float32)[None, None, :] * (reveal + 0.38 * flash)
        else:
            comp = base_arr + g1 * 0.42

        # 3D 추적형 4점 별빛 렌즈 플레어 합성!
        for fx_n, fy_n, r_sc, f_col, f_str in stats["flares"]:
            add_star_flare_np(
                comp,
                fx_n * self.art_w,
                y_off + fy_n * grid_h,
                int(round(r_sc * self.art_w)),
                f_col,
                f_str,
            )

        canvas_u8 = np.clip(comp * 255.0, 0, 255).astype(np.uint8)
        return pygame.surfarray.make_surface(np.transpose(canvas_u8, (1, 0, 2)))

    def _blit_highlighted_code(self, target: pygame.Surface, text: str, x: int, y: int) -> int:
        cur_x = x
        pos = 0
        for m in TOKEN_RE.finditer(text):
            if m.start() > pos:
                s = self.font_code.render(text[pos : m.start()], True, (212, 206, 224))
                target.blit(s, (cur_x, y))
                cur_x += s.get_width()
            col = TOKEN_COLORS.get(m.lastgroup or "ident", (212, 206, 224))
            s = self.font_code.render(m.group(0), True, col)
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
            pos = m.end()
        if pos < len(text):
            s = self.font_code.render(text[pos:], True, (212, 206, 224))
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
        return cur_x

    def render_frame(self, t: float, paused: bool = False) -> pygame.Surface:
        char_buf, rgb_buf, stats = self.scene.render_ascii_buffers(t)
        art_surf = self.render_ascii_surface(char_buf, rgb_buf, stats)
        if not self.show_code:
            return art_surf

        total_h = self.art_h + self.bar_h + self.code_h
        frame = pygame.Surface((self.art_w, total_h))
        frame.fill((7, 8, 14))
        frame.blit(art_surf, (0, 0))

        is_lit = bool(stats["is_lit"])
        pygame.draw.rect(frame, (10, 11, 18), (0, self.art_h, self.art_w, self.bar_h))
        border_col = (54, 128, 124) if is_lit else (34, 46, 72)
        bw = 3 if self.reels_hd else 1
        pygame.draw.line(frame, border_col, (0, self.art_h), (self.art_w, self.art_h), bw)
        pygame.draw.line(frame, (24, 28, 44), (0, self.art_h + self.bar_h - bw), (self.art_w, self.art_h + self.bar_h - bw), bw)

        px = self.pad_x
        y1 = self.art_h + (12 if self.reels_hd else 5)
        y2 = self.art_h + (46 if self.reels_hd else 20)

        mode_txt = "aurora ON" if is_lit else "arctic night"
        line1_l = f"{mode_txt} · snow {int(stats['vortex_snow']):3d} · {float(stats['rot_deg']):05.1f}°"
        line2_l = "korea_dotart · snowglobe_3d.py · 2K"
        line1_r = f"t {t:05.2f}s"
        line2_r = "paused" if paused else f"{FPS} fps"

        c_main = (128, 242, 218) if is_lit else (142, 178, 228)
        c_dim = (132, 138, 164)

        frame.blit(self.font_ui.render(line1_l, True, c_main), (px, y1))
        frame.blit(self.font_ui.render(line2_l, True, c_dim), (px, y2))
        r1 = self.font_ui.render(line1_r, True, c_dim)
        r2 = self.font_ui.render(line2_r, True, c_dim)
        frame.blit(r1, (self.art_w - r1.get_width() - px, y1))
        frame.blit(r2, (self.art_w - r2.get_width() - px, y2))

        code_area = pygame.Surface((self.art_w, self.code_h))
        code_area.fill((7, 8, 14))
        typed_lines, active_idx, smooth_row = self.typer.get_typed_state(t)

        anchor_row = (self.code_h * 0.62) / float(self.line_h)
        top_pad = 22 if self.reels_hd else 8
        scroll_px = max(0.0, smooth_row - anchor_row) * self.line_h

        for row_idx, (ln_num, txt) in enumerate(typed_lines):
            y = int(round(top_pad + row_idx * self.line_h - scroll_px))
            if y < -self.line_h or y > self.code_h:
                continue
            is_act = row_idx == active_idx
            if is_act:
                hl = (16, 26, 34) if is_lit else (14, 18, 32)
                pygame.draw.rect(code_area, hl, (0, y - 3, self.art_w, self.line_h + 3))
            num_col = (150, 206, 202) if is_act else (64, 66, 90)
            code_area.blit(self.font_code.render(f"{ln_num:3d}", True, num_col), (self.num_x, y))
            end_x = self._blit_highlighted_code(code_area, txt, self.code_x, y)
            if is_act:
                ca_b = 0.68 + 0.32 * math.sin(t * 10.0)
                cw_c = 13 if self.reels_hd else 5
                ch_c = self.line_h - (8 if self.reels_hd else 3)
                cur_c = (int(120 * ca_b), int(244 * ca_b), int(218 * ca_b)) if is_lit else (int(142 * ca_b), int(198 * ca_b), int(248 * ca_b))
                pygame.draw.rect(code_area, cur_c, (end_x + (4 if self.reels_hd else 1), y + 3, cw_c, ch_c))

        for fy in range(self.fade_h):
            alpha = int(255 * (1.0 - fy / float(self.fade_h)))
            fade_row = pygame.Surface((self.art_w, 1), pygame.SRCALPHA)
            fade_row.fill((7, 8, 14, alpha))
            code_area.blit(fade_row, (0, fy))
            code_area.blit(fade_row, (0, self.code_h - 1 - fy))

        frame.blit(code_area, (0, self.art_h + self.bar_h))
        return frame

    def save_png(self, path: str | Path, t: float) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.render_frame(t), str(out))
        return out

    def export_mp4(
        self,
        path: str | Path,
        seconds: float = 18.0,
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
        step = max(1, n_frames // 6)

        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        ]
        if audio_path is not None:
            ap = Path(audio_path)
            if not ap.exists():
                raise FileNotFoundError(f"오디오 파일을 찾을 수 없습니다: {ap}")
            fade_out = max(0.0, seconds - 1.8)
            cmd += [
                "-ss", f"{audio_start:.2f}", "-t", f"{seconds:.2f}", "-i", str(ap),
                "-map", "0:v:0", "-map", "1:a:0",
                "-af", f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out:.2f}:d=1.8",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
            ]
        cmd += [
            "-c:v", "libx264", "-preset", "medium", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                surf = first_surf if i == 0 else self.render_frame(i / float(fps))
                proc.stdin.write(pygame.image.tobytes(surf, "RGB"))
                if (i + 1) % step == 0 or i + 1 == n_frames:
                    print(f"  [MP4] {i + 1}/{n_frames} ({int(round((i + 1) * 100 / n_frames))}%)", flush=True)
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
        pygame.display.set_caption(f"3D ASCII Snow Globe (drop={self.drop_t:.1f}s)")
        clock = pygame.time.Clock()
        t, paused, shot_idx = 0.0, False, 1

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
                        t = max(0.0, self.drop_t - 1.2)
                    elif event.key == pygame.K_c:
                        self.show_code = not self.show_code
                        nh = self.art_h + self.bar_h + self.code_h if self.show_code else self.art_h
                        screen = pygame.display.set_mode((self.art_w, nh))
                    elif event.key == pygame.K_s:
                        out = Path(__file__).parent / "output" / f"snowglobe_{shot_idx:02d}.png"
                        self.save_png(out, t)
                        print(f"[PNG 저장 완료] {out}")
                        shot_idx += 1
                    elif event.key == pygame.K_m:
                        out = Path(__file__).parent / "output" / "snowglobe_3d_ascii_18s.mp4"
                        print("[2K QHD 1440x2560 18초 3D 오로라 스노우볼 MP4 렌더링 중...]")
                        hd = SnowGlobe3DApp(drop_t=self.drop_t, show_code=self.show_code, reels_hd=True)
                        hd.export_mp4(out, seconds=18.0, fps=FPS)
                        print(f"[MP4 저장 완료] {out}")
            if not paused:
                t += dt
            screen.blit(self.render_frame(t, paused=paused), (0, 0))
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="100% 오리지널 2K QHD 3D ASCII 북극 오로라 스노우볼 릴스 (288x184 · 1440x2560)")
    parser.add_argument("--drop", type=float, default=5.0, help="오로라 점화 & 소용돌이 눈보라 시작 시각(초, 기본 5.0초)")
    parser.add_argument("--preview", type=str, help="프리뷰 PNG 저장 경로")
    parser.add_argument("--mp4", type=str, help="2K QHD 1440x2560 릴스 MP4 저장 경로")
    parser.add_argument("--audio", type=str, help="MP4에 합성할 로컬 오디오 파일")
    parser.add_argument("--audio-start", type=float, default=0.0, help="오디오 시작 지점(초)")
    parser.add_argument("--seconds", type=float, default=18.0, help="영상 길이(초, 기본 18초)")
    parser.add_argument("--time", type=float, default=7.5, help="프리뷰 시각(초)")
    parser.add_argument("--reels", action="store_true", help="2K QHD 1440x2560 고해상도 렌더링")
    parser.add_argument("--art-only", action="store_true", help="하단 코드 패널 없이 3D 스노우볼만 출력")
    args = parser.parse_args()

    use_hd = args.reels or bool(args.mp4)
    app = SnowGlobe3DApp(drop_t=args.drop, show_code=not args.art_only, reels_hd=use_hd)

    if args.preview:
        out = app.save_png(args.preview, t=args.time)
        print(f"Preview saved: {out}")
        pygame.quit()
        return

    if args.mp4:
        out = app.export_mp4(
            args.mp4,
            seconds=args.seconds,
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
