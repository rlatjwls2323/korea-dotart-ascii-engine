"""
ascii_3d_engine.py — 초고밀도 3D 포인트 클라우드 ASCII 릴스 엔진 (216x138 격자 · 5x9px 글리프)
  1) 기본 모드 (3D 크리스마스 트리):
     - 초고밀도 216x138 ASCII 셰이더 (` .:-=+*xX%#@`) + 솔리드 뒷면 컬링(Back-Face Culling)
     - 약 13만 개 3D 포인트 (구멍 0% 초고밀도 상자·균일 격자 입체 별·900점 피보나치 구슬)
     - 0.0 ~ drop-0.8s : 3D 눈밭 회전 + 28단 3D 전나무 솔잎 성장 빌드업
     - drop-0.8 ~ drop : 황금 나선 가랜드 점화 + 별 스파크
     - drop ~ end      : 하이라이트 '짠!' 180개 정밀 LED 전구, 28개 광택 구슬,
                         입체 5각 별 광선, 6개 3D 포장 선물상자·리본 보우 동시 점등 + 360° 회전
  2) 범용 3D 모델 모드 (--obj model.obj):
     사실적인 3D 고양이·인물·캐릭터·오브젝트(.obj) 표면에서 9만 점을 샘플링해
     동일한 초고밀도 3D 회전 ASCII + 비트 드롭 리빌 릴스로 변환!

조작 키 (실시간 창):
  [SPACE] 일시정지 / 재생
  [R]     처음(t=0)부터 다시 재생
  [D]     드롭 1.2초 직전으로 점프
  [C]     하단 코드 패널 ON / OFF
  [S]     현재 화면 PNG 저장 (output/)
  [M]     1080x1920 18초 릴스 MP4 내보내기 (output/)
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
# 초고밀도 ASCII 그리드 & 1080x1920 Full HD 레이아웃 상수
# ---------------------------------------------------------------------------
TAU = 2.0 * math.pi
FPS = 30

# 아트 영역: 1080 x 1248 (216 cols x 138 rows, 셀 크기 5x9px -> 총 29,808 ASCII 셀!)
COLS, ROWS = 216, 138
CELL_W_HD, CELL_H_HD = 5, 9
ART_W_HD = COLS * CELL_W_HD            # 1080
ART_H_HD = 1248                         # 138*9 = 1242 + 상하 여백 6px
BAR_H_HD = 64                           # 2줄 텔레메트리 HUD
CODE_H_HD = 1920 - ART_H_HD - BAR_H_HD  # 608

# 대칭적이고 정갈한 ASCII 셰이딩 램프 (거친 쉼표/세미콜론 제거!)
SHADE_RAMP = " .:-=+*xX%#@"
N_RAMP = len(SHADE_RAMP)
EXTRA_CHARS = "/\\|"
ALL_CHARS = SHADE_RAMP + EXTRA_CHARS
IDX_SLASH = ALL_CHARS.index("/")
IDX_BSLASH = ALL_CHARS.index("\\")
IDX_PIPE = ALL_CHARS.index("|")
IDX_DASH = ALL_CHARS.index("-")
IDX_STAR = ALL_CHARS.index("*")
IDX_DOT = ALL_CHARS.index(".")
IDX_AT = ALL_CHARS.index("@")

# 파트 ID 상수
K_GROUND = 0
K_TRUNK = 1
K_NEEDLE = 2
K_SNOW_BRANCH = 3
K_GARLAND = 4
K_ORNAMENT = 5
K_LIGHT = 6
K_STAR = 7
K_GIFT = 8
K_RIBBON = 9
K_OBJ = 10


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def fib_sphere(n: int) -> np.ndarray:
    """피보나치 황금각으로 3D 구 표면에 균일하게 n개의 단위 벡터 생성."""
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    th = math.pi * (3.0 - math.sqrt(5.0)) * i
    return np.stack([r * np.cos(th), y, r * np.sin(th)], axis=-1).astype(np.float32)


def tree_envelope(f: np.ndarray | float) -> np.ndarray | float:
    """트리 높이 비율 f(0=바닥, 1=꼭대기)에 따른 우아한 전나무 반지름 곡선."""
    return 0.03 + 0.85 * (np.clip(1.0 - f, 0.0, 1.0) ** 1.08)


def _point_in_star5(x: np.ndarray, y: np.ndarray, r_out: float, r_in: float) -> tuple[np.ndarray, np.ndarray]:
    """5각 별 내부 마스크와 가장자리 거리(베벨 입체 높이용)를 벡터화로 계산."""
    ang = np.arctan2(y, x) - math.pi * 0.5
    ang = (ang + math.pi) % TAU - math.pi
    sector = TAU / 5.0
    a_loc = np.abs(((ang + sector * 0.5) % sector) - sector * 0.5)
    # 섹터 내 반지름 경계선 (꼭지점 r_out -> 오목점 r_in 직선 보간)
    t_s = a_loc / (sector * 0.5)
    r_bound = (r_out * r_in) / (r_in * (1.0 - t_s) + r_out * t_s + 1e-6)
    r_cur = np.sqrt(x * x + y * y)
    inside = r_cur <= r_bound
    edge_dist = np.clip((r_bound - r_cur) / max(r_out, 1e-5), 0.0, 1.0)
    return inside, edge_dist


class Parts:
    """수십만 개의 3D 점(좌표·법선·색상·파트종류·등장시각·위상·광택)을 모으는 컨테이너."""

    def __init__(self) -> None:
        self.P: list[np.ndarray] = []
        self.N: list[np.ndarray] = []
        self.C: list[np.ndarray] = []
        self.K: list[np.ndarray] = []
        self.T0: list[np.ndarray] = []
        self.PH: list[np.ndarray] = []
        self.SH: list[np.ndarray] = []

    def add(
        self,
        p: np.ndarray,
        n: np.ndarray,
        col: np.ndarray | tuple[float, float, float],
        kind: int,
        t0: np.ndarray | float,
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
        t_arr = np.broadcast_to(np.asarray(t0, dtype=np.float32), (m,)).copy()
        ph_arr = np.broadcast_to(np.asarray(ph, dtype=np.float32), (m,)).copy()
        sh_arr = np.broadcast_to(np.asarray(shine, dtype=np.float32), (m,)).copy()

        self.P.append(p_arr)
        self.N.append(n_arr)
        self.C.append(c_arr)
        self.K.append(k_arr)
        self.T0.append(t_arr)
        self.PH.append(ph_arr)
        self.SH.append(sh_arr)

    def pack(self) -> dict[str, np.ndarray]:
        return {
            "P": np.concatenate(self.P, axis=0),
            "N": np.concatenate(self.N, axis=0),
            "C": np.concatenate(self.C, axis=0),
            "K": np.concatenate(self.K, axis=0),
            "T0": np.concatenate(self.T0, axis=0),
            "PH": np.concatenate(self.PH, axis=0),
            "SH": np.concatenate(self.SH, axis=0),
        }


# ---------------------------------------------------------------------------
# 1) 초고밀도 3D ASCII 크리스마스 트리 빌더 (구멍 0% · 약 13만 3D 포인트)
# ---------------------------------------------------------------------------
def build_christmas_tree_3d(drop_t: float = 5.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20261225)
    q = Parts()

    # 트리 밑단(y0=0.45)을 선물상자(y=0..0.28) 위로 깔끔하게 분리해 관통/겹침 완전 차단!
    y0, y1 = 0.45, 2.08
    grow_start = 0.45
    grow_span = max(1.8, drop_t - 1.15)

    # 1) 초고밀도 3D 눈밭 바닥 그리드 (136x136)
    gx = np.linspace(-2.0, 2.0, 136, dtype=np.float32)
    gz = np.linspace(-2.0, 2.0, 136, dtype=np.float32)
    xx, zz = np.meshgrid(gx, gz)
    rr = np.sqrt(xx * xx + zz * zz)
    mask_g = rr <= 1.96
    px_g, pz_g, rr_g = xx[mask_g], zz[mask_g], rr[mask_g]
    py_g = -0.01 + 0.010 * np.sin(px_g * 3.1) * np.cos(pz_g * 2.7)
    p_ground = np.stack([px_g, py_g, pz_g], axis=-1)
    fade = np.clip(1.0 - (rr_g / 1.96) ** 1.9, 0.06, 1.0)
    center_ao = 0.56 + 0.44 * np.clip(rr_g / 0.92, 0.0, 1.0)
    g_col = np.array([0.58, 0.64, 0.76], dtype=np.float32)[None, :] * (fade * center_ao)[:, None]
    q.add(p_ground, (0.0, 1.0, 0.0), g_col, K_GROUND, t0=0.0, ph=rr_g * 2.5, shine=0.10)

    # 2) 초고밀도 3D 나무 기둥 (원통 64x96 -> 빈틈 0%)
    h_vals = np.linspace(0.0, 0.52, 64, dtype=np.float32)
    a_vals = np.linspace(0.0, TAU, 96, endpoint=False, dtype=np.float32)
    hh, aa = np.meshgrid(h_vals, a_vals)
    r_tr = 0.105 - 0.02 * (hh / 0.52)
    p_tr = np.stack([r_tr * np.cos(aa), hh, r_tr * np.sin(aa)], axis=-1).reshape(-1, 3)
    n_tr = np.stack([np.cos(aa), np.zeros_like(aa), np.sin(aa)], axis=-1).reshape(-1, 3)
    bark = (0.72 + 0.28 * np.sin(hh * 65.0 + aa * 4.0)).reshape(-1, 1)
    q.add(p_tr, n_tr, np.array([0.46, 0.27, 0.15], dtype=np.float32) * bark, K_TRUNK, t0=0.35, shine=0.06)

    # 3) 28단 3D 처진 전나무 가지 & 솔잎 (초고밀도 ~6.5만 점, 밑단 가지가 상자 위로 깔끔히 떨어짐!)
    tiers = np.linspace(y0, y1, 28, dtype=np.float32)
    branch_tips: list[tuple[np.ndarray, float]] = []

    for i, y in enumerate(tiers):
        f = float((y - y0) / (y1 - y0))
        R = float(tree_envelope(f))
        nb = int(8 + 13 * (1.0 - f))
        for b in range(nb):
            a = TAU * b / nb + i * 0.618034 * TAU + float(rng.normal(0.0, 0.065))
            L = R * float(rng.uniform(0.86, 1.05))
            n_pts = int(150 + 760 * L)
            s = (rng.random(n_pts) ** 0.60).astype(np.float32)

            d = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
            side = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)

            spread = (0.028 + 0.105 * s) * rng.normal(0.0, 1.0, n_pts).astype(np.float32)
            vert_j = (0.018 + 0.048 * s) * rng.normal(0.0, 1.0, n_pts).astype(np.float32)
            sl = s * L
            # 가지 처짐을 제어해 최하단 솔잎이 y >= 0.30 위에 깔끔하게 걸리도록 유지
            yy = np.maximum(0.30, y + 0.055 * sl - 0.17 * (sl * sl) + vert_j)
            p = d[None, :] * sl[:, None] + side[None, :] * spread[:, None]
            p[:, 1] = yy

            nrm = d[None, :] * 0.74 + np.array([0.0, 0.56, 0.0], dtype=np.float32) + side[None, :] * (spread[:, None] * 2.0)
            ao = (0.30 + 0.70 * (s ** 1.15)).astype(np.float32)
            tone = ao * rng.uniform(0.78, 1.14, n_pts).astype(np.float32)

            base_g = np.array([0.06, 0.31, 0.14], dtype=np.float32) + np.array([0.06, 0.25, 0.09], dtype=np.float32) * (s[:, None] * 0.8 + f * 0.2)
            col = base_g * tone[:, None]
            t_birth = grow_start + grow_span * f + 0.22 * s

            is_snow = (s > 0.52) & (vert_j > 0.015) & (rng.random(n_pts) < 0.055)
            q.add(p[~is_snow], nrm[~is_snow], col[~is_snow], K_NEEDLE, t0=t_birth[~is_snow], ph=rng.uniform(0, TAU, np.sum(~is_snow)), shine=0.06)
            if np.any(is_snow):
                q.add(p[is_snow], (0.0, 1.0, 0.0), (0.86, 0.92, 1.04), K_SNOW_BRANCH, t0=t_birth[is_snow] + 0.10, shine=0.20)

            tip_y = max(0.35, float(y + 0.055 * L * 0.94 - 0.17 * (L * 0.94) ** 2))
            tip = np.array([d[0] * L * 0.94, tip_y, d[2] * L * 0.94], dtype=np.float32)
            branch_tips.append((tip, f))

    # 4) 3D 황금 나선 틴셀 가랜드 (초고밀도 4,200점 -> 끊김 없는 매끈한 황금 리본)
    u_g = np.linspace(0.0, 1.0, 4200, dtype=np.float32)
    turns = 4.2
    f_g = 1.0 - u_g
    yg = y0 + 0.08 + (y1 - y0 - 0.14) * f_g
    ag = TAU * turns * u_g + 0.6
    swag = -0.048 * np.abs(np.sin(ag * 2.5))
    rg = tree_envelope(f_g) * 1.02 + 0.025
    p_gar = np.stack([rg * np.cos(ag), yg + swag, rg * np.sin(ag)], axis=-1)
    n_gar = np.stack([np.cos(ag), np.full_like(ag, 0.35), np.sin(ag)], axis=-1)
    t_gar = (drop_t - 0.85) + 0.82 * u_g
    q.add(p_gar, n_gar, (1.18, 0.88, 0.34), K_GARLAND, t0=t_gar, ph=u_g * 36.0, shine=0.80)

    # 5) 초고밀도 3D 유리 오너먼트 구슬 28개 (구슬당 900개 피보나치 점 + 뒷면 컬링 -> 구멍 0% 매끈한 3D 구체!)
    orn_colors = [
        (1.06, 0.10, 0.16),   # 깊은 루비 레드
        (1.14, 0.78, 0.20),   # 앤틱 샴페인 골드
        (0.98, 0.12, 0.19),   # 크림슨 레드
        (0.22, 0.54, 1.00),   # 사파이어 아이스
        (1.06, 0.26, 0.24),   # 로즈 루비
    ]
    sphere_unit = fib_sphere(900)
    rng.shuffle(branch_tips)
    placed_orns: list[np.ndarray] = []
    for tip, f in branch_tips:
        if len(placed_orns) >= 28:
            break
        if f < 0.06 or f > 0.86:
            continue
        if any(float(np.linalg.norm(tip - prev)) < 0.27 for prev in placed_orns):
            continue
        placed_orns.append(tip)
        rad = float(rng.uniform(0.060, 0.074)) * (1.06 - 0.22 * f)
        c_rgb = orn_colors[len(placed_orns) % len(orn_colors)]
        p_ball = tip[None, :] + sphere_unit * rad
        t_orn = drop_t + float(rng.uniform(0.0, 0.16))
        q.add(p_ball, sphere_unit, c_rgb, K_ORNAMENT, t0=t_orn, ph=float(rng.uniform(0, TAU)), shine=0.96)

    # 6) 3D 반짝이는 정밀 꼬마전구 180개 (1점 정밀 LED -> 번짐·뭉개짐 없이 보석처럼 또렷!)
    light_palette = [
        (1.42, 1.14, 0.56),   # 웜 골드
        (1.38, 1.28, 0.96),   # 샴페인 화이트
        (1.40, 0.84, 0.42),   # 앰버
        (1.36, 0.40, 0.46),   # 루비 글로우
    ]
    n_lights = 180
    u_l = np.linspace(0.02, 0.98, n_lights, dtype=np.float32)
    for idx in range(n_lights):
        f_l = float(1.0 - u_l[idx])
        ang = TAU * 7.5 * u_l[idx] + float(rng.normal(0.0, 0.28))
        r_l = float(tree_envelope(f_l)) * float(rng.uniform(0.84, 1.07))
        y_l = y0 + 0.05 + (y1 - y0 - 0.07) * f_l + float(rng.normal(0.0, 0.025))
        ctr = np.array([[r_l * math.cos(ang), y_l, r_l * math.sin(ang)]], dtype=np.float32)
        col_l = light_palette[idx % len(light_palette)]
        t_lit = drop_t + 0.20 * (1.0 - f_l) * float(rng.uniform(0.2, 1.0))
        q.add(ctr, (0.0, 1.0, 0.0), col_l, K_LIGHT, t0=t_lit, ph=float(rng.uniform(0, TAU)), shine=1.2)

    # 7) 구멍 0% 균일 격자 베벨 3D 5각 별 (61x61 정규 격자 -> 트리 꼭대기 위 cleanly 분리!)
    star_cy = y1 + 0.22
    r_out, r_in, depth_z = 0.175, 0.078, 0.055
    gs = np.linspace(-r_out, r_out, 61, dtype=np.float32)
    sx_g, sy_g = np.meshgrid(gs, gs)
    sx_f, sy_f = sx_g.ravel(), sy_g.ravel()
    in_s, edist = _point_in_star5(sx_f, sy_f, r_out, r_in)
    sx_i, sy_i, ed_i = sx_f[in_s], sy_f[in_s], edist[in_s]
    sz_i = depth_z * (0.28 + 0.72 * ed_i)
    # 카메라(-Z)를 향하는 앞면(-z)과 뒷면(+z)의 정확한 외향 법선
    n_front = unit(np.stack([sx_i * 0.45, sy_i * 0.45, np.full_like(sx_i, -1.0)], axis=-1))
    n_back = unit(np.stack([sx_i * 0.45, sy_i * 0.45, np.full_like(sx_i, 1.0)], axis=-1))
    p_s_front = np.stack([sx_i, sy_i + star_cy, -sz_i], axis=-1)
    p_s_back = np.stack([sx_i, sy_i + star_cy, sz_i], axis=-1)
    q.add(p_s_front, n_front, (1.42, 1.24, 0.56), K_STAR, t0=drop_t - 0.18, ph=0.0, shine=1.15)
    q.add(p_s_back, n_back, (1.42, 1.24, 0.56), K_STAR, t0=drop_t - 0.18, ph=0.0, shine=1.15)

    # 8) 구멍 0% 초고밀도 3D 포장 선물상자 6개 + 십자 리본 + 윗면 리본 보우!
    #    (트리 밑단 y=0.30 아래 공간에 깔끔히 안착 -> 솔잎과 절대 겹치지 않음!)
    gift_specs = [
        # (angle_deg, dist, w, h, d, yaw_deg, box_rgb, ribbon_rgb)
        (20,  0.80, 0.36, 0.25, 0.30, 18, (0.94, 0.16, 0.22), (1.32, 1.06, 0.44)),
        (82,  0.84, 0.30, 0.27, 0.28, 42, (0.16, 0.56, 0.36), (1.28, 0.26, 0.32)),
        (142, 0.78, 0.38, 0.24, 0.32, 12, (0.96, 0.88, 0.74), (0.98, 0.16, 0.24)),
        (204, 0.82, 0.32, 0.26, 0.30, 35, (0.20, 0.38, 0.86), (1.34, 1.08, 0.46)),
        (264, 0.80, 0.36, 0.24, 0.28, 58, (0.82, 0.16, 0.36), (1.28, 1.18, 0.92)),
        (324, 0.86, 0.28, 0.22, 0.26, 25, (0.92, 0.64, 0.22), (0.98, 0.16, 0.22)),
    ]
    for gi, (ang_d, dist, bw, bh, bd, yaw_d, b_rgb, r_rgb) in enumerate(gift_specs):
        ang = math.radians(ang_d)
        yaw = math.radians(yaw_d)
        cx, cz = dist * math.cos(ang), dist * math.sin(ang)
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)

        def rot_y(pts_local: np.ndarray) -> np.ndarray:
            x, y, z = pts_local[:, 0], pts_local[:, 1], pts_local[:, 2]
            return np.stack([x * cy_r + z * sy_r + cx, y, -x * sy_r + z * cy_r + cz], axis=-1)

        def rot_n(n_local: tuple[float, float, float]) -> tuple[float, float, float]:
            nx, ny, nz = n_local
            return (nx * cy_r + nz * sy_r, ny, -nx * sy_r + nz * cy_r)

        t_gift = drop_t + 0.06 + gi * 0.04
        faces = [
            ((1, 0, 0), (0, 0, 1), (0, bh, 0),       (0, 1, 0),  bw, bd),
            ((1, 0, 0), (0, 1, 0), (0, bh/2, bd/2),  (0, 0, 1),  bw, bh),
            ((1, 0, 0), (0, 1, 0), (0, bh/2, -bd/2), (0, 0, -1), bw, bh),
            ((0, 0, 1), (0, 1, 0), (bw/2, bh/2, 0),  (1, 0, 0),  bd, bh),
            ((0, 0, 1), (0, 1, 0), (-bw/2, bh/2, 0), (-1, 0, 0), bd, bh),
        ]
        for ua, va, off, nrm_l, ul, vl in faces:
            # 216x138 화면에서도 칸당 2.5점 이상 보장 -> 구멍 0% 단단한 3D 직육면체!
            nu = max(30, int(ul * 155))
            nv = max(24, int(vl * 115))
            gu, gv = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(-0.5, 0.5, nv))
            gu, gv = gu.ravel().astype(np.float32), gv.ravel().astype(np.float32)
            u_vec = np.array(ua, dtype=np.float32) * ul
            v_vec = np.array(va, dtype=np.float32) * vl
            off_v = np.array(off, dtype=np.float32)
            pts_l = off_v[None, :] + gu[:, None] * u_vec[None, :] + gv[:, None] * v_vec[None, :]
            if nrm_l == (0, 1, 0):
                is_rib = (np.abs(gu) < 0.13) | (np.abs(gv) < 0.13)
            else:
                is_rib = np.abs(gu) < 0.13
            pts_w = rot_y(pts_l)
            nrm_w = rot_n(nrm_l)
            q.add(pts_w[~is_rib], nrm_w, b_rgb, K_GIFT, t0=t_gift, shine=0.18)
            if np.any(is_rib):
                q.add(pts_w[is_rib], nrm_w, r_rgb, K_RIBBON, t0=t_gift, shine=0.82)

        # 선물 상자 윗면 3D 리본 보우(매듭 루프)
        tb = np.linspace(0.0, TAU, 180, dtype=np.float32)
        bow_r = 0.065 * np.abs(np.sin(tb * 2.0))
        bx = bow_r * np.cos(tb)
        bz = bow_r * np.sin(tb) * 0.55
        by = bh + 0.015 + 0.035 * np.abs(np.sin(tb * 2.0))
        q.add(rot_y(np.stack([bx, by, bz], axis=-1)), (0.0, 1.0, 0.0), r_rgb, K_RIBBON, t0=t_gift, shine=0.90)

    star_top = np.array([0.0, star_cy, 0.0], dtype=np.float32)
    return q.pack(), star_top


# ---------------------------------------------------------------------------
# 2) 범용 Wavefront .obj 3D 모델 로더 (9만 점 초고밀도 표면 샘플링 + 법선 자동 보정)
# ---------------------------------------------------------------------------
OBJ_PALETTES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "champagne": ((0.96, 0.88, 0.74), (1.35, 1.08, 0.62)),
    "ginger":    ((0.92, 0.54, 0.26), (1.28, 0.94, 0.66)),  # 사실적 치즈 고양이 톤
    "silver":    ((0.78, 0.86, 0.98), (1.26, 1.32, 1.44)),  # 러시안블루/실버 조각상 톤
    "cyber":     ((0.36, 0.92, 1.12), (1.24, 0.46, 0.96)),  # 네온 사이버펑크 톤
    "sunset":    ((1.06, 0.52, 0.44), (1.36, 0.94, 0.50)),  # 김서울 노을 시그니처 톤
}


def load_obj_point_cloud(
    obj_path: str | Path,
    n_samples: int = 90000,
    drop_t: float = 5.0,
    palette_name: str = "champagne",
    with_snow: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Wavefront .obj 파일을 읽어 정규화 + 법선 자동 보정 + 면적 비례 9만 점 균일 샘플링."""
    path = Path(obj_path)
    if not path.exists():
        raise FileNotFoundError(f".obj 파일을 찾을 수 없습니다: {path}")

    verts: list[tuple[float, float, float]] = []
    vnorms: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    tri_vn: list[tuple[int, int, int]] = []

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vn" and len(parts) >= 4:
            vnorms.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "f" and len(parts) >= 4:
            f_v: list[int] = []
            f_n: list[int] = []
            for tok in parts[1:]:
                comps = tok.split("/")
                vi = int(comps[0])
                vi = vi - 1 if vi > 0 else len(verts) + vi
                f_v.append(vi)
                if len(comps) >= 3 and comps[2]:
                    ni = int(comps[2])
                    ni = ni - 1 if ni > 0 else len(vnorms) + ni
                    f_n.append(ni)
                else:
                    f_n.append(-1)
            for k in range(1, len(f_v) - 1):
                tris.append((f_v[0], f_v[k], f_v[k + 1]))
                tri_vn.append((f_n[0], f_n[k], f_n[k + 1]))

    if not verts or not tris:
        raise ValueError(f"유효한 3D 메시(v/f)를 찾을 수 없습니다: {path}")

    V = np.asarray(verts, dtype=np.float32)
    T = np.asarray(tris, dtype=np.int32)
    TN = np.asarray(tri_vn, dtype=np.int32)

    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    center_xz = (vmin + vmax) * 0.5
    extent = float(np.max(vmax - vmin))
    scale = 1.82 / max(extent, 1e-6)
    V[:, 0] = (V[:, 0] - center_xz[0]) * scale
    V[:, 2] = (V[:, 2] - center_xz[2]) * scale
    V[:, 1] = (V[:, 1] - vmin[1]) * scale + 0.04

    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    total_area = float(np.sum(areas))
    if total_area < 1e-10:
        raise ValueError("3D 메시 표면적이 0입니다.")

    probs = areas / total_area
    rng = np.random.default_rng(2026)
    tri_idx = rng.choice(len(T), size=n_samples, p=probs)

    r1 = np.sqrt(rng.random(n_samples).astype(np.float32))
    r2 = rng.random(n_samples).astype(np.float32)
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    P_obj = w0[:, None] * v0[tri_idx] + w1[:, None] * v1[tri_idx] + w2[:, None] * v2[tri_idx]

    if vnorms and np.all(TN >= 0):
        VN = unit(np.asarray(vnorms, dtype=np.float32))
        N_obj = unit(w0[:, None] * VN[TN[tri_idx, 0]] + w1[:, None] * VN[TN[tri_idx, 1]] + w2[:, None] * VN[TN[tri_idx, 2]])
    else:
        VN_auto = np.zeros_like(V)
        np.add.at(VN_auto, T[:, 0], cross)
        np.add.at(VN_auto, T[:, 1], cross)
        np.add.at(VN_auto, T[:, 2], cross)
        VN_auto = unit(VN_auto)
        N_obj = unit(w0[:, None] * VN_auto[T[tri_idx, 0]] + w1[:, None] * VN_auto[T[tri_idx, 1]] + w2[:, None] * VN_auto[T[tri_idx, 2]])

    center_p = P_obj.mean(axis=0, keepdims=True)
    if float(np.mean(np.sum(N_obj * (P_obj - center_p), axis=-1))) < 0.0:
        N_obj = -N_obj

    base_c, hi_c = OBJ_PALETTES.get(palette_name, OBJ_PALETTES["champagne"])
    y_norm = np.clip((P_obj[:, 1] - P_obj[:, 1].min()) / max(1e-5, float(P_obj[:, 1].max() - P_obj[:, 1].min())), 0.0, 1.0)
    col_obj = np.array(base_c, dtype=np.float32)[None, :] * (1.0 - 0.35 * y_norm[:, None]) + np.array(hi_c, dtype=np.float32)[None, :] * (0.35 * y_norm[:, None])

    grow_span = max(1.6, drop_t - 0.85)
    t_birth = 0.35 + grow_span * y_norm + rng.uniform(0.0, 0.14, n_samples).astype(np.float32)

    q = Parts()
    if with_snow:
        gx = np.linspace(-1.85, 1.85, 116, dtype=np.float32)
        gz = np.linspace(-1.85, 1.85, 116, dtype=np.float32)
        xx, zz = np.meshgrid(gx, gz)
        rr = np.sqrt(xx * xx + zz * zz)
        m = rr <= 1.80
        p_g = np.stack([xx[m], np.full(np.sum(m), 0.0, np.float32), zz[m]], axis=-1)
        fade = np.clip(1.0 - (rr[m] / 1.80) ** 1.7, 0.06, 1.0)
        q.add(p_g, (0.0, 1.0, 0.0), np.array([0.50, 0.56, 0.68], np.float32)[None, :] * fade[:, None], K_GROUND, t0=0.0, shine=0.10)

    q.add(P_obj, N_obj, col_obj, K_OBJ, t0=t_birth, ph=rng.uniform(0, TAU, n_samples), shine=0.65)
    top_pt = np.array([0.0, float(P_obj[:, 1].max()) + 0.08, 0.0], dtype=np.float32)
    return q.pack(), top_pt


# ---------------------------------------------------------------------------
# 3) 벡터화 3D 소프트웨어 ASCII 렌더러 (뒷면 컬링 + Z-버퍼 + 퐁 조명 + 정교한 블룸)
# ---------------------------------------------------------------------------
class Ascii3DScene:
    def __init__(
        self,
        drop_t: float = 5.0,
        obj_path: str | None = None,
        obj_color: str = "champagne",
    ) -> None:
        self.drop_t = float(drop_t)
        self.obj_path = obj_path
        self.is_obj_mode = obj_path is not None

        if obj_path is not None:
            self.data, self.star_top = load_obj_point_cloud(obj_path, drop_t=drop_t, palette_name=obj_color)
        else:
            self.data, self.star_top = build_christmas_tree_3d(drop_t=drop_t)

        rng = np.random.default_rng(777)
        n_snow = 260
        self.snow_pos = np.stack(
            [rng.uniform(-2.6, 2.6, n_snow), rng.uniform(0.0, 2.9, n_snow), rng.uniform(-2.6, 2.6, n_snow)],
            axis=-1,
        ).astype(np.float32)
        self.snow_vy = rng.uniform(0.22, 0.56, n_snow).astype(np.float32)
        self.snow_ph = rng.uniform(0.0, TAU, n_snow).astype(np.float32)

        n_bg = 130
        self.bg_r = rng.integers(2, ROWS - 18, size=n_bg)
        self.bg_c = rng.integers(2, COLS - 2, size=n_bg)
        self.bg_ph = rng.uniform(0.0, TAU, size=n_bg).astype(np.float32)
        self.bg_br = rng.uniform(0.26, 0.74, size=n_bg).astype(np.float32)

    def render_ascii_buffers(self, t: float) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
        P = self.data["P"]
        N = self.data["N"]
        C = self.data["C"]
        K = self.data["K"]
        T0 = self.data["T0"]
        PH_a = self.data["PH"]
        SH = self.data["SH"]

        dt = t - self.drop_t
        is_lit = dt >= 0.0
        reveal = float(np.clip(dt / 0.22, 0.0, 1.0)) if is_lit else 0.0
        flash = float(0.82 * math.exp(-dt / 0.32)) if is_lit else 0.0

        rot_deg = (t * 20.0) % 360.0
        ang = math.radians(rot_deg)
        ca, sa = math.cos(ang), math.sin(ang)

        # 꼭대기 5각 별은 정면 기준 ±24°로 우아하게 반짝이며 흔들려 360° 내내 칼같은 5각 별 유지!
        star_ang = math.radians(24.0 * math.sin(t * 1.4))
        cs_a, ss_a = math.cos(star_ang), math.sin(star_ang)

        # 정석 위->아래 카메라 피치(+12°): 앞쪽 눈밭이 아래로, 뒤쪽 눈밭이 위로 자연스러운 3D 원근감!
        pitch = math.radians(12.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        pivot_y = 1.04
        cam_dist = 4.65
        focal = 176.0
        aspect_x = CELL_H_HD / float(CELL_W_HD)  # 9 / 5 = 1.80
        cy_screen = ROWS * 0.545

        alive = T0 <= t
        P_a = P[alive]
        N_a = N[alive]
        C_a = C[alive]
        K_a = K[alive]
        T0_a = T0[alive]
        PH_v = PH_a[alive]
        SH_v = SH[alive]

        # Y축 3D 회전 + 정석 X축 카메라 피치 변환
        px, py, pz = P_a[:, 0], P_a[:, 1] - pivot_y, P_a[:, 2]
        nx, ny, nz = N_a[:, 0], N_a[:, 1], N_a[:, 2]

        is_star_a = K_a == K_STAR
        c_rot = np.where(is_star_a, cs_a, ca)
        s_rot = np.where(is_star_a, ss_a, sa)

        rx = px * c_rot + pz * s_rot
        rz = -px * s_rot + pz * c_rot
        y_cam = py * cp + rz * sp
        z_cam = -py * sp + rz * cp + cam_dist

        nrx = nx * c_rot + nz * s_rot
        nrz = -nx * s_rot + nz * c_rot
        nry = ny * cp + nrz * sp
        nrz2 = -ny * sp + nrz * cp

        # 솔리드 물체 뒷면 컬링 (앞면만 렌더링해 뒷면 어두운 점 침투 100% 차단!)
        is_solid = (
            (K_a == K_GIFT) | (K_a == K_RIBBON) | (K_a == K_ORNAMENT)
            | (K_a == K_TRUNK) | (K_a == K_STAR) | (K_a == K_OBJ)
        )
        facing = nrx * (-rx) + nry * (-y_cam) + nrz2 * (-z_cam)
        front_ok = (~is_solid) | (facing > -0.05)

        inv_z = focal / np.maximum(z_cam, 0.4)
        cols_f = COLS * 0.5 + rx * inv_z * aspect_x
        rows_f = cy_screen - y_cam * inv_z

        ci = np.rint(cols_f).astype(np.int32)
        ri = np.rint(rows_f).astype(np.int32)
        in_view = front_ok & (ci >= 0) & (ci < COLS) & (ri >= 0) & (ri < ROWS) & (z_cam > 0.6)

        ci = ci[in_view]
        ri = ri[in_view]
        z_v = z_cam[in_view]
        nrx, nry, nrz2 = nrx[in_view], nry[in_view], nrz2[in_view]
        C_v = C_a[in_view]
        K_v = K_a[in_view]
        T0_v = T0_a[in_view]
        PH_v = PH_v[in_view]
        SH_v = SH_v[in_view]
        rx_v = rx[in_view]
        pz_v = P_a[in_view, 2]

        # 3D 퐁(Phong) 조명: 키 라이트 + 림 라이트 + Blinn-Phong 스페큘러
        lx, ly, lz = 0.44, 0.56, -0.70
        diff = np.maximum(0.0, nrx * lx + nry * ly + nrz2 * lz)
        rim = np.maximum(0.0, nrx * (-0.70) + nry * 0.25 + nrz2 * (-0.67))
        hx, hy, hz = lx, ly, lz - 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
        ndoth = np.maximum(0.0, nrx * hx + nry * hy + nrz2 * hz)
        spec = (ndoth ** 28) * SH_v

        age = np.maximum(0.0, t - T0_v)
        spawn_glow = np.where((K_v == K_NEEDLE) | (K_v == K_OBJ), np.exp(-age / 0.16) * 0.28, 0.0)

        amb = 0.26 + 0.14 * reveal + 0.10 * flash
        shade = amb + 0.82 * diff + 0.22 * rim
        rgb = C_v * shade[:, None]
        rgb += np.array([1.15, 1.12, 1.05], dtype=np.float32)[None, :] * (spec * (0.85 + 0.40 * reveal + 0.28 * flash))[:, None]
        rgb += np.array([0.82, 0.90, 0.96], dtype=np.float32)[None, :] * spawn_glow[:, None]

        # 파트별 발광 처리
        is_light = K_v == K_LIGHT
        if np.any(is_light):
            tw = 0.65 + 0.35 * np.sin(t * 4.2 + PH_v[is_light])
            rgb[is_light] = C_v[is_light] * (0.98 + 0.52 * tw + 0.65 * flash)[:, None]

        is_gar = K_v == K_GARLAND
        if np.any(is_gar):
            shimmer = 0.78 + 0.22 * np.sin(t * 3.8 + PH_v[is_gar])
            rgb[is_gar] = C_v[is_gar] * (0.86 * shimmer + 0.40 * flash)[:, None]

        is_star = K_v == K_STAR
        if np.any(is_star):
            spulse = 0.94 + 0.14 * math.sin(t * 4.8)
            # 별은 항상 찬란한 황금빛 유지 (어두운 그림자 구멍 없음!)
            rgb[is_star] = C_v[is_star] * (0.82 + 0.32 * diff[is_star])[:, None] * (spulse + 0.65 * flash)

        is_gnd = K_v == K_GROUND
        if np.any(is_gnd) and (reveal > 0.01 or flash > 0.01):
            r2_g = rx_v[is_gnd] ** 2 + pz_v[is_gnd] ** 2
            warm_bounce = np.exp(-r2_g / 0.95) * (0.24 * reveal + 0.26 * flash)
            rgb[is_gnd] += np.array([1.02, 0.78, 0.48], dtype=np.float32)[None, :] * warm_bounce[:, None]

        if self.is_obj_mode:
            is_obj = K_v == K_OBJ
            if np.any(is_obj) and is_lit:
                rgb[is_obj] *= (1.0 + 0.24 * reveal + 0.42 * flash)
                rgb[is_obj] += np.array([1.0, 0.84, 0.60], dtype=np.float32)[None, :] * (rim[is_obj] * (0.36 * reveal + 0.40 * flash))[:, None]

        depth_fade = np.clip(1.36 - (z_v - 2.8) * 0.20, 0.46, 1.16)
        rgb *= depth_fade[:, None]

        # 벡터화 Z-버퍼 (멀리 있는 점 -> 가까운 점 순서 기록)
        order = np.argsort(z_v)[::-1]
        ri_s, ci_s = ri[order], ci[order]
        rgb_s, k_s, spec_s = rgb[order], K_v[order], spec[order]

        char_buf = np.zeros((ROWS, COLS), dtype=np.int32)
        rgb_buf = np.zeros((ROWS, COLS, 3), dtype=np.float32)

        bg_tw = 0.52 + 0.48 * np.sin(t * 2.1 + self.bg_ph)
        for br_i, bc_i, bb in zip(self.bg_r, self.bg_c, self.bg_br * bg_tw):
            char_buf[br_i, bc_i] = IDX_DOT if bb < 0.52 else IDX_STAR
            rgb_buf[br_i, bc_i] = np.array([0.62, 0.68, 0.86], dtype=np.float32) * bb

        lum_s = 0.299 * rgb_s[:, 0] + 0.587 * rgb_s[:, 1] + 0.114 * rgb_s[:, 2]
        glyph_s = np.clip((lum_s * (N_RAMP - 1) * 1.12).astype(np.int32), 1, N_RAMP - 1)

        # 파트별 최적 ASCII 문자 튜닝 (참고 영상처럼 단단하고 질서 있는 질감!)
        gnd_m = k_s == K_GROUND
        glyph_s[gnd_m] = np.clip((lum_s[gnd_m] * 4.5).astype(np.int32), 1, 4)
        gift_m = (k_s == K_GIFT) | (k_s == K_RIBBON)
        glyph_s[gift_m] = np.clip(5 + (lum_s[gift_m] * 5.8).astype(np.int32), 5, N_RAMP - 2)
        light_m = k_s == K_LIGHT
        glyph_s[light_m] = np.where(lum_s[light_m] > 1.08, IDX_AT, IDX_STAR)
        star_m = k_s == K_STAR
        glyph_s[star_m] = IDX_AT
        spec_hi = (k_s == K_ORNAMENT) & (spec_s > 0.36)
        glyph_s[spec_hi] = IDX_AT

        char_buf[ri_s, ci_s] = glyph_s
        rgb_buf[ri_s, ci_s] = rgb_s

        # 꼭대기 5각 별에서 뻗어 나오는 대칭 ASCII 광선 (\ | / —)
        if not self.is_obj_mode and t >= self.drop_t - 0.08:
            sx, sy, sz = self.star_top[0], self.star_top[1] - pivot_y, self.star_top[2]
            sy_cam = sy * cp + sz * sp
            sz_cam = -sy * sp + sz * cp + cam_dist
            sc = int(round(COLS * 0.5 + sx * (focal / sz_cam) * aspect_x))
            sr = int(round(cy_screen - sy_cam * (focal / sz_cam)))
            ray_pwr = (0.80 + 0.20 * math.sin(t * 4.5)) * (0.85 * reveal + 0.65 * flash + 0.25)
            ray_col = np.array([1.38, 1.18, 0.58], dtype=np.float32) * ray_pwr
            for d_step in range(7, 15):
                fade_r = max(0.25, 1.0 - (d_step - 6) / 10.0)
                if 0 <= sr - d_step < ROWS and 0 <= sc < COLS:
                    char_buf[sr - d_step, sc] = IDX_PIPE
                    rgb_buf[sr - d_step, sc] = ray_col * fade_r
                if 0 <= sr - d_step < ROWS and 0 <= sc - d_step < COLS and d_step <= 13:
                    char_buf[sr - d_step, sc - d_step] = IDX_BSLASH
                    rgb_buf[sr - d_step, sc - d_step] = ray_col * fade_r * 0.86
                if 0 <= sr - d_step < ROWS and 0 <= sc + d_step < COLS and d_step <= 13:
                    char_buf[sr - d_step, sc + d_step] = IDX_SLASH
                    rgb_buf[sr - d_step, sc + d_step] = ray_col * fade_r * 0.86
            for d_step in range(10, 22):
                fade_r = max(0.20, 1.0 - (d_step - 9) / 14.0)
                for dc in (-d_step, d_step):
                    if 0 <= sr < ROWS and 0 <= sc + dc < COLS:
                        char_buf[sr, sc + dc] = IDX_DASH
                        rgb_buf[sr, sc + dc] = ray_col * fade_r * 0.72

        # 3D 패럴랙스 눈송이
        sy_cur = (self.snow_pos[:, 1] - t * self.snow_vy) % 2.95
        sx_cur = self.snow_pos[:, 0] + np.sin(t * 0.9 + self.snow_ph) * 0.16
        sz_cur = self.snow_pos[:, 2] + np.cos(t * 0.7 + self.snow_ph) * 0.16
        s_rx = sx_cur * ca + sz_cur * sa
        s_rz = -sx_cur * sa + sz_cur * ca
        s_ycam = (sy_cur - pivot_y) * cp + s_rz * sp
        s_zc = -(sy_cur - pivot_y) * sp + s_rz * cp + cam_dist
        s_inv = focal / np.maximum(s_zc, 0.5)
        s_ci = np.rint(COLS * 0.5 + s_rx * s_inv * aspect_x).astype(np.int32)
        s_ri = np.rint(cy_screen - s_ycam * s_inv).astype(np.int32)
        s_ok = (s_ci >= 0) & (s_ci < COLS) & (s_ri >= 0) & (s_ri < ROWS) & (s_zc > 1.2)
        for r_i, c_i, z_i in zip(s_ri[s_ok], s_ci[s_ok], s_zc[s_ok]):
            if char_buf[r_i, c_i] == 0 or z_i < 3.4:
                close = z_i < 3.6
                char_buf[r_i, c_i] = IDX_STAR if close else IDX_DOT
                br = 0.90 if close else 0.54
                rgb_buf[r_i, c_i] = np.array([0.86, 0.92, 1.06], dtype=np.float32) * br

        lit_lights = int(np.sum((K == K_LIGHT) & (T0 <= t))) if not self.is_obj_mode else (1 if is_lit else 0)
        letter_count = int(np.sum(char_buf > 0))
        stats: dict[str, float | int] = {
            "rot_deg": rot_deg,
            "lights": lit_lights,
            "letters": letter_count,
            "is_lit": 1 if is_lit else 0,
            "flash": flash,
        }
        return char_buf, rgb_buf, stats


# ---------------------------------------------------------------------------
# 4) 실시간 코드 타이핑 엔진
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
    def __init__(self, drop_t: float = 5.0, obj_mode: bool = False, max_chars: int = 80) -> None:
        self.drop_t = drop_t
        self.max_chars = max_chars
        self.lines = self._extract_clean_code(obj_mode)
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

    def _extract_clean_code(self, obj_mode: bool) -> list[str]:
        try:
            src = Path(__file__).read_text(encoding="utf-8")
        except OSError:
            return ["def fib_sphere(n):", "    return np.zeros((n, 3))"]

        all_lines = self._strip_comments(src)
        target_defs = (
            ("def load_obj_point_cloud(", "    def render_ascii_buffers(")
            if obj_mode
            else ("def fib_sphere(", "def build_christmas_tree_3d(", "    def render_ascii_buffers(")
        )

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

        return selected if selected else all_lines[:90]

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
# 5) 초고밀도 글리프 아틀라스 + 정교한 2단 블룸 + MP4/GIF/실시간 뷰어 앱
# ---------------------------------------------------------------------------
class Ascii3DApp:
    def __init__(
        self,
        drop_t: float = 5.0,
        obj_path: str | None = None,
        obj_color: str = "champagne",
        show_code: bool = True,
        reels_hd: bool = False,
    ) -> None:
        pygame.init()
        self.drop_t = drop_t
        self.obj_path = obj_path
        self.show_code = show_code
        self.reels_hd = reels_hd
        self.scene = Ascii3DScene(drop_t=drop_t, obj_path=obj_path, obj_color=obj_color)

        if reels_hd:
            self.cw, self.ch = CELL_W_HD, CELL_H_HD       # 5 x 9 초고밀도
            self.art_w = ART_W_HD                          # 1080
            self.art_h = ART_H_HD                          # 1248
            self.bar_h = BAR_H_HD                          # 64
            self.code_h = CODE_H_HD                        # 608
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 19)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 18)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 9, bold=True)
            self.line_h = 28
            self.fade_h = 28
            self.num_x = 18
            self.code_x = 72
        else:
            self.cw, self.ch = 3, 5                        # 데스크톱 실시간 창 648x1152 -> 축소 540x960 대응
            self.art_w = COLS * self.cw                    # 648
            self.art_h = 748
            self.bar_h = 38
            self.code_h = 366
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 11)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 10)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 6, bold=True)
            self.line_h = 16
            self.fade_h = 16
            self.num_x = 10
            self.code_x = 42

        self.glyph_masks = self._build_glyph_atlas(self.cw, self.ch)
        self.typer = LiveCodeTyper(drop_t=drop_t, obj_mode=obj_path is not None, max_chars=80)
        self.script_label = Path(obj_path).name if obj_path else "christmas_3d.py"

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
            ox = (cw - s.get_width()) // 2
            oy = (ch - s.get_height()) // 2
            cell.blit(s, (ox, oy))
            arr = pygame.surfarray.array3d(cell)
            m = np.transpose(arr[:, :, 0], (1, 0)).astype(np.float32) / 255.0
            masks[idx] = np.clip(m * 1.24, 0.0, 1.0)
        return masks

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

    def render_ascii_surface(self, char_buf: np.ndarray, rgb_buf: np.ndarray, flash: float) -> pygame.Surface:
        masks = self.glyph_masks[char_buf]
        clamped = np.clip(rgb_buf, 0.0, 1.0)
        img_grid = masks[..., None] * clamped[:, :, None, None, :]
        grid_h = ROWS * self.ch
        grid_w = COLS * self.cw
        canvas_f = img_grid.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        canvas_u8 = np.clip(canvas_f * 255.0 + np.array([5.0, 5.0, 9.0], np.float32), 0, 255).astype(np.uint8)
        art_surf = pygame.Surface((self.art_w, self.art_h))
        art_surf.fill((5, 5, 9))
        grid_surf = pygame.surfarray.make_surface(np.transpose(canvas_u8, (1, 0, 2)))
        y_off = (self.art_h - grid_h) // 2
        art_surf.blit(grid_surf, (0, y_off))

        # 정교한 블룸 (과번짐 방지 -> 구슬·리본·별 경계를 칼같이 유지!)
        shine_cell = np.clip((rgb_buf - 0.68) * 1.28, 0.0, 1.0)
        shine_u8 = (shine_cell * 255.0).astype(np.uint8)
        shine_small = pygame.surfarray.make_surface(np.transpose(shine_u8, (1, 0, 2)))
        shine_full = pygame.transform.smoothscale(shine_small, (self.art_w, self.art_h))

        sdiv = 2 if self.reels_hd else 1
        g_tight = min(0.85, 0.44 + 0.30 * flash)
        g_wide = min(0.72, 0.28 + 0.32 * flash)
        b1 = self._blur_surface(shine_full, 4 * sdiv, gain=g_tight)
        b2 = self._blur_surface(shine_full, 12 * sdiv, gain=g_wide)

        art_surf.blit(b1, (0, 0), special_flags=pygame.BLEND_ADD)
        art_surf.blit(b2, (0, 0), special_flags=pygame.BLEND_ADD)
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
            col = TOKEN_COLORS.get(kind, (206, 198, 218))
            s = self.font_code.render(m.group(0), True, col)
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
            pos = m.end()
        if pos < len(text):
            s = self.font_code.render(text[pos:], True, (206, 198, 218))
            target.blit(s, (cur_x, y))
            cur_x += s.get_width()
        return cur_x

    def render_frame(self, t: float, paused: bool = False) -> pygame.Surface:
        char_buf, rgb_buf, stats = self.scene.render_ascii_buffers(t)
        art_surf = self.render_ascii_surface(char_buf, rgb_buf, float(stats["flash"]))

        if not self.show_code:
            return art_surf

        total_h = self.art_h + self.bar_h + self.code_h
        frame = pygame.Surface((self.art_w, total_h))
        frame.fill((7, 7, 12))
        frame.blit(art_surf, (0, 0))

        is_lit = bool(stats["is_lit"])
        pygame.draw.rect(frame, (10, 10, 16), (0, self.art_h, self.art_w, self.bar_h))
        border_col = (74, 58, 52) if is_lit else (36, 36, 54)
        bw = 2 if self.reels_hd else 1
        pygame.draw.line(frame, border_col, (0, self.art_h), (self.art_w, self.art_h), bw)
        pygame.draw.line(frame, (26, 24, 38), (0, self.art_h + self.bar_h - bw), (self.art_w, self.art_h + self.bar_h - bw), bw)

        px = 24 if self.reels_hd else 12
        y1 = self.art_h + (8 if self.reels_hd else 5)
        y2 = self.art_h + (34 if self.reels_hd else 20)

        line1_l = f"rotation {float(stats['rot_deg']):06.2f}°     lights {int(stats['lights']):3d}     letters {int(stats['letters']):,}"
        line2_l = f"{self.script_label}"
        line1_r = f"t {t:05.2f}s"
        line2_r = "paused" if paused else f"running · {FPS} fps"

        c_main = (232, 198, 146) if is_lit else (164, 174, 206)
        c_dim = (132, 128, 152)

        frame.blit(self.font_ui.render(line1_l, True, c_main), (px, y1))
        frame.blit(self.font_ui.render(line2_l, True, c_dim), (px, y2))
        r1 = self.font_ui.render(line1_r, True, c_dim)
        r2 = self.font_ui.render(line2_r, True, c_dim)
        frame.blit(r1, (self.art_w - r1.get_width() - px, y1))
        frame.blit(r2, (self.art_w - r2.get_width() - px, y2))

        code_area = pygame.Surface((self.art_w, self.code_h))
        code_area.fill((7, 7, 12))
        typed_lines, active_idx, smooth_row = self.typer.get_typed_state(t)

        anchor_row = (self.code_h * 0.68) / float(self.line_h)
        top_pad = 16 if self.reels_hd else 8
        scroll_px = max(0.0, smooth_row - anchor_row) * self.line_h

        for row_idx, (ln_num, txt) in enumerate(typed_lines):
            y = int(round(top_pad + row_idx * self.line_h - scroll_px))
            if y < -self.line_h or y > self.code_h:
                continue
            is_act = row_idx == active_idx
            if is_act:
                pygame.draw.rect(code_area, (22, 18, 30), (0, y - 2, self.art_w, self.line_h + 2))
            num_col = (166, 142, 174) if is_act else (66, 60, 84)
            code_area.blit(self.font_code.render(f"{ln_num:3d}", True, num_col), (self.num_x, y))
            end_x = self._blit_highlighted_code(code_area, txt, self.code_x, y)
            if is_act:
                ca_b = 0.68 + 0.32 * math.sin(t * 10.0)
                cw_c = 11 if self.reels_hd else 5
                ch_c = self.line_h - (6 if self.reels_hd else 3)
                cur_c = (int(242 * ca_b), int(124 * ca_b) if is_lit else int(196 * ca_b), int(112 * ca_b) if is_lit else int(146 * ca_b))
                pygame.draw.rect(code_area, cur_c, (end_x + (3 if self.reels_hd else 1), y + 2, cw_c, ch_c))

        for fy in range(self.fade_h):
            alpha = int(255 * (1.0 - fy / float(self.fade_h)))
            fade_row = pygame.Surface((self.art_w, 1), pygame.SRCALPHA)
            fade_row.fill((7, 7, 12, alpha))
            code_area.blit(fade_row, (0, fy))
            code_area.blit(fade_row, (0, self.code_h - 1 - fy))

        frame.blit(code_area, (0, self.art_h + self.bar_h))
        return frame

    def save_png(self, path: str | Path, t: float) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.render_frame(t), str(out))
        return out

    def export_gif(self, path: str | Path, seconds: float = 8.0, fps: int = 12) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_frames = max(1, int(round(seconds * fps)))
        frames: list[Image.Image] = []
        step = max(1, n_frames // 5)
        for i in range(n_frames):
            surf = self.render_frame(i / float(fps))
            img = Image.frombytes("RGB", surf.get_size(), pygame.image.tobytes(surf, "RGB"))
            frames.append(img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
            if (i + 1) % step == 0 or i + 1 == n_frames:
                print(f"  [GIF] {i + 1}/{n_frames} ({int(round((i + 1) * 100 / n_frames))}%)", flush=True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=max(20, int(round(1000.0 / fps))), loop=0, optimize=True)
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
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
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
        pygame.display.set_caption(f"3D ASCII Ultra-HD (216x138) — {self.script_label}")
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
                        out = Path(__file__).parent / "output" / f"ascii3d_{shot_idx:02d}.png"
                        self.save_png(out, t)
                        print(f"[PNG 저장 완료] {out}")
                        shot_idx += 1
                    elif event.key == pygame.K_m:
                        stem = Path(self.obj_path).stem if self.obj_path else "christmas_tree_3d"
                        out = Path(__file__).parent / "output" / f"{stem}_reels_18s.mp4"
                        print(f"[1080x1920 18초 3D ASCII MP4 렌더링 중: {stem}]")
                        hd = Ascii3DApp(drop_t=self.drop_t, obj_path=self.obj_path, show_code=self.show_code, reels_hd=True)
                        hd.export_mp4(out, seconds=18.0, fps=FPS)
                        print(f"[MP4 저장 완료] {out}")
            if not paused:
                t += dt
            screen.blit(self.render_frame(t, paused=paused), (0, 0))
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="초고밀도 3D 포인트 클라우드 ASCII 릴스 엔진 (216x138)")
    parser.add_argument("--obj", type=str, default=None, help="임의의 3D 모델(.obj) 파일 경로 (미지정 시 3D 크리스마스 트리)")
    parser.add_argument("--obj-color", choices=tuple(OBJ_PALETTES.keys()), default="champagne", help=".obj 모델 컬러 테마")
    parser.add_argument("--drop", type=float, default=5.0, help="하이라이트 점등(비트 드롭) 시각(초, 기본 5.0초)")
    parser.add_argument("--preview", type=str, help="프리뷰 PNG 저장 경로")
    parser.add_argument("--gif", type=str, help="웹/블로그용 루프 GIF 저장 경로")
    parser.add_argument("--gif-fps", type=int, default=12, help="GIF 프레임레이트(기본 12fps)")
    parser.add_argument("--mp4", type=str, help="1080x1920 릴스 MP4 저장 경로")
    parser.add_argument("--audio", type=str, help="MP4에 합성할 로컬 오디오 파일")
    parser.add_argument("--audio-start", type=float, default=0.0, help="오디오 시작 지점(초)")
    parser.add_argument("--seconds", type=float, default=None, help="영상 길이(초, 기본 MP4 18초 / GIF 8초)")
    parser.add_argument("--time", type=float, default=9.0, help="프리뷰 시각(초)")
    parser.add_argument("--reels", action="store_true", help="1080x1920 Full HD 해상도 렌더링")
    parser.add_argument("--art-only", action="store_true", help="하단 코드 패널 없이 3D 아트만 출력")
    args = parser.parse_args()

    use_hd = args.reels or bool(args.mp4)
    app = Ascii3DApp(
        drop_t=args.drop,
        obj_path=args.obj,
        obj_color=args.obj_color,
        show_code=not args.art_only,
        reels_hd=use_hd,
    )

    if args.preview:
        out = app.save_png(args.preview, t=args.time)
        print(f"Preview saved: {out}")
        pygame.quit()
        return

    if args.gif:
        out = app.export_gif(args.gif, seconds=args.seconds if args.seconds is not None else 8.0, fps=max(1, args.gif_fps))
        print(f"GIF saved: {out}")
        pygame.quit()
        return

    if args.mp4:
        out = app.export_mp4(
            args.mp4,
            seconds=args.seconds if args.seconds is not None else 18.0,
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
