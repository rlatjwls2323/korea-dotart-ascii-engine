"""
engine_core.py — @korea_dotart 2K QHD(1440x2560) 3D ASCII 공통 렌더링 코어 엔진

주요 역할:
  - 모든 신규 주제 씬(`scene_*.py`)이 공통으로 쓰는 2K(288x184, 52,992글자) 격자·폰트·아이폰 세이프존 상수
  - 3D 포인트 클라우드(`Parts`), 구면 분포(`fib_sphere`), 카메라 투영 헬퍼
  - 실시간 코드 타이핑 엔진(`LiveCodeTyper`, 소스 파일 자동 추출 + 구문 강조 + max_chars=60)
  - 3단 광학 블룸 + 방사형 대기 아우라 + 3D 추적형 4점 별빛 렌즈 플레어 합성기(`Ascii2KRenderer`)
  - 1단계 시각 검수용 **샘플 GIF(`export_sample_gif`)** & **전후 비교 시트(`export_compare_sheet`)**
  - 2단계 최종 제작용 **2K QHD MP4 인코더(`export_mp4`)**

사용 씬 인터페이스(Scene Protocol):
  class MyScene:
      drop_t: float
      def render_ascii_buffers(self, t: float) -> tuple[np.ndarray, np.ndarray, dict]:
          # char_buf: (ROWS, COLS) int32
          # rgb_buf:  (ROWS, COLS, 3) float32
          # stats:    {"rot_deg", "is_lit", "reveal", "flash", "flares", "hud_left", "hud_sub", ...}
"""

from __future__ import annotations

import io
import math
import os
import re
import subprocess
import tokenize
from pathlib import Path
from typing import Any, Protocol

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ---------------------------------------------------------------------------
# 2K QHD (1440x2560) 초고밀도 ASCII 그리드 & 아이폰 19.5:9 세이프존 상수
# ---------------------------------------------------------------------------
TAU = 2.0 * math.pi
FPS = 30

COLS, ROWS = 288, 184
CELL_W_HD, CELL_H_HD = 5, 9
ART_W_HD = COLS * CELL_W_HD             # 1440 (2K QHD)
ART_H_HD = ROWS * CELL_H_HD             # 1656 (64.7% 아트 영역)
BAR_H_HD = 84
CODE_H_HD = 2560 - ART_H_HD - BAR_H_HD  # 820 (총 2560 = 정확히 9:16)

# 아이폰 19.5:9 좌우 크롭(~10%) & 우측 UI 아이콘 회피 안전 여백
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


# ---------------------------------------------------------------------------
# 공통 3D 수학 & 포인트 클라우드 빌더
# ---------------------------------------------------------------------------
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


def project_points(
    p_world: np.ndarray,
    rot_deg: float,
    pivot_y: float = 1.00,
    pitch_deg: float = 12.0,
    cam_dist: float = 4.60,
    focal: float = 256.0,
    cy_frac: float = 0.562,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """정석 위->아래 카메라 피치 투영 (returns: cols_f, rows_f, z_cam, rx, y_cam)."""
    ang = math.radians(rot_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    pitch = math.radians(pitch_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    aspect_x = CELL_H_HD / float(CELL_W_HD)

    px = p_world[:, 0]
    py = p_world[:, 1] - pivot_y
    pz = p_world[:, 2]

    rx = px * ca + pz * sa
    rz = -px * sa + pz * ca
    y_cam = py * cp + rz * sp
    z_cam = -py * sp + rz * cp + cam_dist

    inv_z = focal / np.maximum(z_cam, 0.4)
    cols_f = COLS * 0.5 + rx * inv_z * aspect_x
    rows_f = (ROWS * cy_frac) - y_cam * inv_z
    return cols_f, rows_f, z_cam, rx, y_cam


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
# 공통 실시간 별빛 플레어 & UI 폰트 로더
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


def load_pil_kr_font(size: int, weight: int = 800) -> ImageFont.FreeTypeFont:
    vf = Path(r"C:\Windows\Fonts\NotoSansKR-VF.ttf")
    if vf.exists():
        font = ImageFont.truetype(str(vf), size)
        try:
            font.set_variation_by_axes([weight])
        except Exception:
            pass
        return font
    return ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", size)


# ---------------------------------------------------------------------------
# 공통 실시간 코드 타이핑 엔진 (아이폰 세이프존 max_chars=60)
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
    def __init__(self, source_path: str | Path, max_chars: int = SAFE_CODE_CHARS, target_lines: int = 44) -> None:
        self.source_path = Path(source_path)
        self.max_chars = max_chars
        self.target_lines = target_lines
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

        out: list[str] = []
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
                if out and out[-1] != "":
                    out.append("")
                continue
            out.append(ln.rstrip())
        return out

    def _wrap_line(self, ln: str) -> list[str]:
        if len(ln) <= self.max_chars:
            return [ln]
        indent = len(ln) - len(ln.lstrip())
        cont = " " * min(indent + 4, 16)
        parts: list[str] = []
        rem = ln
        while len(rem) > self.max_chars:
            cut = rem.rfind(",", 0, self.max_chars)
            if cut < self.max_chars // 2:
                cut = rem.rfind(" ", 0, self.max_chars)
            if cut < 12:
                cut = self.max_chars
            parts.append(rem[: cut + 1].rstrip())
            rem = cont + rem[cut + 1 :].lstrip()
        if rem.strip():
            parts.append(rem)
        return parts

    def _extract_clean_code(self) -> list[str]:
        if not self.source_path.exists():
            return ["def build_scene():", "    return Parts().pack()"]
        raw = self.source_path.read_text(encoding="utf-8", errors="replace")
        stripped = self._strip_comments(raw)
        # 첫 핵심 함수(def build_...)부터 추출해 보기 좋은 코드 노출
        start = 0
        for idx, ln in enumerate(stripped):
            if ln.startswith("def build_") or ln.startswith("class "):
                start = idx
                break
        picked: list[str] = []
        for ln in stripped[start:]:
            picked.extend(self._wrap_line(ln))
            if len(picked) >= self.target_lines:
                break
        return picked or stripped[: self.target_lines]

    def _build_typing_timeline(self, lines: list[str]) -> list[tuple[float, float]]:
        events: list[tuple[float, float]] = []
        cur = 0.0
        for ln in lines:
            dur = 0.08 if not ln.strip() else max(0.24, min(0.88, len(ln.strip()) * 0.017))
            events.append((cur, cur + dur))
            cur += dur
        return events

    def get_typed_state(self, t: float) -> tuple[list[tuple[int, str]], int, float]:
        if not self.lines:
            return [], -1, 0.0
        loop_t = t % max(0.1, self.total_duration)
        typed: list[tuple[int, str]] = []
        active_idx = 0
        for idx, (s_t, e_t) in enumerate(self.line_events):
            if loop_t >= e_t:
                typed.append((idx + 1, self.lines[idx]))
                active_idx = idx
            elif loop_t >= s_t:
                frac = (loop_t - s_t) / max(0.01, e_t - s_t)
                n_ch = max(1, int(round(frac * len(self.lines[idx]))))
                typed.append((idx + 1, self.lines[idx][:n_ch]))
                active_idx = idx
                break
        s_a, e_a = self.line_events[active_idx]
        prog = float(np.clip((loop_t - s_a) / max(0.01, e_a - s_a), 0.0, 1.0))
        return typed, active_idx, active_idx + prog


# ---------------------------------------------------------------------------
# 씬 프로토콜 & 범용 2K 렌더러 / 샘플 GIF / 전후 비교 시트 / MP4 내보내기
# ---------------------------------------------------------------------------
class AsciiSceneProtocol(Protocol):
    drop_t: float

    def render_ascii_buffers(self, t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        ...


def render_surface_to_pil(surf: pygame.Surface) -> Image.Image:
    raw = pygame.image.tobytes(surf, "RGB")
    return Image.frombytes("RGB", surf.get_size(), raw)


def export_sample_gif(
    render_frame_fn,
    out_path: str | Path,
    drop_t: float = 5.0,
    pre_sec: float = 1.6,
    post_sec: float = 3.0,
    fps: int = 10,
    width: int = 450,
    add_badge: bool = False,
) -> Path:
    """1단계 시각 검수용 경량 애니메이션 GIF (Before -> 비트 드롭 -> Highlight 전환 확인)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    t_start = max(0.0, drop_t - pre_sec)
    t_end = drop_t + post_sec
    n_frames = max(6, int(round((t_end - t_start) * fps)))
    duration_ms = max(40, int(round(1000.0 / fps)))

    f_badge = load_pil_kr_font(18, weight=800)
    frames_rgb: list[Image.Image] = []

    for i in range(n_frames):
        t = t_start + i / float(fps)
        surf = render_frame_fn(t)
        img = render_surface_to_pil(surf)
        h = int(round(img.height * (width / float(img.width))))
        img_s = img.resize((width, h), Image.Resampling.LANCZOS)

        if add_badge:
            d = ImageDraw.Draw(img_s)
            is_drop = t >= drop_t
            lbl = f"AFTER  {t:04.1f}s  DROP!" if is_drop else f"BEFORE  {t:04.1f}s  (전주)"
            bg = (52, 232, 198) if is_drop else (26, 36, 62)
            fg = (10, 12, 20) if is_drop else (188, 212, 250)
            bb = d.textbbox((0, 0), lbl, font=f_badge)
            pw = (bb[2] - bb[0]) + 28
            px0 = (width - pw) // 2
            d.rounded_rectangle([px0, 14, px0 + pw, 48], radius=17, fill=bg)
            d.text((width // 2, 31), lbl, font=f_badge, fill=fg, anchor="mm")

        frames_rgb.append(img_s)

    # 첫 하이라이트 프레임과 전주 프레임을 함께 샘플링한 글로벌 팔레트로 색 왜곡 최소화
    sample_canvas = Image.new("RGB", (width * 2, frames_rgb[0].height))
    sample_canvas.paste(frames_rgb[0], (0, 0))
    sample_canvas.paste(frames_rgb[min(len(frames_rgb) - 1, int(round(pre_sec * fps)) + 3)], (width, 0))
    palette_img = sample_canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    p_frames = [fr.quantize(palette=palette_img, dither=Image.Dither.NONE) for fr in frames_rgb]
    p_frames[0].save(
        out,
        save_all=True,
        append_images=p_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def export_compare_sheet(
    render_frame_fn,
    out_path: str | Path,
    title: str,
    drop_t: float = 5.0,
    before_t: float | None = None,
    after_t: float | None = None,
) -> Path:
    """1단계 시각 검수용 선명한 Before/After 정적 비교 시트 PNG (256색 GIF 한계 보완)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bt = before_t if before_t is not None else max(0.5, drop_t - 2.5)
    at = after_t if after_t is not None else drop_t + 0.35

    img_b = render_surface_to_pil(render_frame_fn(bt))
    img_a = render_surface_to_pil(render_frame_fn(at))

    # 상단 아트 영역을 깔끔하게 크롭해서 2장 나란히 배치
    art_h = int(round(img_b.height * 0.65))
    b_crop = img_b.crop((0, 0, img_b.width, art_h)).resize((660, 760), Image.Resampling.LANCZOS)
    a_crop = img_a.crop((0, 0, img_a.width, art_h)).resize((660, 760), Image.Resampling.LANCZOS)

    W, H = 1480, 960
    sheet = Image.new("RGB", (W, H), (9, 10, 18))
    d = ImageDraw.Draw(sheet)

    f_title = load_pil_kr_font(36, weight=900)
    f_sub = load_pil_kr_font(20, weight=500)
    f_lbl = load_pil_kr_font(22, weight=800)

    d.text((54, 42), f"시각 검수 샘플 · {title}", font=f_title, fill=(246, 248, 255), anchor="lm")
    d.text(
        (54, 84),
        f"승인 전 1단계 프리뷰입니다 · 수정할 부분(밝기·색감·구도·타이밍)을 편하게 말씀해 주세요 (drop={drop_t:.1f}s)",
        font=f_sub, fill=(172, 182, 206), anchor="lm",
    )

    py0 = 132
    px_b, px_a = 54, 766
    accent = (72, 236, 204)
    d.rounded_rectangle([px_b - 3, py0 - 3, px_b + 663, py0 + 763], radius=16, outline=(56, 68, 98), width=3)
    d.rounded_rectangle([px_a - 3, py0 - 3, px_a + 663, py0 + 763], radius=16, outline=accent, width=3)
    sheet.paste(b_crop, (px_b, py0))
    sheet.paste(a_crop, (px_a, py0))

    d.rounded_rectangle([px_b + 16, py0 + 16, px_b + 266, py0 + 58], radius=21, fill=(22, 30, 50))
    d.text((px_b + 141, py0 + 37), f"BEFORE  {bt:04.1f}s (전주)", font=f_lbl, fill=(176, 204, 248), anchor="mm")
    d.rounded_rectangle([px_a + 16, py0 + 16, px_a + 306, py0 + 58], radius=21, fill=accent)
    d.text((px_a + 161, py0 + 37), f"AFTER  {at:04.1f}s (드롭!)", font=f_lbl, fill=(10, 12, 20), anchor="mm")
    d.text((W // 2, py0 + 380), "→", font=load_pil_kr_font(42, 900), fill=accent, anchor="mm")

    d.text(
        (W // 2, H - 30),
        "OK 하시면 이 품질 그대로 2K QHD(1440×2560) 18초 MP4 + 썸네일 2종 + 캡션 패키지를 생성합니다",
        font=load_pil_kr_font(19, 600), fill=(138, 148, 174), anchor="mm",
    )
    sheet.save(out, quality=95)
    return out


class Ascii2KRenderer:
    """신규 3D/2.5D ASCII 씬을 2K QHD(1440x2560)로 렌더링하는 공통 앱 엔진."""

    def __init__(
        self,
        scene: AsciiSceneProtocol,
        source_path: str | Path,
        app_label: str = "scene_3d.py · 2K",
        mode_cold: str = "arctic night",
        mode_lit: str = "aurora ON",
        accent_rgb: tuple[int, int, int] = (128, 242, 218),
        aura_top_rgb: tuple[float, float, float] = (0.09, 0.23, 0.28),
        aura_bot_rgb: tuple[float, float, float] = (0.21, 0.12, 0.03),
        show_code: bool = True,
        reels_hd: bool = True,
    ) -> None:
        pygame.init()
        self.scene = scene
        self.app_label = app_label
        self.mode_cold = mode_cold
        self.mode_lit = mode_lit
        self.accent_rgb = accent_rgb
        self.aura_top_rgb = np.array(aura_top_rgb, dtype=np.float32)[None, None, :]
        self.aura_bot_rgb = np.array(aura_bot_rgb, dtype=np.float32)[None, None, :]
        self.show_code = show_code
        self.reels_hd = reels_hd

        if reels_hd:
            self.cw, self.ch = CELL_W_HD, CELL_H_HD
            self.art_w, self.art_h, self.bar_h, self.code_h = ART_W_HD, ART_H_HD, BAR_H_HD, CODE_H_HD
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 24)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 23)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 9, bold=True)
            self.line_h, self.fade_h = 36, 38
            self.pad_x, self.num_x, self.code_x = SAFE_PAD_X_HD, SAFE_PAD_X_HD, SAFE_PAD_X_HD + 66
        else:
            self.cw, self.ch = 2, 4
            self.art_w, self.art_h, self.bar_h, self.code_h = COLS * 2, ROWS * 4, 38, 250
            self.font_ui = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 10)
            self.font_code = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 9)
            self.font_glyph = self._load_font(("consolas", "cascadiamonoregular", "couriernew"), 5, bold=True)
            self.line_h, self.fade_h = 15, 16
            self.pad_x, self.num_x, self.code_x = 40, 40, 68

        self.glyph_masks = self._build_glyph_atlas(self.cw, self.ch)
        self.typer = LiveCodeTyper(source_path, max_chars=SAFE_CODE_CHARS)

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

        reveal = float(stats.get("reveal", 1.0 if stats.get("is_lit") else 0.0))
        flash = float(stats.get("flash", 0.0))

        hi_thresh = 0.24 if reveal < 0.1 else 0.50
        hi = np.clip((base_arr - hi_thresh) / (1.0 - hi_thresh), 0.0, 1.0)
        hw, hh = max(2, self.art_w // 2), max(2, self.art_h // 2)
        qw, qh = max(2, self.art_w // 4), max(2, self.art_h // 4)
        hi_pil = Image.fromarray(np.clip(hi * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        hi_half = hi_pil.resize((hw, hh), Image.Resampling.BILINEAR)
        hi_quad = hi_half.resize((qw, qh), Image.Resampling.BILINEAR)

        r1, r2, r3 = (4.5, 13.0, 22.0) if self.reels_hd else (2.2, 6.0, 10.0)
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
            comp += self._aura_top * self.aura_top_rgb * (reveal + 0.42 * flash)
            comp += self._aura_bot * self.aura_bot_rgb * (reveal + 0.38 * flash)
        else:
            comp = base_arr + g1 * 0.42

        for fx_n, fy_n, r_sc, f_col, f_str in stats.get("flares", ()):
            add_star_flare_np(comp, fx_n * self.art_w, y_off + fy_n * grid_h, int(round(r_sc * self.art_w)), f_col, f_str)

        return pygame.surfarray.make_surface(np.transpose(np.clip(comp * 255.0, 0, 255).astype(np.uint8), (1, 0, 2)))

    def render_frame(self, t: float, paused: bool = False) -> pygame.Surface:
        char_buf, rgb_buf, stats = self.scene.render_ascii_buffers(t)
        art_surf = self.render_ascii_surface(char_buf, rgb_buf, stats)

        # 아트 영역 좌하단 리포스트 방지용 미니멀 핸들 + 우상단 타임코드 (아이폰 세이프존 내)
        if self.reels_hd:
            wm_font = self._load_font(("cascadiamonoregular", "consolas", "couriernew"), 20)
            wm_l = wm_font.render("@korea_dotart", True, (186, 200, 224))
            wm_l.set_alpha(150)
            art_surf.blit(wm_l, (self.pad_x, self.art_h - wm_l.get_height() - 18))
            wm_r = wm_font.render(f"t {t:05.2f}s", True, (156, 170, 198))
            wm_r.set_alpha(130)
            art_surf.blit(wm_r, (self.art_w - wm_r.get_width() - self.pad_x, 124))

        if not self.show_code:
            return art_surf

        total_h = self.art_h + self.bar_h + self.code_h
        frame = pygame.Surface((self.art_w, total_h))
        frame.fill((7, 8, 14))
        frame.blit(art_surf, (0, 0))

        is_lit = bool(stats.get("is_lit"))
        pygame.draw.rect(frame, (10, 11, 18), (0, self.art_h, self.art_w, self.bar_h))
        border_col = tuple(max(30, int(c * 0.52)) for c in self.accent_rgb) if is_lit else (34, 46, 72)
        bw = 3 if self.reels_hd else 1
        pygame.draw.line(frame, border_col, (0, self.art_h), (self.art_w, self.art_h), bw)
        pygame.draw.line(frame, (24, 28, 44), (0, self.art_h + self.bar_h - bw), (self.art_w, self.art_h + self.bar_h - bw), bw)

        px = self.pad_x
        y1 = self.art_h + (12 if self.reels_hd else 5)
        y2 = self.art_h + (46 if self.reels_hd else 20)

        mode_txt = self.mode_lit if is_lit else self.mode_cold
        extra_hud = stats.get("hud_extra", f"letters {int(stats.get('letters', 0)):,d}")
        line1_l = f"{mode_txt} · {extra_hud} · {float(stats.get('rot_deg', 0.0)):05.1f}°"
        line2_l = f"korea_dotart · {self.app_label}"
        line1_r = f"t {t:05.2f}s"
        line2_r = "paused" if paused else f"{FPS} fps"

        c_main = self.accent_rgb if is_lit else (142, 178, 228)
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
                cw_c, ch_c = (13, self.line_h - 8) if self.reels_hd else (5, self.line_h - 3)
                cur_base = self.accent_rgb if is_lit else (142, 198, 248)
                cur_c = tuple(int(c * ca_b) for c in cur_base)
                pygame.draw.rect(code_area, cur_c, (end_x + (4 if self.reels_hd else 1), y + 3, cw_c, ch_c))

        for fy in range(self.fade_h):
            alpha = int(255 * (1.0 - fy / float(self.fade_h)))
            fade_row = pygame.Surface((self.art_w, 1), pygame.SRCALPHA)
            fade_row.fill((7, 8, 14, alpha))
            code_area.blit(fade_row, (0, fy))
            code_area.blit(fade_row, (0, self.code_h - 1 - fy))

        frame.blit(code_area, (0, self.art_h + self.bar_h))
        return frame

    def export_mp4(
        self,
        path: str | Path,
        seconds: float = 18.0,
        fps: int = FPS,
        audio_path: str | Path | None = None,
        audio_start: float = 0.0,
        crf: int = 15,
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
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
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
