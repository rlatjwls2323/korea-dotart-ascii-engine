"""
make_reel.py — @korea_dotart 2단계 승인제 릴스 자동화 오케스트레이터 (샘플 GIF 시각 검수 필수!)

워크플로우 (안전 게이트 내장):
  [1단계 · sample (기본값)] 주제 제작 전 반드시 경량 샘플 GIF + 전후 비교 시트를 먼저 생성!
      python make_reel.py --scene snowglobe --stage sample
      -> release_queue/YYYYMMDD_snowglobe/
           ├── sample_preview.gif   (Before -> 0:05 비트 드롭 -> Highlight 루프 GIF)
           ├── sample_compare.png   (고화질 정적 Before/After 비교 시트)
           └── meta.json            (status: awaiting_approval)

  [2단계 · full] 사용자가 샘플 GIF를 확인·승인(OK)한 뒤에만 최종 업로드 패키지 생성!
      python make_reel.py --scene snowglobe --stage full
      -> release_queue/YYYYMMDD_snowglobe/
           ├── video_2k.mp4         (2K QHD 1440x2560, 30fps, H.264 CRF 15)
           ├── cover_global.png     (글로벌 코드 노출형 썸네일)
           ├── cover_poster.png     (중앙 포스터형 썸네일)
           ├── caption.txt          (복붙용 영한 병기 캡션 + 해시태그 + 첫 고정댓글)
           ├── audio_guide.txt      (추천 인스타 음원 + 드롭 싱크 안내)
           └── meta.json            (status: ready_to_upload)

  ※ 샘플 GIF가 없는 상태에서 --stage full을 호출하면 자동으로 1단계(sample)로 전환되어
     무검수 전체 렌더링을 방지합니다. (강제 건너뛰기는 --force 명시 시에만 허용)
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SRC_DIR = Path(__file__).resolve().parent
KIT_ROOT = SRC_DIR.parent
QUEUE_ROOT = KIT_ROOT / "release_queue"
sys.path.insert(0, str(SRC_DIR))

import pygame
import ascii_3d_engine as a3d
import christmas_reveal as cr
import engine_core as ec
import hangang_sunset as hs
import make_thumbnail as mt
import snowglobe_3d_ascii as sg


# 내장 씬 메타데이터 프리셋 (향후 scene_*.py 추가 시에도 동일 구조 사용)
BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "snowglobe": {
        "title_kr": "3D 북극 오로라 스노우볼",
        "title_en": "AURORA GLOBE",
        "title_en2": "IN PYTHON",
        "sub_global": "PYTHON | 코드로 만든 2K 오로라 스노우볼",
        "sub_poster": "파이썬 2K 북극 오로라 · 소용돌이 눈보라",
        "drop_t": 5.0,
        "seconds": 18.0,
        "cta_keyword": "snow",
        "audio_recs": [
            "Wham! - Last Christmas (Pudding Mix)",
            "Cigarettes After Sex - Apocalypse",
            "The Polar Express - Believe",
            "Laufey - Winter Wonderland",
        ],
        "caption": (
            'Comment "snow" and I\'ll send you the Python code! 🌌❄️\n'
            '("snow" 댓글 남겨주시면 2K 파이썬 코드 링크 바로 보내드려요!)\n\n'
            "#asciiart #python #christmas #aurora #creativecoding"
        ),
        "pinned_comment": (
            "52,992 ASCII chars · Pure Python + NumPy (zero Blender/Unity) ✨\n"
            "Source code on GitHub -> link in bio! What should I code next? 👇"
        ),
    },
    "hanriver_4seasons": {
        "title_kr": "서울 한강 사계절 모핑 & 고양이",
        "title_en": "4 SEASONS",
        "title_en2": "IN PYTHON",
        "sub_global": "PYTHON | 한강 사계절 모핑 & 고양이",
        "sub_poster": "봄·여름·가을·겨울 한강과 벤치 고양이 · Python",
        "drop_t": 5.0,
        "seconds": 20.0,
        "cta_keyword": "seasons",
        "audio_recs": [
            "Cigarettes After Sex - Apocalypse",
            "wave to earth - seasons",
            "wave to earth - love.",
        ],
        "caption": (
            "Watching Seoul change across 4 seasons with a little cat 🐱🌸☀️🍁❄️\n"
            'Comment "seasons" and I\'ll send you the Python code!\n\n'
            "#asciiart #python #seoul #cat #creativecoding"
        ),
        "pinned_comment": (
            "52,992 ASCII chars · 4 seasons & 4 seasonal cat outfits in one pure Python script ✨\n"
            "Which outfit fits the cat best? Spring / Summer / Autumn / Winter? 👇"
        ),
    },
    "christmas3d": {
        "title_kr": "3D ASCII 트리",
        "title_en": "3D ASCII TREE",
        "title_en2": "IN PYTHON",
        "sub_global": "PYTHON | 코드로 만든 3D 크리스마스 트리",
        "sub_poster": "파이썬 3D 포인트 클라우드 · 360° 회전",
        "drop_t": 5.0,
        "seconds": 18.0,
        "audio_recs": [
            "Wham! - Last Christmas",
            "The Polar Express - Believe",
            "Deck The Halls (Jazz)",
        ],
        "caption": (
            "Wait for 0:05… built a real-time 3D ASCII Christmas tree from scratch in Python 🎄✨\n"
            "What 3D object should I turn into ASCII art next? 👇\n\n"
            "0:05 하이라이트에 점등되는 3D 아스키아트 크리스마스 트리, 파이썬 코드로 구현했습니다 🎄✨\n\n"
            "#asciiart #3d #python #creativecoding #christmas #codingart #아스키아트 #바이브코딩"
        ),
        "pinned_comment": "Built with pure Python + NumPy ✨ Comment what to code next! / 다음 주제 댓글로 남겨주세요 👇",
    },
    "christmas": {
        "title_kr": "겨울밤 창가 도트아트",
        "title_en": "WINTER WINDOW",
        "title_en2": "IN PYTHON",
        "sub_global": "PYTHON | 코드로 켜는 겨울밤 창가",
        "sub_poster": "눈 오는 겨울밤 창가 · Python",
        "drop_t": 5.0,
        "seconds": 16.0,
        "audio_recs": ["Holiday jazz / cozy piano instrumental"],
        "caption": (
            "Cozy winter window coded in pure Python pixel art ❄️\n\n"
            "#pixelart #python #creativecoding #winter #도트아트"
        ),
        "pinned_comment": "Coded from scratch in Python ✨ What should I draw next?",
    },
    "lotte": {
        "title_kr": "한강 노을 · 롯데월드타워",
        "title_en": "SEOUL SUNSET",
        "title_en2": "IN PYTHON",
        "sub_global": "PYTHON | SEOUL SUNSET",
        "sub_poster": "뚝섬 한강 노을 · 롯데월드타워",
        "drop_t": 13.5,
        "seconds": 20.0,
        "audio_recs": ["wave to earth - love."],
        "caption": (
            "Coded a Seoul Han River sunset from scratch in Python 🌇\n\n"
            "#pixelart #seoul #python #creativecoding #도트아트"
        ),
        "pinned_comment": "Pure Python dot art ✨ Drop your next city/scene idea!",
    },
}


def load_scene_app(scene_name: str, scene_file: str | None, drop_t: float) -> tuple[Any, dict[str, Any]]:
    """내장 씬 또는 외부 플러그인 scene_*.py 로드."""
    preset = dict(BUILTIN_PRESETS.get(scene_name, {}))

    if scene_file:
        sf = Path(scene_file).resolve()
        if not sf.exists():
            raise FileNotFoundError(f"씬 파일을 찾을 수 없습니다: {sf}")
        spec = importlib.util.spec_from_file_location(sf.stem, sf)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"모듈을 로드할 수 없습니다: {sf}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "META"):
            preset.update(mod.META)
        d_val = drop_t if drop_t > 0 else float(preset.get("drop_t", 5.0))
        app = mod.create_app(drop_t=d_val, reels_hd=True)
        return app, preset

    d_val = drop_t if drop_t > 0 else float(preset.get("drop_t", 5.0))
    if scene_name == "snowglobe":
        return sg.SnowGlobe3DApp(drop_t=d_val, show_code=True, reels_hd=True), preset
    if scene_name == "hanriver_4seasons":
        sc_path = SRC_DIR / "scenes" / "scene_hanriver_4seasons.py"
        spec = importlib.util.spec_from_file_location("scene_hanriver_4seasons", sc_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.create_app(drop_t=d_val, reels_hd=True), preset
    if scene_name == "christmas3d":
        return a3d.Ascii3DApp(drop_t=d_val, show_code=True, reels_hd=True), preset
    if scene_name == "christmas":
        return cr.ChristmasDotApp(drop_t=d_val, show_code=True, reels_hd=True), preset
    if scene_name in ("lotte", "yeouido"):
        return hs.DotBloomApp(spot=scene_name, show_code=True, winter_mode=False, reels_hd=True), preset
    raise ValueError(f"알 수 없는 씬 이름: {scene_name}. --scene-file을 사용하거나 Builtin 중 선택하세요.")


def build_package_dir(slug: str, pkg_dir: str | None) -> Path:
    if pkg_dir:
        return Path(pkg_dir).resolve()
    date_tag = dt.datetime.now().strftime("%Y%m%d")
    return QUEUE_ROOT / f"{date_tag}_{slug}"


def write_text_pack(out_dir: Path, preset: dict[str, Any], topic: str, drop_t: float, seconds: float) -> None:
    caption = preset.get("caption") or (
        f"Wait for 0:{int(drop_t):02d}… coded {topic} in real-time 2K Python ASCII art ✨\n\n"
        f"파이썬 코드로 구현한 2K 3D 아스키아트: {topic}\n\n"
        "#asciiart #python #3d #creativecoding #codingart #아스키아트 #바이브코딩"
    )
    pinned = preset.get("pinned_comment") or "Pure Python + NumPy ✨ Drop your next idea below! / 다음 주제 댓글로 남겨주세요 👇"
    caption_body = (
        "=== [캡션 복붙용] ===\n"
        f"{caption}\n\n"
        "=== [업로드 직후 첫 고정 댓글] ===\n"
        f"{pinned}\n"
    )
    (out_dir / "caption.txt").write_text(caption_body, encoding="utf-8")

    recs = preset.get("audio_recs", ["잔잔한 전주 뒤 하이라이트가 터지는 겨울/감성 음원"])
    rec_lines = "\n".join(f"  - {r}" for r in recs)
    audio_body = (
        f"주제: {topic}\n"
        f"영상 길이: {seconds:.1f}초 (2K QHD 1440x2560, 30fps)\n"
        f"하이라이트(비트 드롭) 타이밍: 0:{drop_t:04.1f}\n\n"
        "인스타 앱 업로드 체크리스트:\n"
        "  1) 설정 -> 데이터 사용 및 미디어 품질 -> '최고 화질로 업로드' ON\n"
        "  2) 오디오 검색 후 하이라이트가 정확히 위 드롭 시각에 오도록 파형 정렬\n"
        "  3) 커버 이미지: cover_global.png(해외+국내 추천) 또는 cover_poster.png\n"
        "  4) caption.txt 내용 붙여넣기 -> 게시 -> 첫 고정 댓글 작성\n\n"
        "추천 인스타 음원:\n"
        f"{rec_lines}\n"
    )
    (out_dir / "audio_guide.txt").write_text(audio_body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="@korea_dotart 2단계 승인제 릴스 자동화 파이프라인 (샘플 GIF 검수 필수)")
    parser.add_argument("--scene", default="snowglobe", help="내장 씬 이름 (snowglobe / hanriver_4seasons / christmas3d / christmas / lotte / yeouido) 또는 슬러그")
    parser.add_argument("--scene-file", type=str, default=None, help="외부 플러그인 scene_*.py 경로")
    parser.add_argument("--topic", type=str, default=None, help="표시용 주제 이름")
    parser.add_argument("--stage", choices=("sample", "full"), default="sample", help="sample: 샘플 GIF+비교시트(기본) / full: 최종 2K 패키지")
    parser.add_argument("--drop", type=float, default=0.0, help="비트 드롭 시각(초, 0이면 프리셋 기본값)")
    parser.add_argument("--seconds", type=float, default=0.0, help="최종 영상 길이(초, 0이면 프리셋 기본값)")
    parser.add_argument("--out-dir", type=str, default=None, help="패키지 저장 폴더 (기본: release_queue/YYYYMMDD_<scene>)")
    parser.add_argument("--audio", type=str, default=None, help="선택 사항: 로컬 MP3 자동 합성")
    parser.add_argument("--gif-fps", type=int, default=10, help="샘플 GIF FPS (기본 10)")
    parser.add_argument("--gif-width", type=int, default=450, help="샘플 GIF 가로 px (기본 450)")
    parser.add_argument("--force", action="store_true", help="샘플 GIF 없이 --stage full 강제 실행 (권장하지 않음)")
    args = parser.parse_args()

    slug = Path(args.scene_file).stem if args.scene_file else args.scene
    out_dir = build_package_dir(slug, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    sample_gif = out_dir / "sample_preview.gif"
    sample_png = out_dir / "sample_compare.png"

    # [필수 안전 게이트] 샘플 GIF 시각 검수 없이 full 단계 바로 실행 금지!
    effective_stage = args.stage
    if effective_stage == "full" and not sample_gif.exists() and not args.force:
        print(
            "[안전 게이트] 아직 샘플 GIF(sample_preview.gif)가 생성되지 않았습니다.\n"
            "먼저 1단계(--stage sample)로 시각 검수용 샘플 GIF를 생성합니다!"
        )
        effective_stage = "sample"

    app, preset = load_scene_app(args.scene, args.scene_file, drop_t=args.drop)
    drop_t = args.drop if args.drop > 0 else float(preset.get("drop_t", 5.0))
    seconds = args.seconds if args.seconds > 0 else float(preset.get("seconds", 18.0))
    topic = args.topic or preset.get("title_kr") or slug

    if effective_stage == "sample":
        print(f"[1단계 · 샘플 GIF 생성] 주제='{topic}' (drop={drop_t:.1f}s)...")
        ec.export_sample_gif(
            app.render_frame,
            sample_gif,
            drop_t=drop_t,
            pre_sec=1.6,
            post_sec=3.0,
            fps=args.gif_fps,
            width=args.gif_width,
        )
        ec.export_compare_sheet(
            app.render_frame,
            sample_png,
            title=topic,
            drop_t=drop_t,
        )
        meta = {
            "topic": topic,
            "scene": slug,
            "scene_file": args.scene_file,
            "drop_t": drop_t,
            "seconds": seconds,
            "status": "awaiting_approval",
            "sample_gif": str(sample_gif),
            "sample_compare": str(sample_png),
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[완료 · 승인 대기] GIF: {sample_gif} ({sample_gif.stat().st_size / 1024:.0f} KB)")
        print(f"[완료 · 승인 대기] 비교 시트: {sample_png}")
        pygame.quit()
        return

    # 2단계 · 승인 완료 후 최종 2K QHD 업로드 패키지 생성!
    print(f"[2단계 · 최종 2K 패키지 제작] 주제='{topic}' ({seconds:.1f}s, drop={drop_t:.1f}s)...")
    mp4_path = out_dir / "video_2k.mp4"
    app.export_mp4(mp4_path, seconds=seconds, fps=ec.FPS, audio_path=args.audio)

    # 썸네일 2종 (Style B 글로벌 / Style A 포스터)
    peak_img = ec.render_surface_to_pil(app.render_frame(drop_t + 0.25))
    thumb_spot = args.scene if args.scene in BUILTIN_PRESETS else "snowglobe"
    t_b = mt.make_style_b(
        peak_img, thumb_spot, "파이썬 아스키아트",
        preset.get("title_en", topic.upper()),
        preset.get("title_en2", "IN PYTHON"),
        preset.get("sub_global", f"PYTHON | {topic}"),
    )
    t_a = mt.make_style_a(
        peak_img, thumb_spot, "파이썬 아스키아트",
        preset.get("title_kr", topic),
        "",
        preset.get("sub_poster", f"파이썬 2K 3D 아스키아트 · {topic}"),
    )
    cover_global = out_dir / "cover_global.png"
    cover_poster = out_dir / "cover_poster.png"
    t_b.save(cover_global, quality=96)
    t_a.save(cover_poster, quality=96)

    write_text_pack(out_dir, preset, topic, drop_t, seconds)

    meta = {
        "topic": topic,
        "scene": slug,
        "scene_file": args.scene_file,
        "drop_t": drop_t,
        "seconds": seconds,
        "status": "ready_to_upload",
        "video_2k": str(mp4_path),
        "cover_global": str(cover_global),
        "cover_poster": str(cover_poster),
        "caption_txt": str(out_dir / "caption.txt"),
        "audio_guide": str(out_dir / "audio_guide.txt"),
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[최종 패키지 완료] {out_dir}")
    pygame.quit()


if __name__ == "__main__":
    main()
