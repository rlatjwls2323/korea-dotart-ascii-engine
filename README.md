# korea-dotart-ascii-engine

> **Pure Python + NumPy 2K QHD 3D ASCII & Dot Art Engine + 2-Stage Reels Automation Pipeline**  
> 순수 파이썬·넘파이 수학만으로 **블렌더/유니티 없이** 2K(`1440×2560`, 52,992글자) 3D 아스키아트 릴스를 생성하고, **샘플 GIF 시각 검수 게이트 → 최종 업로드 패키지**까지 자동화하는 크리에이티브 코딩 포트폴리오입니다.

![2K Arctic Aurora 3D ASCII Snow Globe](assets/showcase/snowglobe_aurora.gif)

---

## Key Features / 핵심 기술 포인트

- **Pure NumPy 3D Point-Cloud Renderer (`src/engine_core.py`)**
  - **2K QHD (`1440×2560`)** vertical Reels canvas with **`288×184` (52,992 ASCII characters)** ultra-dense grid
  - Vectorized Z-buffer, Phong + rim lighting, back-face culling, and Fibonacci sphere sampling
  - **3-pass Gaussian optical bloom**, radial atmospheric aura, and **3D-tracked 4-point star lens flares**
  - Built-in **iPhone 19.5:9 safe-zone layout** (side crop & Dynamic Island margins for HUD and live code panel)
- **Live Syntax-Highlighted Code Typing Panel**
  - Automatically extracts clean source code from each scene module (`tokenize`-based comment stripping) and types it live beneath the animation
- **Mandatory 2-Stage Sample GIF Approval Gate (`src/make_reel.py`)**
  - **`--stage sample` (default)**: Fast (~15s) animated **Before → Drop → After** GIF + static comparison sheet (`awaiting_approval`)
  - **`--stage full`**: Blocked automatically until `sample_preview.gif` exists; outputs full 2K H.264 `CRF 15` MP4, Style A/B 2K thumbnails, bilingual caption, and audio drop-sync guide
- **Reusable Multi-Mode Engines**
  - Procedural 3D scenes (`src/snowglobe_3d_ascii.py`)
  - Universal Wavefront `.obj` 3D point-cloud loader (`src/ascii_3d_engine.py`)
  - Procedural 2D/dot-art cityscapes & seasonal reveals (`src/hangang_sunset.py`, `src/christmas_reveal.py`)
- **Large Video Separation & Clean Repo Hygiene**
  - High-bitrate 2K MP4s are excluded from Git history (`.gitignore`) and published via [**GitHub Releases**](https://github.com/rlatjwls2323/korea-dotart-ascii-engine/releases)
  - All showcased assets in this public repository are **100% original procedural works** (no third-party copyrighted artwork included)

---

## Automation Pipeline / 2단계 승인제 자동화 구조

```mermaid
flowchart LR
    A["Topic Input (1 line)"] --> B["Scene Module (scene_*.py)"]
    B --> C["make_reel.py --stage sample"]
    C --> D["sample_preview.gif + sample_compare.png"]
    D --> E{"Visual Inspection & Approval"}
    E -- "Adjustments" --> B
    E -- "Approved (OK)" --> F["make_reel.py --stage full"]
    F --> G["release_queue/YYYYMMDD_slug/"]
    G --> H["2K MP4 + Cover PNGs + Bilingual Caption + Audio Guide"]
    H --> I["Instagram Reels Upload (Trending Audio Sync)"]
    H --> J["Auto-Sync Portfolio README + GitHub Release"]
```

---

## Visual Inspection Preview (Before → Beat Drop)

![Snow Globe Before and After Visual Review Sheet](assets/showcase/snowglobe_compare.png)

---

## Showcase Gallery / 제작 작품 갤러리

> Full-resolution **2K / Full HD MP4** files are attached to [**GitHub Releases**](https://github.com/rlatjwls2323/korea-dotart-ascii-engine/releases) to keep cloning lightweight.

<!-- GALLERY_START -->
| Preview | Work | Specs | Source |
| :---: | :--- | :--- | :--- |
| <img src="assets/showcase/midnight_snow_express.gif" width="180" alt="Midnight Snow Express — Seoul 2027 (6-Shot PS1 3D)" /> | **Midnight Snow Express — Seoul 2027 (6-Shot PS1 3D)**<br>눈 내리는 12월의 심야 서울 기차 (6컷 로우폴리 3D)<br><sub>6-shot PS1 Low-Poly 3D · spoked steam locomotive · Christmas cabin & tree · straw-sipping cocoa cat · Lotte World Tower · GOODBYE 2026 -> 2027 fireworks</sub> | `1440×2560 (2K QHD · OpenGL 3.3 · 27,592 tris)`<br>`23s` · drop `0:14.4`<br>`2026-12-23` | [`src/midnight_snow_express_3d.py`](src/midnight_snow_express_3d.py) |
| <img src="assets/showcase/hanriver_4seasons.gif" width="180" alt="Seoul Han River — 4 Seasons & Cat" /> | **Seoul Han River — 4 Seasons & Cat**<br>서울 한강 사계절 모핑 & 벤치 고양이<br><sub>3-layer Seoul skyline & Olympic Bridge pylon · Lotte World Tower · bare snow-dusted winter twigs · 4 seasonal cat outfits</sub> | `1440×2560 (2K QHD · 52,992 ASCII chars)`<br>`20s` · drop `0:05.0`<br>`2026-12-22` | [`src/scenes/scene_hanriver_4seasons.py`](src/scenes/scene_hanriver_4seasons.py) |
| <img src="assets/showcase/snowglobe_aurora.gif" width="180" alt="2K Arctic Aurora 3D ASCII Snow Globe" /> | **2K Arctic Aurora 3D ASCII Snow Globe**<br>2K 북극 오로라 3D ASCII 스노우볼<br><sub>Fresnel glass dome · 3-color Northern Lights curtain · 4-pt tracked flares · 640 swirling 3D snow particles</sub> | `1440×2560 (2K QHD · 52,992 ASCII chars)`<br>`18s` · drop `0:05.0`<br>`2026-12-18` | [`src/snowglobe_3d_ascii.py`](src/snowglobe_3d_ascii.py) |
| <img src="assets/showcase/christmas_window.gif" width="180" alt="Cozy Winter Window Reveal" /> | **Cozy Winter Window Reveal**<br>겨울밤 창가 도트아트 점등 리빌<br><sub>Falling snow · cozy window lights beat-drop reveal · live code typing</sub> | `1080×1920 (Full HD)`<br>`16s` · drop `0:05.0`<br>`2026-12-16` | [`src/christmas_reveal.py`](src/christmas_reveal.py) |
| <img src="assets/showcase/hangang_lotte.gif" width="180" alt="Seoul Han River Sunset — Lotte World Tower" /> | **Seoul Han River Sunset — Lotte World Tower**<br>뚝섬 한강 노을 · 롯데월드타워<br><sub>Procedural water ripples · passing Subway Line 2 train · warm sunset reflection</sub> | `1080×1920 (Full HD)`<br>`20s` · drop `0:13.5`<br>`2026-12-15` | [`src/hangang_sunset.py`](src/hangang_sunset.py) |
| <img src="assets/showcase/hangang_yeouido_global.png" width="180" alt="Seoul Han River Sunset — Yeouido 63" /> | **Seoul Han River Sunset — Yeouido 63**<br>노들섬 여의도 63빌딩 · 한강철교 노을<br><sub>Yeouido skyline · Han River Railway Bridge · animated water shimmer</sub> | `1080×1920 (Full HD)`<br>`20s` · drop `0:16.7`<br>`2026-12-15` | [`src/hangang_sunset.py`](src/hangang_sunset.py) |
<!-- GALLERY_END -->

---

## Project Structure / 폴더 구조

```text
korea-dotart-ascii-engine/
├── README.md                  # Portfolio overview, architecture & animated GIF gallery
├── LICENSE                    # MIT License
├── .gitignore                 # Excludes .venv/, output/, *.mp4, third-party assets
├── requirements.txt           # numpy, pygame-ce, pillow, imageio-ffmpeg
├── portfolio_gallery.json     # Structured gallery metadata for auto-updates
├── src/
│   ├── engine_core.py         # 2K QHD shared renderer, watermark, bloom, flares & GIF gate
│   ├── make_reel.py           # 2-stage CLI orchestrator (--stage sample | full)
│   ├── snowglobe_3d_ascii.py  # Flagship 2K Arctic Aurora 3D ASCII Snow Globe
│   ├── scenes/
│   │   └── scene_hanriver_4seasons.py  # 2K Seoul Han River 4-seasons morph + seasonal cat
│   ├── ascii_3d_engine.py     # Universal Wavefront .obj 3D ASCII loader & engine
│   ├── christmas_reveal.py    # 2D cozy winter window pixel art reveal
│   ├── hangang_sunset.py      # Seoul Han River sunset dot art (Lotte / Yeouido)
│   ├── make_thumbnail.py      # Style A (poster) & Style B (global bold) 2K covers
│   └── make_highlights.py     # Minimal highlight icon generator
├── scripts/                   # Windows .bat launchers
└── assets/showcase/           # Lightweight animated GIFs & PNG cover previews
```

---

## Quick Start / 빠른 실행

```bash
# 1. Install dependencies (Python 3.11+)
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Stage 1 — Mandatory visual inspection sample GIF (~15s)
python src/make_reel.py --scene snowglobe --stage sample

# 3. Stage 2 — Render full 2K QHD MP4 + covers + caption pack (after approval)
python src/make_reel.py --scene snowglobe --stage full

# 4. Run interactive real-time preview window
python src/snowglobe_3d_ascii.py
```

### Universal `.obj` 3D ASCII Conversion

```bash
python src/ascii_3d_engine.py --obj your_model.obj --drop 5.0 --seconds 18 --mp4 output/model_3d.mp4
```

---

## Tech Stack

- **Python 3.12** · **NumPy** (vectorized 3D transforms, Z-buffer, lighting, physics)
- **pygame-ce** (real-time glyph atlas blitting & interactive preview)
- **Pillow** (multi-pass Gaussian optical bloom, adaptive-palette GIF & 2K typography)
- **imageio-ffmpeg** (H.264 `yuv420p` `CRF 15` `+faststart` encoding)

## Creator

- Instagram: [`@korea_dotart`](https://www.instagram.com/korea_dotart/)
- GitHub: [`@rlatjwls2323`](https://github.com/rlatjwls2323)

## License

MIT © 2026 korea_dotart
