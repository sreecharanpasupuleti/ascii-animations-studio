# Charan's ASCII Studio

A collection of **20 interactive Python ASCII animations** unified into a single, zero-install web studio that runs live in your browser via **Pyodide (WebAssembly)**.

**Live Demo:** https://ascii-animations-studio.vercel.app

## Features

- **20 Live Animations in One Place** — Switch between every project from the sidebar or step through them one by one with **Prev / Next →**.
- **Zero Local Installation** — Runs Python, NumPy, Pillow, OpenCV, and SciPy directly in the browser using WebAssembly.
- **Custom Browser Pygame Shim** — Translates `pygame` surfaces, fonts, blending (`BLEND_ADD`, `BLEND_MULT`, `BLEND_MAX`), and blur/glow effects straight to HTML5 `<canvas>`.
- **Playback Controls & Shortcuts**:
  - `←` / `→` — Previous / Next animation
  - `Space` — Pause / Resume
  - `R` — Restart animation
  - `S` — Download PNG screenshot
  - **View Code** — Inspect the Python source of any animation directly in the studio

## Included Projects (20)

### Charan ASCII Collection (17)
| # | Project | File |
|---|---|---|
| 1 | Black Hole | `projects/BLACK-HOLE/black_hole.py` |
| 2 | Birthday Cake | `projects/BIRTHDAY-CAKE/birthday_cake.py` |
| 3 | Butterfly | `projects/BUTTERFLY/butterfly.py` |
| 4 | Cat Knight | `projects/CAT-KNIGHT/cat_knight.py` |
| 5 | Diamond Ring | `projects/DIAMOND-RING/diamond_ring.py` |
| 6 | Flip Phone | `projects/FLIP-PHONE/flip_phone.py` |
| 7 | Gnome | `projects/GNOME/gnome.py` |
| 8 | Goldfish | `projects/GOLDFISH/goldfish.py` |
| 9 | Good Luck | `projects/GOOD-LUCK/good_luck.py` |
| 10 | I Love You | `projects/I-LOVE-YOU/i_love_you.py` |
| 11 | Money Rain | `projects/MONEY-RAIN/money_rain.py` |
| 12 | Night Tide | `projects/NIGHT-TIDE/night_tide.py` |
| 13 | Rose | `projects/ROSE/rose.py` |
| 14 | Skipped a Beat | `projects/SKIPPED-A-BEAT/skipped_a_beat.py` |
| 15 | Snowman | `projects/SNOWMAN/snowman.py` |
| 16 | Swan | `projects/SWAN/swan.py` |
| 17 | Watching | `projects/WATCHING/watching.py` |

### 3D / Parametric ASCII (3)
| # | Project | File |
|---|---|---|
| 18 | 3D Kitten & Yarn | `projects/KITTEN-ASCII/kitten_ascii.py` |
| 19 | 3D Heart (30 Languages) | `projects/HEART-ASCII/heart_ascii.py` |
| 20 | 3D Blooming Rose | `projects/ROSE-ASCII/rose_ascii.py` |

## Run Locally

Because it is 100% static HTML/JS/CSS + Python files, you can serve it with any static HTTP server:

```bash
python -m http.server 8899
```

Then open `http://127.0.0.1:8899/` in your browser.

---

Made by **Charan** (`@charan`) · 2026
