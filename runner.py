"""
Unified browser runner for all 20 ASCII animation projects in Pyodide.
"""
import asyncio
import os
import re
import sys
import time
import numpy as np
import pygame_shim

# Register pygame_shim as 'pygame'
sys.modules["pygame"] = pygame_shim

_current_task = None
_paused = False
_restart_flag = False
_stop_flag = False


def toggle_pause():
    global _paused
    _paused = not _paused
    pygame_shim.push_event(pygame_shim.KEYDOWN, pygame_shim.K_SPACE)
    return _paused


def restart_anim():
    global _restart_flag
    _restart_flag = True
    pygame_shim.push_event(pygame_shim.KEYDOWN, pygame_shim.K_r)


def screenshot_anim():
    pygame_shim.push_event(pygame_shim.KEYDOWN, pygame_shim.K_s)


async def stop_current():
    global _current_task, _stop_flag
    _stop_flag = True
    pygame_shim.request_stop()
    if _current_task is not None and not _current_task.done():
        try:
            await asyncio.wait_for(_current_task, timeout=0.35)
        except Exception:
            _current_task.cancel()
    _current_task = None
    _stop_flag = False


def start_project(script_path, mode):
    global _current_task, _paused, _restart_flag, _stop_flag
    _paused = False
    _restart_flag = False
    _stop_flag = False
    pygame_shim.reset_runtime()

    if mode == "pygame":
        _current_task = asyncio.create_task(_run_pygame_script(script_path))
    else:
        _current_task = asyncio.create_task(_run_render_script(script_path))
    return _current_task


async def _run_pygame_script(script_path):
    with open(script_path, "r", encoding="utf-8-sig") as f:
        src = f.read()

    # Make main() async and yield on pygame.display.flip()
    src = re.sub(r'\bdef main\(\s*\):', 'async def main():', src)
    src = re.sub(r'pygame\.display\.flip\(\)', 'await pygame.display._flip_async()', src)

    ns = {"__file__": script_path, "__name__": "ascii_anim"}
    exec(compile(src, script_path, "exec"), ns)
    await ns["main"]()


async def _run_render_script(script_path):
    global _restart_flag
    with open(script_path, "r", encoding="utf-8-sig") as f:
        src = f.read()

    # 4x faster ray-marching in browser for kitten_ascii
    src = re.sub(r'^SS\s*=\s*2\b', 'SS = 1', src, flags=re.MULTILINE)

    ns = {"__file__": script_path, "__name__": "ascii_anim"}
    exec(compile(src, script_path, "exec"), ns)

    render_fn = ns["render"]
    dur = float(ns.get("DUR", 20.0))
    t = 0.0
    last = time.perf_counter()
    rgba_buf = None

    while not _stop_flag:
        now = time.perf_counter()
        dt = min(now - last, 1.0 / 15.0)
        last = now

        if _restart_flag:
            t = 0.0
            _restart_flag = False

        if not _paused:
            t += dt
            if t > dur:
                t = 0.0

        res = render_fn(t)
        art = res[0] if isinstance(res, tuple) else res
        if pygame_shim._on_frame_callback is not None:
            h, w = art.shape[:2]
            if rgba_buf is None or rgba_buf.shape[0] != h or rgba_buf.shape[1] != w:
                rgba_buf = np.empty((h, w, 4), dtype=np.uint8)
                rgba_buf[:, :, 3] = 255
            rgba_buf[:, :, :3] = art
            pygame_shim._on_frame_callback(w, h, rgba_buf.ravel())

        await asyncio.sleep(0.012)
