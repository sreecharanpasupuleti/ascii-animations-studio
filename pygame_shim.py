"""
Lightweight browser-compatible pygame shim backed by NumPy + Pillow + HTML5 Canvas.
Supports all pygame APIs used by the 17 ASCII animations inside Pyodide.
"""
import asyncio
import time as _pytime
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BLEND_ADD = 1
BLEND_MAX = 2
BLEND_MULT = 3

QUIT = 256
KEYDOWN = 768
K_ESCAPE = 27
K_SPACE = 32
K_r = 114
K_s = 115

_FONT_PATH = "/fonts/consola.ttf"
_event_queue = []
_screen_surface = None
_on_frame_callback = None
_on_save_callback = None
_stop_requested = False


def set_callbacks(on_frame, on_save=None):
    global _on_frame_callback, _on_save_callback
    _on_frame_callback = on_frame
    _on_save_callback = on_save


def push_event(ev_type, key=None):
    _event_queue.append(Event(ev_type, key))


def request_stop():
    global _stop_requested
    _stop_requested = True


def reset_runtime():
    global _stop_requested, _screen_surface
    _stop_requested = False
    _event_queue.clear()
    _screen_surface = None


class Event:
    def __init__(self, ev_type, key=None):
        self.type = ev_type
        self.key = key


class Surface:
    def __init__(self, size, flags=0):
        self.w, self.h = int(size[0]), int(size[1])
        self._buf = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self._alpha = None  # optional (h, w) uint8 for font glyphs

    def get_size(self):
        return (self.w, self.h)

    def get_width(self):
        return self.w

    def get_height(self):
        return self.h

    def copy(self):
        s = Surface((self.w, self.h))
        s._buf[:] = self._buf
        if self._alpha is not None:
            s._alpha = self._alpha.copy()
        return s

    def fill(self, color, rect=None, special_flags=0):
        c = np.array(color[:3], dtype=np.uint8)
        if rect is None:
            dst = self._buf
        else:
            x, y, rw, rh = [int(v) for v in rect]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(self.w, x + rw), min(self.h, y + rh)
            if x1 <= x0 or y1 <= y0:
                return
            dst = self._buf[y0:y1, x0:x1]

        if special_flags == 0:
            dst[:] = c
        elif special_flags == BLEND_MULT:
            dst[:] = ((dst.astype(np.uint16) * c) >> 8).astype(np.uint8)
        elif special_flags == BLEND_ADD:
            dst[:] += np.minimum(c, 255 - dst)
        elif special_flags == BLEND_MAX:
            np.maximum(dst, c, out=dst)

    def blit(self, source, dest, area=None, special_flags=0):
        dx, dy = int(dest[0]), int(dest[1])
        src_buf = source._buf
        src_alpha = source._alpha
        if area is not None:
            ax, ay, aw, ah = [int(v) for v in area]
            src_buf = src_buf[ay:ay + ah, ax:ax + aw]
            if src_alpha is not None:
                src_alpha = src_alpha[ay:ay + ah, ax:ax + aw]

        sh, sw = src_buf.shape[:2]
        x0 = max(0, dx)
        y0 = max(0, dy)
        x1 = min(self.w, dx + sw)
        y1 = min(self.h, dy + sh)
        if x1 <= x0 or y1 <= y0:
            return

        sx0, sy0 = x0 - dx, y0 - dy
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

        src_slice = src_buf[sy0:sy1, sx0:sx1]
        dst_slice = self._buf[y0:y1, x0:x1]

        if special_flags == 0:
            if src_alpha is not None:
                a = src_alpha[sy0:sy1, sx0:sx1].astype(np.float32)[..., None] / 255.0
                dst_slice[:] = (src_slice * a + dst_slice * (1.0 - a) + 0.5).astype(np.uint8)
            else:
                dst_slice[:] = src_slice
        elif special_flags == BLEND_MULT:
            dst_slice[:] = ((dst_slice.astype(np.uint16) * src_slice) >> 8).astype(np.uint8)
        elif special_flags == BLEND_ADD:
            dst_slice[:] += np.minimum(src_slice, 255 - dst_slice)
        elif special_flags == BLEND_MAX:
            np.maximum(dst_slice, src_slice, out=dst_slice)


class _SurfArrayModule:
    @staticmethod
    def array3d(surf):
        return surf._buf.transpose(1, 0, 2).copy()

    @staticmethod
    def blit_array(surf, arr):
        # arr is (W, H, 3)
        surf._buf[:] = arr.transpose(1, 0, 2)

    @staticmethod
    def make_surface(arr):
        # arr is (W, H, 3)
        w, h = arr.shape[0], arr.shape[1]
        s = Surface((w, h))
        s._buf[:] = arr.transpose(1, 0, 2)
        return s


class _TransformModule:
    @staticmethod
    def scale(surf, size):
        nw, nh = int(size[0]), int(size[1])
        if nw == surf.w and nh == surf.h:
            return surf.copy()
        if nw > surf.w and nw % surf.w == 0 and nh > surf.h and nh % surf.h == 0:
            fx, fy = nw // surf.w, nh // surf.h
            out = Surface((nw, nh))
            out._buf[:] = np.repeat(np.repeat(surf._buf, fy, axis=0), fx, axis=1)
            return out
        im = Image.fromarray(surf._buf).resize((nw, nh), Image.NEAREST)
        out = Surface((nw, nh))
        out._buf[:] = np.asarray(im, dtype=np.uint8)
        return out

    @staticmethod
    def smoothscale(surf, size):
        nw, nh = int(size[0]), int(size[1])
        if nw == surf.w and nh == surf.h:
            return surf.copy()
        if nw < surf.w and nh < surf.h:
            step_x = max(1, surf.w // nw)
            step_y = max(1, surf.h // nh)
            sub = surf._buf[::step_y, ::step_x][:nh, :nw]
            out = Surface((sub.shape[1], sub.shape[0]))
            out._buf[:] = sub
            return out
        im = Image.fromarray(surf._buf).resize((nw, nh), Image.BILINEAR)
        out = Surface((nw, nh))
        out._buf[:] = np.asarray(im, dtype=np.uint8)
        return out

    @staticmethod
    def gaussian_blur(surf, radius):
        r = max(0, int(radius))
        if r == 0:
            return surf.copy()
        im = Image.fromarray(surf._buf).filter(ImageFilter.BoxBlur(radius=r))
        out = Surface((surf.w, surf.h))
        out._buf[:] = np.asarray(im, dtype=np.uint8)
        return out


class _DrawModule:
    @staticmethod
    def circle(surf, color, center, radius, width=0):
        cx, cy = int(round(center[0])), int(round(center[1]))
        r = int(round(radius))
        im = Image.fromarray(surf._buf)
        d = ImageDraw.Draw(im)
        bbox = [cx - r, cy - r, cx + r, cy + r]
        c = tuple(int(v) for v in color[:3])
        if width == 0:
            d.ellipse(bbox, fill=c)
        else:
            d.ellipse(bbox, outline=c, width=int(width))
        surf._buf[:] = np.asarray(im, dtype=np.uint8)

    @staticmethod
    def ellipse(surf, color, rect, width=0):
        x, y, w, h = [int(round(v)) for v in rect]
        im = Image.fromarray(surf._buf)
        d = ImageDraw.Draw(im)
        bbox = [x, y, x + w, y + h]
        c = tuple(int(v) for v in color[:3])
        if width == 0:
            d.ellipse(bbox, fill=c)
        else:
            d.ellipse(bbox, outline=c, width=int(width))
        surf._buf[:] = np.asarray(im, dtype=np.uint8)


class _FontObj:
    def __init__(self, size):
        self.size = int(size)
        try:
            self._pil_font = ImageFont.truetype(_FONT_PATH, self.size)
        except Exception:
            self._pil_font = ImageFont.load_default()

    def render(self, text, antialias, color, background=None):
        if not text:
            s = Surface((1, max(1, self.size)))
            s._alpha = np.zeros((s.h, s.w), dtype=np.uint8)
            return s
        dummy = Image.new("L", (1, 1), 0)
        d = ImageDraw.Draw(dummy)
        bbox = d.textbbox((0, 0), text, font=self._pil_font)
        tw = max(1, bbox[2] - bbox[0] + 2)
        th = max(1, bbox[3] - bbox[1] + 2)
        mask_im = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(mask_im).text((-bbox[0] + 1, -bbox[1] + 1), text, font=self._pil_font, fill=255)
        alpha = np.asarray(mask_im, dtype=np.uint8)
        s = Surface((tw, th))
        s._buf[:, :, 0] = int(color[0])
        s._buf[:, :, 1] = int(color[1])
        s._buf[:, :, 2] = int(color[2])
        if background is not None:
            s._alpha = None
            bg = np.array(background[:3], dtype=np.uint8)
            a = alpha.astype(np.float32)[..., None] / 255.0
            s._buf[:] = (s._buf * a + bg * (1.0 - a) + 0.5).astype(np.uint8)
        else:
            s._alpha = alpha
        return s


class _FontModule:
    @staticmethod
    def init():
        pass

    @staticmethod
    def SysFont(name, size, bold=False, italic=False):
        return _FontObj(size)


class _DisplayInfo:
    current_w = 1920
    current_h = 1200


_rgba_out = None


def _get_rgba_flat(surf):
    global _rgba_out
    if _rgba_out is None or _rgba_out.shape[0] != surf.h or _rgba_out.shape[1] != surf.w:
        _rgba_out = np.empty((surf.h, surf.w, 4), dtype=np.uint8)
        _rgba_out[:, :, 3] = 255
    _rgba_out[:, :, :3] = surf._buf
    return _rgba_out.ravel()


class _DisplayModule:
    @staticmethod
    def Info():
        return _DisplayInfo()

    @staticmethod
    def set_mode(size, flags=0):
        global _screen_surface
        _screen_surface = Surface(size)
        return _screen_surface

    @staticmethod
    def set_caption(title):
        pass

    @staticmethod
    def flip():
        if _screen_surface is not None and _on_frame_callback is not None:
            _on_frame_callback(_screen_surface.w, _screen_surface.h, _get_rgba_flat(_screen_surface))

    @staticmethod
    async def _flip_async():
        if _stop_requested:
            push_event(QUIT)
        if _screen_surface is not None and _on_frame_callback is not None:
            _on_frame_callback(_screen_surface.w, _screen_surface.h, _get_rgba_flat(_screen_surface))
        await asyncio.sleep(0.012)


class _EventModule:
    @staticmethod
    def get():
        evs = list(_event_queue)
        _event_queue.clear()
        return evs


class _ImageModule:
    @staticmethod
    def save(surf, filename):
        if _on_save_callback is not None:
            _on_save_callback(surf.w, surf.h, _get_rgba_flat(surf), str(filename))


class _Clock:
    def __init__(self):
        self._last = _pytime.perf_counter()

    def tick(self, framerate=0):
        now = _pytime.perf_counter()
        dt_ms = (now - self._last) * 1000.0
        self._last = now
        return min(max(dt_ms, 16.0), 66.0)


class _TimeModule:
    Clock = _Clock


surfarray = _SurfArrayModule()
transform = _TransformModule()
draw = _DrawModule()
font = _FontModule()
display = _DisplayModule()
event = _EventModule()
image = _ImageModule()
time_mod = _TimeModule()
# alias pygame.time
import sys as _sys
time = time_mod


def init():
    return (6, 0)


def quit():
    pass
