#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QHC Smart Crop for Siril  (standalone Siril 1.4 Python script)
==============================================================
The Smart crop window of Quick Hubble Creator (QHC), for the image that is loaded in Siril:

  * Turn           the picture can be turned (+-180 deg); the screen only shows the turn, the real pixels are interpolated ONCE
                   (Lanczos) when the crop is applied.
  * Auto crop      the frame starts inside the empty (black) borders of stacking / mosaics.
  * Show noise     soft coloured carpet over the picture: green = little noise ... red = most noise (empty borders: no colour).
  * Smart Crop     finds the turn at which ONE rectangle covers the largest area with good noise and puts the frame there.
  * Aspect ratio   Free, Original, 1:1, 5:4, 4:5, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16 (the frame is fitted into the good area).

Use:  Siril >= 1.4 with a loaded image -> Scripts -> Python Scripts -> QHC_SmartCrop.py   (see README.txt)
Apply: without a turn Siril's own "crop" command is used (header and plate solution are kept); with a turn the pixels are
turned + cut in one step here, the old plate solution is removed and - if the image was solved before - Siril's plate solver
runs again (option in the window).
Undo (Ctrl+Z in Siril) brings the previous image back.

License (free to use, not to copy)
----------------------------------
Copyright (c) 2026 Benjamin Bender. All rights reserved.
You may use this script free of charge, also in your own workflow, and pass it on UNCHANGED, with this notice and the author's
name, as long as it is free of charge. You may NOT build it, or parts of its code, into other programs or scripts, and you may NOT
present it - changed or unchanged - as your own work. No selling, no renaming, no removing the author's name or the Ko-fi link.
No warranty: the script is provided "as is". Questions about other uses: starlog.developer@gmail.com

Lizenz (frei nutzbar, nicht kopierbar)
Nutzung kostenlos und unverändert weitergeben (mit diesem Hinweis und dem Namen des Autors, nur kostenlos) ist erlaubt. Nicht
erlaubt: das Skript oder Teile des Codes in andere Programme oder Skripte einbauen, oder es (verändert oder unverändert) als eigenes
Werk ausgeben, verkaufen, umbenennen oder Namen / Ko-fi-Link entfernen. Keine Gewährleistung.

Needs: sirilpy (comes with Siril 1.4), numpy, PySide6, opencv-python, scipy - the missing ones are installed once by sirilpy.
"""
import math
import os
import sys

VERSION = "1.11"
AUTHOR = "Benjamin Bender"
KOFI_URL = "https://ko-fi.com/skorpid"

try:
    import sirilpy as s
    from sirilpy import SirilError
except Exception:                                   # started outside of Siril (tests): no connection
    s = None

    class SirilError(Exception):
        pass


def _need(*pkgs):
    """installs missing packages through Siril's own python environment (once)"""
    if s is None:
        return
    try:
        s.ensure_installed(*pkgs)
    except Exception as e:                          # no internet etc.: the import below then fails with a clear text
        print("could not install %s: %s" % (", ".join(pkgs), e))


try:
    import numpy as np
    import cv2
    from PySide6.QtCore import Qt, Signal, QRectF, QPointF
    from PySide6.QtGui import (QPixmap, QImage, QPainter, QPainterPath, QColor, QPen, QBrush, QRadialGradient, QTransform, QFont)
    from PySide6.QtWidgets import (QApplication, QWidget, QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
                                   QCheckBox, QSlider, QButtonGroup, QMessageBox)
except ImportError:
    _need("numpy", "PySide6", "opencv-python", "scipy")
    import numpy as np
    import cv2
    from PySide6.QtCore import Qt, Signal, QRectF, QPointF
    from PySide6.QtGui import (QPixmap, QImage, QPainter, QPainterPath, QColor, QPen, QBrush, QRadialGradient, QTransform, QFont)
    from PySide6.QtWidgets import (QApplication, QWidget, QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
                                   QCheckBox, QSlider, QButtonGroup, QMessageBox)

try:
    from scipy import ndimage as NDI
except Exception:                                   # without scipy the holes of the good area are simply not filled
    NDI = None

# ---------------------------------------------------------------------------------------------------------------------
# colours and texts
# ---------------------------------------------------------------------------------------------------------------------
GOLD, MUTED, TEXT = "#e3b04b", "#8e97ad", "#e7eaf3"
BG, PANEL = "#0b1020", "#131a2e"


LANG = "en"


def TR(t):
    return t


def font(size=10.0, weight=None):
    f = QFont()
    f.setPointSizeF(size)
    if weight == "semibold":
        f.setWeight(QFont.DemiBold)
    return f


def arr_to_qimage(arr):
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# =============================================================================
# geometry of the turn (same as QHC: qhc_eng_io)
# =============================================================================
def rot_geometry(w, h, angle):
    """n63 (Smart crop): turning a w x h picture by `angle` degrees (counter-clockwise on the screen, like cv2) about its centre
    onto a canvas that holds all of it. -> (M, Wr, Hr): M (2 x 3) maps pixel centres of the picture to pixel centres of the
    canvas. angle 0 -> identity, canvas = picture."""
    a = float(angle or 0.0)
    if abs(a) < 1e-6:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), int(w), int(h)
    t = math.radians(a)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    Wr, Hr = int(math.ceil(w * c + h * s - 1e-6)), int(math.ceil(w * s + h * c - 1e-6))
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), a, 1.0)
    M[0, 2] += (Wr - 1) / 2.0 - (w - 1) / 2.0
    M[1, 2] += (Hr - 1) / 2.0 - (h - 1) / 2.0
    return M, Wr, Hr


def map_rect(rect, from_wh, to_wh, angle):
    """n63: a crop rectangle on the turned canvas of a picture of size from_wh -> the same rectangle for the picture size to_wh
    (preview <-> file). Scaled about the canvas centre, so it also fits when the canvas is turned."""
    if rect is None:
        return None
    (fw, fh), (tw, th) = from_wh, to_wh
    _M, Fw, Fh = rot_geometry(fw, fh, angle)
    _M, Tw, Th = rot_geometry(tw, th, angle)
    sx, sy = tw / float(fw), th / float(fh)
    x0, y0, x1, y1 = rect
    return ((x0 - Fw / 2.0) * sx + Tw / 2.0, (y0 - Fh / 2.0) * sy + Th / 2.0,
            (x1 - Fw / 2.0) * sx + Tw / 2.0, (y1 - Fh / 2.0) * sy + Th / 2.0)


def turn_crop(a, M, size, interp=None):
    """one plane (H, W) or a picture (H, W, C) turned with the matrix M into an image of `size` (w, h). Lanczos interpolation
    (n63: the real pixels are interpolated once, when the crop is applied); the result is clipped to the value range of the
    input, so the interpolation adds no dark rings around stars. Outside of the picture: 0 (like an empty stacking border)."""
    if a is None:
        return None
    a = np.asarray(a)
    src = a.astype(np.float32) if a.dtype not in (np.float32, np.float64) else a
    if src.ndim == 3 and src.shape[2] > 4:
        return np.stack([turn_crop(src[..., k], M, size, interp) for k in range(src.shape[2])], -1)
    # n84: the border is REPLICATED while interpolating (a border of 0 mixed black into the edge pixels = dark / bright seams);
    # afterwards everything not completely inside the picture is set to 0 with a coverage mask.
    wh = (int(size[0]), int(size[1]))
    out = cv2.warpAffine(src, M, wh, flags=cv2.INTER_LANCZOS4 if interp is None else interp,
                         borderMode=cv2.BORDER_REPLICATE)
    cov = cv2.warpAffine(np.ones(src.shape[:2], np.float32), M, wh, flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
    if out.ndim == 3:
        out[~cov] = 0
    else:
        out[~cov] = 0
    if out.ndim == 2 and src.ndim == 3:
        out = out[..., None]
    fin = np.isfinite(src)
    lo, hi = (float(np.min(src[fin])), float(np.max(src[fin]))) if fin.any() else (0.0, 0.0)
    np.clip(out, min(lo, 0.0), hi, out=out)
    return np.ascontiguousarray(out.astype(a.dtype if a.dtype in (np.float32, np.float64) else np.float32))



# =============================================================================
# noise map, largest rectangle, Smart Crop search (as in QHC)
# =============================================================================
NOISE_STOPS = ((0.00, (46, 204, 113)),        # green  - little noise
               (0.33, (241, 205, 40)),        # yellow
               (0.66, (245, 130, 32)),        # orange
               (1.00, (232, 56, 48)))         # red    - most noise
NOISE_ALPHA = 0.40                            # carpet opacity
GOOD_T = 0.40                                 # badness up to here counts as "good noise" for Smart Crop / formats
FLOOR_GREEN = 0.012                           # noise (0..1 of the screen picture) that is always green ...
FLOOR_RED = 0.030                             # ... and the lowest noise that may be red
RATIOS = (("Free", None, "Any shape: drag the frame as you like."),
          ("Original", "orig", "The shape of the picture as it is now."),
          ("1:1", 1.0, "Square - Instagram and Facebook feed, Reddit."),
          ("5:4", 1.25, "Landscape - classic print and monitor format (8x10)."),
          ("4:5", 0.8, "Portrait - the largest picture in the Instagram and Facebook feed."),
          ("4:3", 4.0 / 3.0, "Landscape - many cameras and tablets."),
          ("3:4", 0.75, "Portrait - many cameras and tablets."),
          ("3:2", 1.5, "Landscape - DSLR / 35 mm format, 4x6 print."),
          ("2:3", 2.0 / 3.0, "Portrait - DSLR / 35 mm format, 4x6 print."),
          ("16:9", 16.0 / 9.0, "Landscape - Reddit, X, YouTube, Facebook landscape posts."),
          ("9:16", 9.0 / 16.0, "Full screen upright - Instagram / Facebook Stories and Reels."))


def empty_mask_from_engine(engine, shape_hw):
    """True where the loaded file has no data (0 or NaN in every plane: stacking / mosaic borders), at the size shape_hw.
    Measured on the file itself, so a sky that was darkened to black on the screen is not taken for an empty border."""
    ds = engine.source
    emp = None
    h, w = shape_hw
    # n69 (user 24.11.): a border where only SOME of the files have data (2 of 3 single files, 1 of 2 dual duo-band files) is cut
    # off too: empty in ANY plane as shot counts. Only solid empty areas count (a few exact zeros in a dark sky do not).
    for a in ds.original():                     # the planes as shot (a made-up plane, e.g. O-III of a duo-band file, has no zeros)
        st = max(1, int(max(a.shape) // 2000))
        sub = np.asarray(a)[::st, ::st]
        e = (~np.isfinite(sub) | (sub == 0)).astype(np.float32)
        e = cv2.blur(e, (7, 7)) > 0.8
        if e.shape != (h, w):
            e = cv2.resize(e.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
        emp = e if emp is None else (emp | e)
    return emp


def empty_mask_from_picture(rgb):
    """Without file data (demo): black AND flat (no noise at all) = empty border."""
    a = np.asarray(rgb)
    L = a.astype(np.float32).mean(2) / 255.0 if a.ndim == 3 else a.astype(np.float32) / 255.0
    mx = a.max(2) if a.ndim == 3 else a
    m1 = cv2.blur(L, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - m1 * m1, 0.0))
    return (mx <= 3) & (sd < 1.0 / 255.0)


def _clean_empty(emp):
    """drops specks (single black pixels, star holes ...): only areas of at least 0.2 % of the picture count as empty"""
    emp = cv2.morphologyEx(emp.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(emp, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 0.002 * emp.size
    return keep[lab]


def analyse_noise(rgb, empty=None):
    """Noise of the screen picture. -> dict(t: (h, w) 0..1 badness (0 green ... 1 red), valid: bool (not an empty border),
    good: bool (valid and t <= GOOD_T), ref / green / red: noise levels (0..1), tiles).
    Noise = robust spread (MAD) of the fine detail (picture minus a 1.2 px blur) in tiles of about 1/40 of the picture: stars and
    nebula structure hardly change it, a stacking edge with fewer frames shows up clearly. The colour scale starts at the best
    quarter of the picture: 1.35 x that noise is still green, 3.2 x is red - but never below FLOOR_GREEN / FLOOR_RED, so a
    picture with low noise everywhere stays green."""
    a = np.asarray(rgb)
    L = a.astype(np.float32).mean(2) / 255.0 if a.ndim == 3 else a.astype(np.float32) / 255.0
    h, w = L.shape
    emp = empty_mask_from_picture(a) if empty is None else np.asarray(empty, bool)
    emp = _clean_empty(emp)
    valid = ~emp
    valid_in = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # no colour on the edge line itself
    hp = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.2))
    ts = max(10, int(round(max(h, w) / 40.0)))
    ny, nx = int(math.ceil(h / float(ts))), int(math.ceil(w / float(ts)))
    A = np.full((ny * ts, nx * ts), np.nan, np.float32)
    A[:h, :w] = np.where(valid_in, hp, np.nan)
    B = A.reshape(ny, ts, nx, ts).transpose(0, 2, 1, 3).reshape(ny, nx, ts * ts)
    frac = np.isfinite(B).mean(-1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sig = 1.4826 * np.nanmedian(B, axis=-1)
    sig[frac < 0.25] = np.nan
    fin = np.isfinite(sig)
    if not fin.any():
        t = np.zeros((h, w), np.float32)
        return dict(t=t, valid=valid, good=valid.copy(), ref=0.0, green=FLOOR_GREEN, red=FLOOR_RED, tiles=sig)
    ref = float(np.percentile(sig[fin], 25))
    g = max(1.35 * ref, FLOOR_GREEN)
    r = max(3.2 * ref, FLOOR_RED, g * 1.6)
    W = fin.astype(np.float32)
    S0 = np.where(fin, sig, 0.0).astype(np.float32)
    k = 0.9
    num = cv2.GaussianBlur(S0 * W, (0, 0), k, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(W, (0, 0), k, borderType=cv2.BORDER_REPLICATE)
    sm = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.nan)
    sm = np.where(np.isfinite(sm), sm, ref)
    tt = np.clip((sm - g) / (r - g), 0.0, 1.0).astype(np.float32)
    big = cv2.resize(tt, (nx * ts, ny * ts), interpolation=cv2.INTER_CUBIC)[:h, :w]
    t = np.clip(big, 0.0, 1.0)
    good = valid & (t <= GOOD_T)
    return dict(t=t, valid=valid, good=good, ref=ref, green=g, red=r, tiles=sig)


def noise_overlay(info):
    """QImage (RGBA) of the noise carpet for the picture of analyse_noise."""
    t, valid = info["t"], info["valid"]
    xs = [s[0] for s in NOISE_STOPS]
    rgb = np.stack([np.interp(t, xs, [s[1][c] for s in NOISE_STOPS]) for c in range(3)], -1)
    soft = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 2.0)
    alpha = (NOISE_ALPHA + 0.12 * t) * np.clip((soft - 0.5) * 2.0, 0.0, 1.0)
    out = np.empty(t.shape + (4,), np.uint8)
    out[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out = np.ascontiguousarray(out)
    h, w = t.shape
    return QImage(out.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


# =============================================================================
# largest rectangle inside a mask, Smart Crop search
# =============================================================================
def _fit_map(ii, hh, ww):
    """True at every top-left position where an hh x ww box holds no bad cell (ii = integral image of the bad cells)"""
    return (ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]) == 0


def best_rect(good, ratios, grow=True):
    """Largest axis-parallel rectangle that lies completely in `good` (bool (H, W)).
    ratios: width / height values to try (one value = fixed format). -> (area, x, y, w, h) or None.
    Binary search of the size per ratio with an integral image (fast, all numpy); with grow=True (free format) the box is then
    pushed out side by side as long as it stays in the mask."""
    H, W = good.shape
    if H < 2 or W < 2 or not good.any():
        return None
    ii = np.zeros((H + 1, W + 1), np.int32)
    ii[1:, 1:] = (~good).astype(np.int32).cumsum(0).cumsum(1)
    ys, xs = np.nonzero(good)
    cy, cx = ys.mean(), xs.mean()
    best = None
    for a in ratios:
        lo, hi = 0, int(min(H, W / float(a)))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            ww = max(1, int(round(mid * a)))
            if ww <= W and _fit_map(ii, mid, ww).any():
                lo = mid
            else:
                hi = mid - 1
        if lo < 2:
            continue
        hh, ww = lo, max(1, int(round(lo * a)))
        if best is not None and hh * ww <= best[0]:
            continue
        fm = _fit_map(ii, hh, ww)
        py, px = np.nonzero(fm)
        k = int(np.argmin((py + hh / 2.0 - cy) ** 2 + (px + ww / 2.0 - cx) ** 2))       # the place nearest to the middle of the good area
        best = (hh * ww, int(px[k]), int(py[k]), ww, hh)
    if best is None or not grow:
        return best
    _a, x, y, ww, hh = best

    def ok(x0, y0, x1, y1):
        return 0 <= x0 and 0 <= y0 and x1 <= W and y1 <= H and ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] == 0

    x0, y0, x1, y1 = x, y, x + ww, y + hh
    moved = True
    while moved:
        moved = False
        for dx0, dy0, dx1, dy1 in ((-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)):
            if ok(x0 + dx0, y0 + dy0, x1 + dx1, y1 + dy1):
                x0, y0, x1, y1 = x0 + dx0, y0 + dy0, x1 + dx1, y1 + dy1
                moved = True
    return ((x1 - x0) * (y1 - y0), x0, y0, x1 - x0, y1 - y0)


FREE_RATIOS = tuple(np.geomspace(1.0 / 3.0, 3.0, 21))


def _small_good(good, long_side):
    """mask shrunk to about long_side cells; a cell counts only if it is good everywhere (the frame never reaches a bad pixel)"""
    h, w = good.shape
    s = min(1.0, long_side / float(max(h, w)))
    sw, sh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    sm = cv2.resize(good.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.999
    return sm, sw / float(w), sh / float(h)


def rect_at_angle(good, angle, ratio=None, long_side=220):
    """Largest frame in the good area of the picture turned by `angle`. -> ((x0, y0, x1, y1) on the turned canvas of the full
    picture, share of the picture area) or (None, 0)."""
    h, w = good.shape
    sm, fx, fy = _small_good(good, long_side)
    sh, sw = sm.shape
    M, sWr, sHr = rot_geometry(sw, sh, angle)
    g = cv2.warpAffine(sm.astype(np.uint8), M, (sWr, sHr), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not angle:
        g = sm
    r = best_rect(g, FREE_RATIOS if ratio is None else (ratio,), grow=ratio is None)
    if r is None:
        return None, 0.0
    return _to_full(r, (sWr, sHr), (w, h), angle, fx, fy), r[0] / float(sw * sh)


def _to_full(r, small_canvas, full_wh, angle, fx, fy):
    """rectangle on the small turned canvas -> the turned canvas of the full picture (about the canvas centres)"""
    _a, x, y, ww, hh = r
    sWr, sHr = small_canvas
    _M, Wr, Hr = rot_geometry(full_wh[0], full_wh[1], angle)
    s = 0.5 * (fx + fy)
    cx, cy = (x + ww / 2.0 - sWr / 2.0) / s + Wr / 2.0, (y + hh / 2.0 - sHr / 2.0) / s + Hr / 2.0
    hw, hh2 = ww / s / 2.0, hh / s / 2.0
    x0, y0, x1, y1 = max(0.0, cx - hw), max(0.0, cy - hh2), min(float(Wr), cx + hw), min(float(Hr), cy + hh2)
    return (x0, y0, x1, y1)


def smart_search(good, ratio=None, long_side=180, prefer=0.985):
    """Smart Crop: the turn in whole degrees (-45 .. +45; 90 degrees more gives the same boxes) at which one rectangle covers the most good
    area. Among turns that reach `prefer` of the best area the smallest turn wins (no needless turning).
    -> dict(angle, rect (turned canvas of the full picture), share) or None."""
    if NDI is not None:
        good = NDI.binary_fill_holes(good)                    # only the edges are cut: noisy spots inside stay in the picture
    h, w = good.shape
    sm, fx, fy = _small_good(good, long_side)
    sh, sw = sm.shape
    ratios = FREE_RATIOS if ratio is None else (ratio,)

    def area(angle):
        M, sWr, sHr = rot_geometry(sw, sh, angle)
        g = sm if not angle else cv2.warpAffine(sm.astype(np.uint8), M, (sWr, sHr), flags=cv2.INTER_NEAREST,
                                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        r = best_rect(g, ratios, grow=False)
        return (0 if r is None else r[0]), r, (sWr, sHr)

    cand = {}
    for a in range(-45, 46):                                  # whole degrees only (fractions interpolate badly at the edges)
        cand[float(a)] = area(float(a))[0]
    best = max(cand.values())
    if best <= 0:
        return None
    a1 = min((a for a, v in cand.items() if v >= prefer * best), key=abs)
    rect, share = rect_at_angle(good, a1, ratio, long_side=max(long_side, 260))
    if rect is None:
        return None
    return dict(angle=float(a1), rect=rect, share=share)



# =============================================================================
# the view: turned picture, noise carpet, crop frame
# =============================================================================
class SmartCropView(QWidget):
    changed = Signal()
    HS = 8              # handle size
    MOVE_R = 11         # radius of the move symbol
    MIN = 24            # smallest frame (canvas pixels)
    PAD = 26            # room around the picture (the move symbol may stand outside the frame)

    def __init__(self):
        super().__init__()
        self.arr, self.pix, self.overlay = None, None, None
        self.show_overlay = False
        self.angle, self.M, self.Wr, self.Hr = 0.0, None, 0, 0
        self.crop = QRectF()
        self.ratio = None
        self._drag = None
        self.setMinimumSize(560, 380)
        self.setMouseTracking(True)

    # ---- data --------------------------------------------------------------------------------------------------
    def set_array(self, arr):
        self.arr = arr
        self.pix = QPixmap.fromImage(arr_to_qimage(arr))
        self._geom_for(0.0)
        self.crop = QRectF(0, 0, self.Wr, self.Hr)
        self.update()
        self.changed.emit()

    def set_overlay(self, qimg):
        self.overlay = None if qimg is None else QPixmap.fromImage(qimg)
        self.update()

    def set_show_overlay(self, flag):
        self.show_overlay = bool(flag)
        self.update()

    def _geom_for(self, angle):
        h, w = self.arr.shape[:2]
        self.angle = float(angle)
        self.M, self.Wr, self.Hr = rot_geometry(w, h, self.angle)

    def set_angle(self, angle):
        """turns the picture; the frame keeps its size and its place relative to the middle of the canvas"""
        if self.arr is None:
            return
        c = self.crop
        ox, oy = c.center().x() - self.Wr / 2.0, c.center().y() - self.Hr / 2.0
        self._geom_for(angle)
        cx, cy = self.Wr / 2.0 + ox, self.Hr / 2.0 + oy
        self._place(cx, cy, c.width(), c.height())
        self.update()
        self.changed.emit()

    def _place(self, cx, cy, ww, hh):
        """frame of size ww x hh as close to (cx, cy) as the canvas allows (shrunk to fit, the format kept)"""
        W, H = float(self.Wr), float(self.Hr)
        f = min(1.0, W / max(ww, 1e-6), H / max(hh, 1e-6))
        ww, hh = ww * f, hh * f
        x0 = min(max(cx - ww / 2.0, 0.0), W - ww)
        y0 = min(max(cy - hh / 2.0, 0.0), H - hh)
        self.crop = QRectF(x0, y0, ww, hh)

    def set_crop(self, x0, y0, x1, y1):
        self.crop = QRectF(x0, y0, x1 - x0, y1 - y0)
        self.update()
        self.changed.emit()

    def full_frame(self):
        return (0.0, 0.0, float(self.Wr), float(self.Hr))

    def fit_ratio_centered(self, a):
        """largest frame of format a (w / h) in the canvas, around the middle of the current frame"""
        W, H = float(self.Wr), float(self.Hr)
        ww = min(W, H * a)
        hh = ww / a
        c = self.crop.center()
        self._place(c.x(), c.y(), ww, hh)
        self.update()
        self.changed.emit()

    # ---- geometry ----------------------------------------------------------------------------------------------
    def geom(self):
        r = QRectF(self.rect()).adjusted(self.PAD, self.PAD, -self.PAD, -self.PAD)
        s = min(r.width() / max(self.Wr, 1), r.height() / max(self.Hr, 1))
        tw, th = self.Wr * s, self.Hr * s
        return QRectF(r.center().x() - tw / 2, r.center().y() - th / 2, tw, th), s

    def _picture_transform(self):
        """picture pixels (edge coordinates) -> widget"""
        from PySide6.QtGui import QTransform
        a, b, c = self.M[0]
        d, e, f = self.M[1]
        c2 = c + 0.5 - 0.5 * a - 0.5 * b                # cv2 works on pixel centres, QPainter on pixel edges
        f2 = f + 0.5 - 0.5 * d - 0.5 * e
        tgt, s = self.geom()
        return QTransform(a, d, b, e, c2, f2) * QTransform(s, 0, 0, s, tgt.left(), tgt.top())

    def _wrect(self):
        tgt, s = self.geom()
        c = self.crop
        return QRectF(tgt.left() + c.left() * s, tgt.top() + c.top() * s, c.width() * s, c.height() * s)

    def _handles(self):
        r = self._wrect()
        xs, ys = (r.left(), r.center().x(), r.right()), (r.top(), r.center().y(), r.bottom())
        out = []
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                if ix == 1 and iy == 1:
                    continue
                out.append(((ix, iy), QPointF(x, y)))
        return out

    def move_pos(self):
        """centre of the move symbol: just outside the top right corner of the frame (inside it if there is no room)"""
        r = self._wrect()
        d = self.MOVE_R + 6
        x, y = r.right() + d * 0.75, r.top() - d * 0.75
        if x + self.MOVE_R > self.width() - 2 or y - self.MOVE_R < 2:
            x, y = r.right() - d, r.top() + d
        return QPointF(x, y)

    # ---- painting ----------------------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 10, 10)
        p.fillPath(path, QColor("#02030a"))
        if self.pix is None:
            return
        tgt, s = self.geom()
        p.fillRect(tgt, QColor("#0a0e1b"))                          # the turned canvas (corners without picture)
        p.save()
        p.setTransform(self._picture_transform())
        p.drawPixmap(0, 0, self.pix)
        if self.show_overlay and self.overlay is not None:
            p.drawPixmap(0, 0, self.overlay)
        p.restore()
        r = self._wrect()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRect(QRectF(tgt.left(), tgt.top(), tgt.width(), r.top() - tgt.top()))
        p.drawRect(QRectF(tgt.left(), r.bottom(), tgt.width(), tgt.bottom() - r.bottom()))
        p.drawRect(QRectF(tgt.left(), r.top(), r.left() - tgt.left(), r.height()))
        p.drawRect(QRectF(r.right(), r.top(), tgt.right() - r.right(), r.height()))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 55), 1))                 # thirds as a guide
        for k in (1, 2):
            x = r.left() + r.width() * k / 3.0
            y = r.top() + r.height() * k / 3.0
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QPen(QColor(GOLD), 2))
        p.drawRect(r)
        for _, q in self._handles():
            p.setPen(QPen(QColor("#101627"), 1))
            p.setBrush(QColor(GOLD))
            p.drawRoundedRect(QRectF(q.x() - self.HS / 2, q.y() - self.HS / 2, self.HS, self.HS), 2, 2)
        self._paint_move(p, self.move_pos(), self._drag is not None and self._drag[0] == "m")

    def _paint_move(self, p, c, active):
        R = self.MOVE_R
        g = QRadialGradient(c.x() - R * 0.3, c.y() - R * 0.4, R * 1.6)
        g.setColorAt(0.0, QColor("#ffe9b0"))
        g.setColorAt(0.6, QColor(GOLD))
        g.setColorAt(1.0, QColor("#a8741f"))
        p.setPen(QPen(QColor("#101627"), 1.2))
        p.setBrush(QBrush(g))
        p.drawEllipse(c, R + (1.5 if active else 0.0), R + (1.5 if active else 0.0))
        p.setPen(QPen(QColor("#1c1203"), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        a, h = R * 0.62, R * 0.26
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tip = QPointF(c.x() + dx * a, c.y() + dy * a)
            p.drawLine(QPointF(c.x() - dx * a, c.y() - dy * a), tip)
            n = QPointF(-dy, dx)
            p.drawLine(tip, QPointF(tip.x() - dx * h + n.x() * h, tip.y() - dy * h + n.y() * h))
            p.drawLine(tip, QPointF(tip.x() - dx * h - n.x() * h, tip.y() - dy * h - n.y() * h))

    # ---- mouse ---------------------------------------------------------------------------------------------------
    def _on_move_symbol(self, pos):
        c = self.move_pos()
        return (pos.x() - c.x()) ** 2 + (pos.y() - c.y()) ** 2 <= (self.MOVE_R + 3) ** 2

    def _near_handle(self, pos):
        for key, q in self._handles():
            if abs(pos.x() - q.x()) <= 8 and abs(pos.y() - q.y()) <= 8:
                return key
        return None

    def mousePressEvent(self, e):
        if self.pix is None or e.button() != Qt.LeftButton:
            return
        pos = e.position()
        if self._on_move_symbol(pos):
            self._drag = ("m", None, QRectF(self.crop), pos)
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        key = self._near_handle(pos)
        if key is not None:
            self._drag = ("h", key, QRectF(self.crop), pos)
            return
        if self._wrect().contains(pos):
            self._drag = ("m", None, QRectF(self.crop), pos)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.pix is None:
            return
        pos = e.position()
        if self._drag is None:
            if self._on_move_symbol(pos):
                self.setCursor(Qt.SizeAllCursor)
            elif self._near_handle(pos) is not None:
                ix, iy = self._near_handle(pos)
                self.setCursor(Qt.SizeHorCursor if iy == 1 else Qt.SizeVerCursor if ix == 1 else
                               (Qt.SizeFDiagCursor if ix == iy else Qt.SizeBDiagCursor))
            else:
                self.setCursor(Qt.OpenHandCursor if self._wrect().contains(pos) else Qt.ArrowCursor)
            return
        kind, key, c0, p0 = self._drag
        tgt, s = self.geom()
        d = (pos - p0) / s
        W, H = float(self.Wr), float(self.Hr)
        x0, y0, x1, y1 = c0.left(), c0.top(), c0.right(), c0.bottom()
        if kind == "m":
            dx = float(np.clip(d.x(), -x0, W - x1))
            dy = float(np.clip(d.y(), -y0, H - y1))
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        elif self.ratio is None:
            ix, iy = key
            if ix == 0:
                x0 = float(np.clip(x0 + d.x(), 0, x1 - self.MIN))
            if ix == 2:
                x1 = float(np.clip(x1 + d.x(), x0 + self.MIN, W))
            if iy == 0:
                y0 = float(np.clip(y0 + d.y(), 0, y1 - self.MIN))
            if iy == 2:
                y1 = float(np.clip(y1 + d.y(), y0 + self.MIN, H))
        else:
            x0, y0, x1, y1 = self._drag_ratio(key, c0, d, W, H)
        self.crop = QRectF(x0, y0, x1 - x0, y1 - y0)
        self.update()
        self.changed.emit()

    def _drag_ratio(self, key, c0, d, W, H):
        """handle drag with a fixed format: corners keep the opposite corner, edges keep the opposite edge and the middle"""
        a = self.ratio
        ix, iy = key
        x0, y0, x1, y1 = c0.left(), c0.top(), c0.right(), c0.bottom()
        mn = self.MIN
        if ix != 1 and iy != 1:                                   # corner
            ax = x1 if ix == 0 else x0
            ay = y1 if iy == 0 else y0
            ww = abs((x0 + d.x() if ix == 0 else x1 + d.x()) - ax)
            hh = abs((y0 + d.y() if iy == 0 else y1 + d.y()) - ay)
            ww = max(ww, hh * a, mn)
            maxw = min(ax if ix == 0 else W - ax, (ay if iy == 0 else H - ay) * a)
            ww = min(ww, maxw)
            hh = ww / a
            nx0, nx1 = (ax - ww, ax) if ix == 0 else (ax, ax + ww)
            ny0, ny1 = (ay - hh, ay) if iy == 0 else (ay, ay + hh)
            return nx0, ny0, nx1, ny1
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if ix == 1:                                               # top / bottom edge
            ay = y1 if iy == 0 else y0
            hh = max(mn, abs((y0 + d.y() if iy == 0 else y1 + d.y()) - ay))
            hh = min(hh, ay if iy == 0 else H - ay, 2.0 * min(cx, W - cx) / a)
            ww = hh * a
            ny0, ny1 = (ay - hh, ay) if iy == 0 else (ay, ay + hh)
            return cx - ww / 2.0, ny0, cx + ww / 2.0, ny1
        ax = x1 if ix == 0 else x0                                # left / right edge
        ww = max(mn, abs((x0 + d.x() if ix == 0 else x1 + d.x()) - ax))
        ww = min(ww, ax if ix == 0 else W - ax, 2.0 * min(cy, H - cy) * a)
        hh = ww / a
        nx0, nx1 = (ax - ww, ax) if ix == 0 else (ax, ax + ww)
        return nx0, cy - hh / 2.0, nx1, cy + hh / 2.0

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(Qt.ArrowCursor)
        self.update()



# =============================================================================
# small widgets (the QHC look without the QHC library)
# =============================================================================
BTN = {   # top, bottom, text
    "gold": ("#f4d283", "#b87623", "#1c1203"),
    "cyan": ("#72dcc4", "#1d8574", "#03211c"),
    "ghost": ("#2a3350", "#161d33", "#c9cfdf"),
}


def _btn_qss():
    out = []
    for k, (a, b, c) in BTN.items():
        out.append("QPushButton[v=\"%s\"]{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 %s,stop:1 %s);color:%s;border:1px solid #101627;"
                   "border-radius:8px;padding:0 10px;font-weight:600}"
                   "QPushButton[v=\"%s\"]:hover{border:1px solid #ffffff55}"
                   "QPushButton[v=\"%s\"]:checked{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #5fe0c4,stop:1 #1d8574);color:#03211c;border:1px solid #9ff0dd}"
                   % (k, a, b, c, k, k))
    return "\n".join(out)


def make_button(text, variant="ghost", height=28, checkable=False):
    b = QPushButton(text)
    b.setProperty("v", variant)
    b.setFixedHeight(height)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.NoFocus)
    return b


QSS = """
QDialog, QWidget#root { background: %s; color: %s; }
QLabel { color: %s; }
QCheckBox { color: %s; spacing: 7px; }
QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px; border: 1px solid #3d4e78; background: #0b1020; }
QCheckBox::indicator:checked { background: %s; border: 1px solid #f4d283; }
QToolTip { background: #1b2643; color: #e7eaf3; border: 1px solid #3d4e78; padding: 4px; }
QSlider::groove:horizontal { height: 4px; background: #232c48; border-radius: 2px; }
QSlider::sub-page:horizontal { background: %s; border-radius: 2px; }
QSlider::handle:horizontal { background: #f4d283; width: 14px; margin: -6px 0; border-radius: 7px; border: 1px solid #101627; }
%s
""" % (BG, TEXT, TEXT, TEXT, GOLD, GOLD, _btn_qss())


class SliderRow(QWidget):
    """caption, value and reset button above a slider (integer steps)"""
    def __init__(self, label, lo, hi, default, fmt):
        super().__init__()
        self.default, self.fmt = default, fmt
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        lb = QLabel(label)
        lb.setFont(font(9.5))
        top.addWidget(lb)
        top.addStretch(1)
        self.val = QLabel()
        self.val.setFont(font(9))
        self.val.setStyleSheet("color:%s" % GOLD)
        top.addWidget(self.val)
        rb = make_button("↺", "ghost", 20)
        rb.setToolTip(TR("Reset to the default value"))
        rb.setFixedWidth(30)
        rb.clicked.connect(lambda: self.s.setValue(self.default))
        top.addWidget(rb)
        v.addLayout(top)
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(lo, hi)
        self.s.setValue(default)
        self.s.setSingleStep(1)
        self.s.setPageStep(10)
        self.s.setCursor(Qt.PointingHandCursor)
        self.s.valueChanged.connect(self._upd)
        v.addWidget(self.s)
        self._upd(default)

    def _upd(self, x):
        self.val.setText(self.fmt(x))

    def set_quiet(self, x):
        self.s.blockSignals(True)
        self.s.setValue(int(x))
        self.s.blockSignals(False)
        self._upd(int(x))


def _open_url(url):
    try:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(url))
    except Exception:
        import webbrowser
        webbrowser.open(url)


def kofi_pixmap(size=30):
    """the Ko-fi cup: 'kofi_logo.png' beside this script if there is one, otherwise drawn"""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kofi_logo.png")
    if os.path.isfile(f):
        pm = QPixmap(f)
        if not pm.isNull():
            return pm.scaledToHeight(size, Qt.SmoothTransformation)
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    u = size / 56.0
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#29abe0"))
    p.drawRoundedRect(0, 0, size, size, 12 * u, 12 * u)
    p.setBrush(QColor("#ffffff"))
    cup = QPainterPath()
    cup.moveTo(10 * u, 20 * u); cup.lineTo(40 * u, 20 * u); cup.lineTo(38 * u, 38 * u)
    cup.quadTo(37 * u, 44 * u, 31 * u, 44 * u); cup.lineTo(19 * u, 44 * u); cup.quadTo(13 * u, 44 * u, 12 * u, 38 * u)
    cup.closeSubpath()
    p.drawPath(cup)
    pen = QPen(QColor("#ffffff"), 4 * u)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawArc(int(34 * u), int(23 * u), int(12 * u), int(14 * u), -80 * 16, 170 * 16)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#ff5e5b"))
    heart = QPainterPath()
    heart.moveTo(25 * u, 38 * u)
    heart.cubicTo(14 * u, 31 * u, 17 * u, 24 * u, 22 * u, 25 * u)
    heart.cubicTo(24 * u, 25.5 * u, 25 * u, 27 * u, 25 * u, 27 * u)
    heart.cubicTo(25 * u, 27 * u, 26 * u, 25.5 * u, 28 * u, 25 * u)
    heart.cubicTo(33 * u, 24 * u, 36 * u, 31 * u, 25 * u, 38 * u)
    p.drawPath(heart)
    p.end()
    return pm


# =============================================================================
# the window
# =============================================================================
class SmartCropDialog(QDialog):
    """buttons on the left, the picture with the frame on the right. -> result_crop() = (rect or None, angle)
    pic: (h, w, 3) uint8 preview picture; empty: bool (h, w) or None (taken from the picture); full_wh: size of the real image."""

    PANEL_W = 236

    def __init__(self, pic, empty, full_wh, parent=None):
        super().__init__(parent)
        self.setWindowTitle("QHC Smart Crop v%s by %s" % (VERSION, AUTHOR))
        self.setStyleSheet(QSS)
        self.full = (pic.shape[0], pic.shape[1])
        self.full_wh = full_wh
        self.empty_in = empty
        self.noise = None
        self.rot0 = 0.0
        hl = QHBoxLayout(self)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(12)

        left = QWidget()
        left.setFixedWidth(self.PANEL_W)
        v = QVBoxLayout(left)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(7)

        v.addWidget(self._head(TR("Turn")))
        self.rot = SliderRow(TR("Angle"), -1800, 1800, 0, lambda x: "%+.1f°" % (x / 10.0) if x else "0.0°")
        self.rot.setToolTip(TR("Turns the picture by up to 180° to either side (0.1° steps; arrow keys: 0.1°, Page keys: 1°). "
                               "The screen only shows the turn - the real pixels are interpolated once, when you apply the crop."))
        self.rot.s.valueChanged.connect(self._angle_changed)
        v.addWidget(self.rot)

        v.addSpacing(4)
        v.addWidget(self._head(TR("Frame")))
        self.cb_auto = QCheckBox(TR("Auto crop (empty borders)"))
        self.cb_auto.setFont(font(9.5))
        self.cb_auto.setChecked(True)
        self.cb_auto.setToolTip(TR("Puts the frame inside the empty (black) borders of stacking and mosaics. On by default."))
        self.cb_auto.toggled.connect(self._auto_toggled)
        v.addWidget(self.cb_auto)
        self.cb_noise = QCheckBox(TR("Show noise"))
        self.cb_noise.setFont(font(9.5))
        self.cb_noise.setChecked(True)
        self.cb_noise.setToolTip(TR("Shows the noise as a soft coloured carpet: green = little noise, yellow and orange = more, "
                                    "red = the most. Empty (black) areas get no colour. Cut where it turns orange or red."))
        self.cb_noise.toggled.connect(self._noise_toggled)
        v.addWidget(self.cb_noise)
        self.legend = QLabel()
        self.legend.setFixedHeight(8)
        self.legend.setStyleSheet("border-radius:4px;background:qlineargradient(x1:0,y1:0,x2:1,y2:0,%s)" %
                                  ",".join("stop:%.2f rgb(%d,%d,%d)" % ((t,) + c) for t, c in NOISE_STOPS))
        lg = QHBoxLayout()
        lg.setContentsMargins(26, 0, 0, 0)
        lg.setSpacing(6)
        l1, l2 = QLabel(TR("low")), QLabel(TR("high"))
        for lb in (l1, l2):
            lb.setFont(font(8.5))
            lb.setStyleSheet("color:%s" % MUTED)
        lg.addWidget(l1)
        lg.addWidget(self.legend, 1)
        lg.addWidget(l2)
        self.legend_row = QWidget()
        self.legend_row.setLayout(lg)
        self.legend_row.setVisible(False)
        v.addWidget(self.legend_row)
        self.cb_solve = QCheckBox(TR("Plate solve after the crop"))
        self.cb_solve.setFont(font(9.5))
        self.cb_solve.setChecked(True)
        self.cb_flip = QCheckBox(TR("Let Siril flip the image"))
        self.cb_flip.setFont(font(9.5))
        self.cb_flip.setChecked(False)
        self.cb_flip.setToolTip(TR("Siril's plate solver turns a mirrored image the right way round. Off (default): the image stays as you "
                                   "see it here. On: Siril may flip it while solving."))
        self.cb_solve.setToolTip(TR("Siril's plate solver runs over the result when it has no valid solution: after a turn, or when "
                                    "the image was not solved before. A solved image cut without a turn keeps its solution "
                                    "(moved onto the new pixels) and is not solved again."))
        v.addWidget(self.cb_solve)
        v.addWidget(self.cb_flip)
        self.cb_solve.toggled.connect(self.cb_flip.setEnabled)
        self.b_smart = make_button("✦  " + TR("Smart Crop"), "cyan", 32)
        self.b_smart.setToolTip(TR("Turns the picture so that one rectangle covers the largest area with good noise "
                                   "(e.g. strong field rotation) and puts the frame there. Respects the chosen format."))
        self.b_smart.clicked.connect(self.smart_crop)
        v.addWidget(self.b_smart)

        v.addSpacing(4)
        v.addWidget(self._head(TR("Aspect ratio")))
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self.ratio_group = QButtonGroup(self)
        self.ratio_group.setExclusive(True)
        self.ratio_btns = {}
        self.ratios = [(n, (self.full_wh[0] / float(self.full_wh[1]) if a == "orig" else a), tp) for n, a, tp in RATIOS]
        for i, (name, a, tip) in enumerate(self.ratios):
            b = make_button(name, "ghost", 28, checkable=True)
            b.setToolTip(TR(tip))
            b.clicked.connect(lambda _=False, n=name: self.set_ratio(n))
            self.ratio_group.addButton(b)
            self.ratio_btns[name] = b
            if a is None:
                grid.addWidget(b, 0, 0, 1, 2)
            else:
                grid.addWidget(b, 1 + (i - 1) // 2, (i - 1) % 2)
        self.ratio_btns["Free"].setChecked(True)
        v.addLayout(grid)

        v.addStretch(1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setFont(font(9))
        self.info.setStyleSheet("color:%s" % MUTED)
        v.addWidget(self.info)
        b_reset = make_button(TR("Remove crop"), "ghost", 30)
        b_reset.setToolTip(TR("Use the complete image again (no turn, no cut)."))
        b_reset.clicked.connect(self._reset)
        v.addWidget(b_reset)
        b_c = make_button(TR("Cancel"), "ghost", 30)
        b_c.setToolTip(TR("Close without changing the image."))
        b_c.clicked.connect(self.reject)
        v.addWidget(b_c)
        b_ok = make_button(TR("Apply crop"), "gold", 32)
        b_ok.setToolTip(TR("Keep only the area inside the frame. A turned picture is interpolated now, once, from the real pixels."))
        b_ok.clicked.connect(self.accept)
        v.addWidget(b_ok)
        hl.addWidget(left)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addLayout(self._title_row())
        self.view = SmartCropView()
        self.view.set_array(pic)
        self.view.changed.connect(self._upd_info)
        right.addWidget(self.view, 1)
        cap = QLabel(TR("Drag the gold frame and its handles, or hold the move symbol at its top right corner to move it. "
                        "Only the area inside is kept."))
        cap.setWordWrap(True)
        cap.setFont(font(9))
        cap.setStyleSheet("color:%s" % MUTED)
        right.addWidget(cap)
        hl.addLayout(right, 1)

        if self.cb_auto.isChecked():
            self._auto_frame()
        self.resize(1080, 700)
        self._upd_info()
        if self.cb_noise.isChecked():                 # on by default: the noise carpet is there from the start
            self._noise_toggled(True)

    # ---- title row: name, author and the Ko-fi cup ------------------------------------------------------------------
    def _title_row(self):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        lb = QLabel('QHC Smart Crop <span style="color:%s;font-weight:normal">by %s</span>' % (MUTED, AUTHOR))
        lb.setTextFormat(Qt.RichText)
        lb.setFont(font(12, weight="semibold"))
        lb.setStyleSheet("color:%s" % GOLD)
        row.addWidget(lb)
        row.addStretch(1)
        cup = QLabel()
        cup.setPixmap(kofi_pixmap(30))
        cup.setCursor(Qt.PointingHandCursor)
        cup.setToolTip("Support on Ko-fi: " + KOFI_URL)
        cup.mousePressEvent = lambda _e: _open_url(KOFI_URL)
        row.addWidget(cup)
        return row

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def _head(self, text):
        lb = QLabel(text)
        lb.setFont(font(9.5, weight="semibold"))
        lb.setStyleSheet("color:%s" % GOLD)
        return lb

    def _file_factor(self):
        """real image pixels per preview pixel"""
        return self.full_wh[0] / float(self.full[1])

    def _ratio(self):
        for name, a, _t in self.ratios:
            if self.ratio_btns[name].isChecked():
                return a
        return None

    def _wait(self, on):
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
        else:
            QApplication.restoreOverrideCursor()

    def _noise(self):
        """noise analysis of the preview picture, made once"""
        if self.noise is None:
            self._wait(True)
            try:
                self.noise = analyse_noise(self.view.arr, self.empty_in)
                self.view.set_overlay(noise_overlay(self.noise))
            finally:
                self._wait(False)
        return self.noise

    def _valid_mask(self):
        """not an empty border (cheap: only the empty-border part of the analysis)"""
        if self.noise is not None:
            return self.noise["valid"]
        emp = self.empty_in if self.empty_in is not None else empty_mask_from_picture(self.view.arr)
        return ~_clean_empty(emp)

    # ---- actions -------------------------------------------------------------------------------------------------
    def _angle_changed(self, x):
        self.view.set_angle(x / 10.0)

    def _auto_frame(self):
        valid = self._valid_mask()
        if valid.all():
            r = self.view.full_frame()
            a = self._ratio()
            self.view.set_crop(*r)
            if a is not None:
                self.view.fit_ratio_centered(a)
            return
        rect, _share = rect_at_angle(valid, self.view.angle, self._ratio())
        if rect is not None:
            self.view.set_crop(*rect)

    def _auto_toggled(self, on):
        if on:
            self._auto_frame()
        else:
            a = self._ratio()
            self.view.set_crop(*self.view.full_frame())
            if a is not None:
                self.view.fit_ratio_centered(a)

    def _noise_toggled(self, on):
        if on:
            self._noise()
        self.view.set_show_overlay(on)
        self.legend_row.setVisible(on)
        self._upd_info()

    def set_ratio(self, name):
        a = dict((n, r) for n, r, _t in self.ratios)[name]
        self.ratio_btns[name].setChecked(True)
        self.view.ratio = a
        if a is None:
            self._upd_info()
            return
        info = self._noise()
        good = info["good"]
        if NDI is not None:
            good = NDI.binary_fill_holes(good)
        self._wait(True)
        try:
            rect, _share = rect_at_angle(good, self.view.angle, a)
        finally:
            self._wait(False)
        if rect is None:
            self.view.fit_ratio_centered(a)
        else:
            self.view.set_crop(*rect)

    def smart_crop(self):
        info = self._noise()
        self._wait(True)
        try:
            res = smart_search(info["good"], self._ratio())
        finally:
            self._wait(False)
        if res is None:
            self.info.setText(TR("Smart Crop found no area with good noise - set the frame by hand."))
            return
        if res["share"] > 0.995 and not res["angle"]:
            self.rot.s.setValue(0)
            self.view.set_crop(*self.view.full_frame())
            self._smart_note = TR("Smart Crop: the noise is good everywhere - nothing to cut.")
            self._upd_info()
            return
        self.rot.s.setValue(int(round(res["angle"] * 10)))
        self.view.set_angle(res["angle"])
        self.view.set_crop(*res["rect"])
        self._smart_note = TR("Smart Crop: turned by %d°, the frame keeps %d %% of the picture.") % (int(round(res["angle"])), round(100 * res["share"]))
        self._upd_info()

    def _reset(self):
        self.rot.s.setValue(0)
        self.view.set_angle(0.0)
        self.ratio_btns["Free"].setChecked(True)
        self.view.ratio = None
        self.view.set_crop(*self.view.full_frame())

    def _upd_info(self):
        c = self.view.crop
        f = self._file_factor()
        txt = TR("Result: %d × %d pixels") % (int(round(c.width() * f)), int(round(c.height() * f)))
        if self.view.angle:
            txt += ", " + TR("turned by %.1f°") % self.view.angle
        note = getattr(self, "_smart_note", "")
        if note:
            txt = note + "\n" + txt
            self._smart_note = ""
        self.info.setText(txt)

    # ---- result ----------------------------------------------------------------------------------------------------
    def result_crop(self):
        """-> (rect, angle): rect = (x0, y0, x1, y1) on the turned canvas of the PREVIEW picture, or None (whole picture,
        not turned); angle in degrees (counter-clockwise), 0 = not turned."""
        c = self.view.crop
        ang = round(float(self.view.angle), 2)
        W, H = self.view.Wr, self.view.Hr
        r = (int(round(c.left())), int(round(c.top())), int(round(c.right())), int(round(c.bottom())))
        r = (max(0, r[0]), max(0, r[1]), min(W, r[2]), min(H, r[3]))
        if abs(ang) < 1e-6:
            return (None if r == (0, 0, W, H) else r), 0.0
        return r, ang


# =============================================================================
# the image from / to Siril
# =============================================================================
PREVIEW_LONG = 1700            # long side of the preview picture (pixels)


def planes_of(data):
    """Siril pixel data ((h, w) or (c, h, w)) -> list of 2D float32 planes in 0..1 (uint16 / 65535; floats as they are)"""
    a = np.asarray(data)
    scale = 65535.0 if a.dtype == np.uint16 else 1.0
    a = a.astype(np.float32) / scale
    return [a] if a.ndim == 2 else [a[k] for k in range(a.shape[0])]


def auto_stretch(planes, target=0.25):
    """display stretch of the preview (linked over the channels, like an auto screen stretch): a linear image is lifted to a
    median of 0.25; an image that is already stretched (median above 0.3) is shown as it is.  -> uint8 RGB (h, w, 3)"""
    allv = np.concatenate([p[::max(1, p.size // 400000)].ravel() for p in planes])
    allv = allv[np.isfinite(allv)]
    med = float(np.median(allv)) if allv.size else 0.0
    mad = float(np.median(np.abs(allv - med))) * 1.4826 if allv.size else 0.0
    out = []
    if med > 0.30:
        c0, m = 0.0, 0.5
        hi = float(np.percentile(allv, 99.9)) if allv.size else 1.0
        hi = max(hi, 1e-6)
    else:
        c0 = float(np.clip(med - 2.8 * mad, 0.0, 1.0))
        x = max((med - c0) / max(1.0 - c0, 1e-6), 1e-6)
        m = (target - 1.0) * x / ((2.0 * target - 1.0) * x - target)
        m = float(np.clip(m, 1e-4, 0.9999))
        hi = 1.0
    for p in planes:
        y = np.clip((np.nan_to_num(p) - c0) / max(hi - c0, 1e-6), 0.0, 1.0)
        if med <= 0.30:
            y = (m - 1.0) * y / ((2.0 * m - 1.0) * y - m)
        out.append(np.clip(y, 0.0, 1.0))
    rgb = np.stack(out * 3 if len(out) == 1 else out[:3], -1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def empty_mask_from_planes(planes, shape_hw):
    """True where the image has no data (0 or NaN in ANY plane: stacking / mosaic borders), at the size shape_hw.  Only solid empty
    areas count (a few exact zeros in a dark sky do not)."""
    h, w = shape_hw
    emp = None
    for a in planes:
        st = max(1, int(max(a.shape) // 2000))
        sub = np.asarray(a)[::st, ::st]
        e = (~np.isfinite(sub) | (sub == 0)).astype(np.float32)
        e = cv2.blur(e, (7, 7)) > 0.8
        if e.shape != (h, w):
            e = cv2.resize(e.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
        emp = e if emp is None else (emp | e)
    return emp


BOTTOM_UP = True          # Siril's pixel array: first row = bottom of the picture (FITS order).  Images with ROWORDER = 'TOP-DOWN'
                          # (Siril's flag fit.top_down) hold the top row first


def detect_rows(siril, header_text):
    """sets BOTTOM_UP for the loaded image (Siril's top_down flag, else the ROWORDER keyword) -> text for the log"""
    global BOTTOM_UP
    td = None
    try:
        td = getattr(siril.get_image(False), "top_down", None)
    except Exception:
        td = None
    src = "Siril"
    if td is None:
        src = "ROWORDER"
        for card in header_cards(header_text or ""):
            if card[:8].strip() == "ROWORDER":
                td = "TOP-DOWN" in card[9:].upper()
                break
    if td is None:
        src, td = "default", False
    BOTTOM_UP = not bool(td)
    return "%s (%s)" % ("bottom-up" if BOTTOM_UP else "top-down", src)


def top_down(data):
    """everything on screen (preview, frame, turn direction) is top-down like Siril's own view; Siril's array is usually bottom-up
    (FITS order) -> its rows are flipped once, in both directions (not for a top-down image)"""
    a = np.asarray(data)
    return a[..., ::-1, :] if BOTTOM_UP else a


def make_preview(data):
    """-> (uint8 RGB preview, empty mask at preview size, (full_w, full_h))"""
    pl = planes_of(top_down(data))
    h, w = pl[0].shape
    k = min(1.0, PREVIEW_LONG / float(max(h, w)))
    pw, ph = max(8, int(round(w * k))), max(8, int(round(h * k)))
    small = [cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA) if (pw, ph) != (w, h) else p for p in pl]
    pic = auto_stretch(small)
    emp = empty_mask_from_planes(pl, (ph, pw))
    return pic, emp, (w, h)


def cut_box(w, h, rect, angle):
    """the box that turn_cut really keeps, on the turned canvas of a w x h picture (top-down) -> (M, x0, y0, x1, y1)"""
    M, Wr, Hr = rot_geometry(w, h, angle)
    x0, y0, x1, y1 = (0, 0, Wr, Hr) if rect is None else [int(round(v)) for v in rect]
    x0, x1 = max(0, min(x0, x1)), min(Wr, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(Hr, max(y0, y1))
    if angle and x1 - x0 > 40 and y1 - y0 > 40:            # turned: 2 px inside, so no interpolated edge pixels stay in the frame
        x0, x1, y0, y1 = x0 + 2, x1 - 2, y0 + 2, y1 - 2
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError(TR("The crop is too small."))
    return M, x0, y0, x1, y1


def turn_cut(data, rect, angle):
    """the real pixels turned by `angle` and cut to rect (canvas of the turned full image), ONE Lanczos interpolation.
    data: Siril pixel array ((h, w) or (c, h, w), uint16 or float32) -> same layout and dtype."""
    a = np.asarray(data)
    mono = a.ndim == 2
    hwc = a[..., None] if mono else np.moveaxis(a, 0, -1)
    h, w = hwc.shape[:2]
    M, x0, y0, x1, y1 = cut_box(w, h, rect, angle)
    M2 = M.copy()
    M2[0, 2] -= x0
    M2[1, 2] -= y0
    out = turn_crop(hwc, M2, (x1 - x0, y1 - y0))
    if out.ndim == 2:
        out = out[..., None]
    if a.dtype == np.uint16:
        out = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
    else:
        out = out.astype(np.float32)
    return np.ascontiguousarray(out[..., 0] if mono else np.moveaxis(out, -1, 0))


_WCS_KEYS = ("CTYPE", "CRVAL", "CRPIX", "CDELT", "CROTA", "CD1_", "CD2_", "PC1_", "PC2_", "PV", "LONPOLE", "LATPOLE", "A_", "B_", "AP_",
             "BP_", "RADESYS", "EQUINOX", "CUNIT", "WCSAXES", "PLTSOLVD")


_STRUCT_KEYS = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "BZERO", "BSCALE", "END")


def header_cards(header_text):
    """the single cards of a header text.  Siril hands the header over as lines (one card per line, any length); a plain FITS
    block (80 characters per card, no line breaks) is cut into cards"""
    text = header_text.replace("\r", "")
    if "\n" in text.strip("\n"):
        cards = [c.rstrip() for c in text.split("\n")]
    else:
        cards = [text[i:i + 80].rstrip() for i in range(0, len(text), 80)]
    return [c for c in cards if c.strip()]


def strip_wcs(header_text):
    """header text without the plate solution (no longer true after a turn) and without the size/format cards (they
    describe the old picture); one card per line, as Siril gives it"""
    keep = []
    for card in header_cards(header_text):
        key = card[:8].strip()
        if key in _STRUCT_KEYS or key.startswith("NAXIS"):
            continue
        if key and any(key.startswith(k) for k in _WCS_KEYS):
            continue
        keep.append(card)
    return "\n".join(keep)


def get_pixels(siril):
    return siril.get_image_pixeldata()


def parse_header(header_text):
    """Siril's header text -> astropy Header (broken cards are fixed or left out, no warnings)"""
    import warnings
    from astropy.io import fits as pyfits
    h = pyfits.Header()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for card in header_cards(header_text or ""):
            if card.strip() in ("", "END"):
                continue
            try:
                c = pyfits.Card.fromstring(card[:80].ljust(80))
                c.verify("fix")
                h.append(c, end=True)
            except Exception:
                pass
    return h


def new_header(header_text, W, H, box, M, nw, nh):
    """header for the cut (and maybe turned) picture: everything of the old header, the plate solution moved onto the new
    pixels (exact, an affine change of the pixel grid; SIP distortion terms belong to the old grid and are left out).
    box = (x0, y0) of the kept box on the turned canvas (top-down), M = turn of rot_geometry.  -> (header text, moved?)"""
    import warnings
    from astropy.io import fits as pyfits
    from astropy.wcs import WCS
    old = parse_header(header_text)
    out = parse_header(strip_wcs(header_text))
    moved = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = WCS(old, naxis=2)
            ok = w.has_celestial and "CRPIX1" in old
            cd = np.array(w.pixel_scale_matrix, float) if ok else None
        if ok:
            x0, y0 = box
            # new FITS pixel (1-based, rows bottom-up) -> new display -> canvas -> old display -> old FITS pixel
            if BOTTOM_UP:
                F_new = np.array([[1.0, 0.0, -1.0], [0.0, -1.0, float(nh)], [0.0, 0.0, 1.0]])
            else:
                F_new = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
            T = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]])
            Rinv = np.linalg.inv(np.vstack([M, [0.0, 0.0, 1.0]]))
            if BOTTOM_UP:
                D_old = np.array([[1.0, 0.0, 1.0], [0.0, -1.0, float(H)], [0.0, 0.0, 1.0]])
            else:
                D_old = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
            G = D_old @ Rinv @ T @ F_new
            A, b = G[:2, :2], G[:2, 2]
            crpix = np.array([float(old["CRPIX1"]), float(old["CRPIX2"])])
            new_crpix = np.linalg.solve(A, crpix - b)
            new_cd = cd @ A
            for k in ("CTYPE1", "CTYPE2"):
                out[k] = str(old.get(k, "RA---TAN" if k == "CTYPE1" else "DEC--TAN")).replace("-SIP", "")
            for k in ("CUNIT1", "CUNIT2", "RADESYS", "EQUINOX"):
                if k in old:
                    out[k] = old[k]
            out["CRVAL1"], out["CRVAL2"] = float(old["CRVAL1"]), float(old["CRVAL2"])
            out["CRPIX1"], out["CRPIX2"] = float(new_crpix[0]), float(new_crpix[1])
            for i in (1, 2):
                for j in (1, 2):
                    out["CD%d_%d" % (i, j)] = float(new_cd[i - 1, j - 1])
            out["PLTSOLVD"] = (True, "plate solution moved by QHC Smart Crop")
            moved = True
    except Exception:
        moved = False
    out["HISTORY"] = "QHC Smart Crop v%s: %d x %d px" % (VERSION, nw, nh)
    return out, moved


def header_block(h, out):
    """complete FITS header for the picture `out` (SIMPLE, BITPIX, NAXIS ... END, 80-character cards, no line breaks) - the form
    Siril's header parser (cfitsio) reads"""
    import warnings
    from astropy.io import fits as pyfits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = pyfits.PrimaryHDU(np.zeros((1,) * np.asarray(out).ndim, np.asarray(out).dtype)).header
        for i, n in enumerate(np.asarray(out).shape[::-1]):
            full["NAXIS%d" % (i + 1)] = int(n)
        for c in h.cards:
            if c.keyword in _STRUCT_KEYS or c.keyword.startswith("NAXIS"):
                continue
            full.append(c, end=True)
        return full.tostring(sep="", endcard=True, padding=False)


def get_pixels(siril):
    return siril.get_image_pixeldata()


def _header_text(siril):
    try:
        return getattr(siril.get_image(False), "header", "") or ""
    except Exception:
        return ""


def apply_to_siril(siril, data, rect_prev, angle, prev_wh, full_wh, log=print):
    """does the crop in Siril.  -> (width, height, solution_ok): solution_ok = False when the pixels were put in by the script and
    the image carries an old plate solution that no longer fits (it has to be solved again).
    Without a turn Siril's own 'crop' is used (it keeps header and plate solution).  With a turn, or when Siril's crop does not
    hold the expected pixels, the script cuts itself (Siril's header is not touched: sending a header string upsets Siril)."""
    a = np.asarray(data)
    H, W = a.shape[-2], a.shape[-1]
    to_full = map_rect(rect_prev, prev_wh, full_wh, angle) if rect_prev is not None else None
    M, x0, y0, x1, y1 = cut_box(W, H, to_full, angle)
    nw, nh = x1 - x0, y1 - y0
    if not angle and _crop_with_siril(siril, a, (x0, y0, x1, y1), log):
        return nw, nh, True
    out = np.ascontiguousarray(top_down(turn_cut(top_down(a), to_full, angle)))
    hdr = _header_text(siril)
    if _set_pixels(siril, out):
        return nw, nh, False
    hnew, _moved = new_header(hdr, W, H, (x0, y0), M, nw, nh)       # through a file: the moved plate solution goes with it
    _load_through_file(siril, out, hnew, log)
    return nw, nh, True


def _same_pixels(got, want):
    """Siril's pixels against the expected ones: shape equal and (almost) all sample values equal.  NaN counts as equal
    (drizzle / mosaic borders), tiny float differences are allowed"""
    if got is None or got.shape != want.shape:
        return False
    g = np.asarray(got[..., ::7, ::7], dtype=np.float32)
    w = np.asarray(want[..., ::7, ::7], dtype=np.float32)
    ok = np.isclose(g, w, rtol=1e-5, atol=1e-6, equal_nan=True)
    return float(ok.mean()) > 0.995


def _crop_with_siril(siril, a, box, log):
    """Siril's own 'crop x y w h'.  box = the frame in Siril's view (top-down, like the selection in Siril's window).
    -> True when Siril's crop holds the expected pixels; if not, the log says what Siril did (the script then cuts itself)"""
    x0, y0, x1, y1 = box
    H = a.shape[-2]
    rows_view = (H - y1, H - y0) if BOTTOM_UP else (y0, y1)          # the frame's rows in Siril's array
    rows_other = (y0, y1) if BOTTOM_UP else (H - y1, H - y0)
    want = a[..., rows_view[0]:rows_view[1], x0:x1]
    try:
        siril.cmd("crop", str(x0), str(y0), str(x1 - x0), str(y1 - y0))
    except Exception as e:
        log("QHC Smart Crop: crop command: %s" % e)
        return False
    try:
        got = np.asarray(siril.get_image_pixeldata())
    except Exception:
        got = None
    if _same_pixels(got, want):
        return True
    if got is not None and _same_pixels(got, a[..., rows_other[0]:rows_other[1], x0:x1]):
        why = "Siril counted the rows from the other side"
    elif got is not None and got.shape == want.shape:
        why = "same size, other pixels"
    else:
        why = "size %s instead of %s" % (None if got is None else tuple(got.shape), tuple(want.shape))
    log("QHC Smart Crop: Siril's crop gave other pixels than expected (%s) - the script puts the right ones in" % why)
    return False


def _set_pixels(siril, out):
    """set_image_pixeldata, checked by reading the pixels back.  -> True when Siril holds the new picture"""
    try:
        with siril.image_lock():
            siril.set_image_pixeldata(out)
    except Exception:
        pass
    try:
        got = np.asarray(siril.get_image_pixeldata())
    except Exception:
        got = None
    return _same_pixels(got, out)


def _result_name(siril):
    import tempfile
    try:
        f = siril.get_image_filename()
    except Exception:
        f = ""
    if f and os.path.isdir(os.path.dirname(f)):
        return os.path.splitext(f)[0] + "_qhccrop.fit"
    return os.path.join(tempfile.gettempdir(), "qhc_smartcrop_result.fit")


def _load_through_file(siril, out, h, log):
    import warnings
    from astropy.io import fits as pyfits
    name = _result_name(siril)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pyfits.PrimaryHDU(out, header=h).writeto(name, overwrite=True)
    log("QHC Smart Crop: result written to %s and loaded" % name)
    siril.cmd("load", name)


def was_solved(siril):
    """True when the picture in Siril carries a plate solution"""
    try:
        hdr = getattr(siril.get_image(False), "header", None) or ""
    except Exception:
        return False
    for card in header_cards(hdr):
        key = card[:8].strip()
        if key == "CTYPE1" or (key == "PLTSOLVD" and "T" in card[10:31]):
            return True
    return False


def _deg(v, hours=False):
    """header coordinate (number or 'hh mm ss' / 'dd mm ss') -> degrees"""
    try:
        return float(v)
    except Exception:
        pass
    parts = str(v).replace(":", " ").split()
    if len(parts) < 2:
        return None
    sign = -1.0 if parts[0].strip().startswith("-") else 1.0
    d = abs(float(parts[0])) + float(parts[1]) / 60.0 + (float(parts[2]) / 3600.0 if len(parts) > 2 else 0.0)
    return sign * d * (15.0 if hours else 1.0)


def pointing_hint(h):
    """no plate solution: where the telescope pointed (RA/DEC or OBJCTRA/OBJCTDEC) and the optics of the header -> dict or None.
    The pointing is the centre of the whole picture - good enough for a search"""
    ra = dec = None
    if "RA" in h and "DEC" in h:
        ra, dec = _deg(h["RA"]), _deg(h["DEC"])
    if (ra is None or dec is None) and "OBJCTRA" in h and "OBJCTDEC" in h:
        ra, dec = _deg(h["OBJCTRA"], hours=True), _deg(h["OBJCTDEC"])
    if ra is None or dec is None:
        return None
    return dict(ra=ra % 360.0, dec=dec, scale=None, pixel=None, focal=None)


def solve_hint(hdr, full_wh, rect_prev, angle, prev_wh):
    """where the NEW picture lies on the sky, worked out from the OLD plate solution before the cut:
    -> dict(ra, dec (deg) of the new centre, scale (arcsec/px), focal (mm), pixel (um)) or None"""
    try:
        import warnings
        from astropy.io import fits as pyfits
        from astropy.wcs import WCS
        h = pyfits.Header()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for card in header_cards(hdr):
                if card.strip() in ("", "END"):
                    continue
                try:
                    c = pyfits.Card.fromstring(card[:80].ljust(80))
                    c.verify("fix")
                    h.append(c, end=True)
                except Exception:
                    pass
            w = WCS(h, naxis=2)
        if not w.has_celestial:
            return pointing_hint(h)
        W, H = full_wh
        M, Wr, Hr = rot_geometry(W, H, angle)
        x0, y0, x1, y1 = map_rect(rect_prev, prev_wh, full_wh, angle) if rect_prev is not None else (0, 0, Wr, Hr)
        cx, cy = 0.5 * (x0 + x1) - 0.5, 0.5 * (y0 + y1) - 0.5            # centre of the frame on the turned canvas
        R = np.linalg.inv(np.vstack([M, [0.0, 0.0, 1.0]]))
        xd, yd = R[0, 0] * cx + R[0, 1] * cy + R[0, 2], R[1, 0] * cx + R[1, 1] * cy + R[1, 2]   # in Siril's top-down view
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ra, dec = w.all_pix2world([[xd, (H - 1 - yd) if BOTTOM_UP else yd]], 0)[0]
            scale = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600.0
        pix = None
        for k in ("XPIXSZ", "PIXSIZE1", "PIXSIZE"):
            if k in h:
                try:
                    pix = float(h[k])
                    break
                except Exception:
                    pass
        pix = pix or 2.9
        return dict(ra=float(ra) % 360.0, dec=float(dec), scale=scale, pixel=pix, focal=206.265 * pix / scale)
    except Exception:
        return None


def refresh_view(siril, log=print):
    """after Siril's solver flipped the image inside a script, Siril's window keeps showing the old picture until something
    redraws it (undo / redo does).  Putting the pixels Siril holds right now back into Siril makes it redraw."""
    try:
        with siril.image_lock():
            d = np.ascontiguousarray(siril.get_image_pixeldata())
            siril.set_image_pixeldata(d)
        log("QHC Smart Crop: picture refreshed in Siril's window")
    except Exception as e:
        log("QHC Smart Crop: could not refresh the window (%s) - Edit -> Undo / Redo shows the flipped picture" % e)


def solution_parity(siril):
    """what the new plate solution says about the picture: normal (north up, east left, as on the sky) or mirrored"""
    try:
        h = parse_header(_header_text(siril))
        from astropy.wcs import WCS
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.array(WCS(h, naxis=2).pixel_scale_matrix, float)
        det = float(np.linalg.det(m))
        return "solution parity: %s (determinant %+.3g), image rows: %s" % (
            "mirrored" if det > 0 else "normal", det, "bottom-up" if BOTTOM_UP else "top-down")
    except Exception as e:
        return "solution parity could not be read (%s)" % e


def _pixels_now(siril):
    try:
        return np.asarray(siril.get_image_pixeldata())
    except Exception:
        return None


def pixel_change(before, after):
    """what Siril did to the pixels while solving: unchanged / flipped (rows) / mirrored (columns) / other"""
    if before is None or after is None:
        return "pixels could not be compared"
    if after.shape != before.shape:
        return "pixels: size changed %s -> %s" % (tuple(before.shape), tuple(after.shape))
    sub = (Ellipsis, slice(None, None, 5), slice(None, None, 5))

    def same(a, b):
        return bool(np.isclose(a[sub], b[sub], rtol=1e-5, atol=1e-6, equal_nan=True).mean() > 0.995)
    if same(after, before):
        return "pixels after the solve: UNCHANGED"
    if same(after, before[..., ::-1, :]):
        return "pixels after the solve: FLIPPED upside down (rows reversed)"
    if same(after, before[..., ::-1]):
        return "pixels after the solve: MIRRORED left-right (columns reversed)"
    if same(after, before[..., ::-1, ::-1]):
        return "pixels after the solve: turned by 180 degrees"
    return "pixels after the solve: changed in another way"


def solve_again(siril, hint=None, log=print, allow_flip=False):
    """Siril's plate solver over the turned picture.  With the hint from the old solution (new centre, focal length and pixel
    size that give the measured scale) Siril does not need anything from the header; a few forms of the command are tried"""
    log(TR("Plate solving again ..."))
    try:
        siril.update_progress(TR("Plate solving again ..."), -1.0)
    except Exception:
        pass
    nf = [] if allow_flip else ["-noflip"]            # default: the image stays as it is shown in the window
    tries = []
    if hint and not hint.get("focal"):
        tries += [["platesolve"] + nf]
    if hint:
        pos = "%.6f,%+.6f" % (hint["ra"], hint["dec"])
        opt = ["-focal=%.2f" % hint["focal"], "-pixelsize=%.3f" % hint["pixel"]] if hint.get("focal") else []
        log("QHC Smart Crop: solve hint RA %.4f  Dec %+.4f%s" % (hint["ra"], hint["dec"],
            "  scale %.3f\"/px" % hint["scale"] if hint.get("scale") else "  (pointing of the header)"))
        tries += [["platesolve", pos] + opt + ["-force"] + nf, ["platesolve", pos] + opt + nf, ["platesolve", pos] + nf]
    tries += [["platesolve", "-force"] + nf, ["platesolve"] + nf]
    if nf:                                              # last resort when this Siril does not know the option
        tries += [["platesolve"]]
    before = _pixels_now(siril)
    seen = []
    for args in tries:
        if args not in seen:
            seen.append(args)
    tries = seen
    last = ""
    try:
        for args in tries:
            try:
                siril.cmd(*args)
                log(TR("Plate solving done."))
                log("QHC Smart Crop: solved with '%s'" % " ".join(args))
                log("QHC Smart Crop: " + solution_parity(siril))
                log("QHC Smart Crop: " + pixel_change(before, _pixels_now(siril)))
                refresh_view(siril, log)
                return True
            except Exception as e:
                last = str(e) or type(e).__name__
                log("QHC Smart Crop: '%s' -> %s" % (" ".join(args), last))
        log(TR("Plate solving did not succeed (%s). Solve the picture again by hand: Tools -> Astrometry -> Image Plate Solver.") % last)
        return False
    finally:
        try:
            siril.update_progress("", 0.0)
        except Exception:
            pass


def main():
    if s is None:
        print(TR("Not connected to Siril. Start this script from Siril (Scripts -> Python Scripts)."))
        return 1
    siril = s.SirilInterface()
    try:
        siril.connect()
    except Exception:
        print(TR("Not connected to Siril. Start this script from Siril (Scripts -> Python Scripts)."))
        return 1
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        siril.update_progress(TR("Preparing the preview ..."), -1.0)
        data = get_pixels(siril)
        if data is None:
            raise ValueError(TR("No image is loaded in Siril."))
    except Exception as e:
        siril.update_progress("", 0.0)
        QMessageBox.warning(None, "QHC Smart Crop", TR("No image is loaded in Siril.") if "mage" in str(e) else str(e))
        return 1
    siril.log("QHC Smart Crop v%s: pixel rows of this image: %s" % (VERSION, detect_rows(siril, _header_text(siril))))
    pic, emp, full_wh = make_preview(data)
    siril.update_progress("", 0.0)
    dlg = SmartCropDialog(pic, emp, full_wh)
    if dlg.exec() != QDialog.Accepted:
        return 0
    rect, ang = dlg.result_crop()
    if rect is None and not ang:
        siril.log(TR("Nothing to do: no crop and no turn chosen."))
        return 0
    prev_wh = (pic.shape[1], pic.shape[0])
    solved_before = was_solved(siril)
    want_solve = dlg.cb_solve.isChecked()
    hint = None
    if want_solve:
        try:
            hint = solve_hint(getattr(siril.get_image(False), "header", "") or "", full_wh, rect, ang, prev_wh)
        except Exception:
            hint = None
    try:
        siril.undo_save_state("QHC Smart Crop")
    except Exception:
        pass
    try:
        w, h, solution_ok = apply_to_siril(siril, data, rect, ang, prev_wh, full_wh, log=siril.log)
    except Exception as e:
        QMessageBox.warning(None, "QHC Smart Crop", str(e))
        return 1
    siril.log(TR("Smart crop applied: %d × %d pixels.") % (w, h))
    needs = (not solved_before) or (not solution_ok)
    if solved_before and solution_ok:
        siril.log("QHC Smart Crop: the plate solution was kept and fits the new pixels")
    elif want_solve and needs:
        solve_again(siril, hint, log=siril.log, allow_flip=dlg.cb_flip.isChecked())
    elif solved_before and not solution_ok:
        siril.log("QHC Smart Crop: the old plate solution does not fit the cut picture any more - solve it again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
