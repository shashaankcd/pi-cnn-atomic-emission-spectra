import numpy as np
from PIL import Image, ImageDraw, ImageFont


def wavelength_to_rgb_array(wavelengths):
    """
    Standard physical wavelength-to-sRGB curve across 380..760 nm.
    Returns float32 array of shape (len(wavelengths), 3) in [0, 1].
    """
    wls = np.asarray(wavelengths, dtype=np.float32)
    rgb = np.zeros((len(wls), 3), dtype=np.float32)
    for i, w in enumerate(wls):
        if 380 <= w < 440:
            r, g, b = -(w - 440.0) / (440.0 - 380.0), 0.0, 1.0
        elif 440 <= w < 490:
            r, g, b = 0.0, (w - 440.0) / (490.0 - 440.0), 1.0
        elif 490 <= w < 510:
            r, g, b = 0.0, 1.0, -(w - 510.0) / (510.0 - 490.0)
        elif 510 <= w < 580:
            r, g, b = (w - 510.0) / (580.0 - 510.0), 1.0, 0.0
        elif 580 <= w < 645:
            r, g, b = 1.0, -(w - 645.0) / (645.0 - 580.0), 0.0
        elif 645 <= w <= 760:
            r, g, b = 1.0, 0.0, 0.0
        else:
            r, g, b = 0.0, 0.0, 0.0

        # Edge visual falloff
        if 380 <= w < 420:
            factor = 0.35 + 0.65 * (w - 380.0) / (420.0 - 380.0)
        elif 420 <= w <= 690:
            factor = 1.0
        elif 690 < w <= 760:
            factor = 0.35 + 0.65 * (760.0 - w) / (760.0 - 690.0)
        else:
            factor = 0.0

        gamma = 0.80
        rgb[i, 0] = (r * factor) ** gamma if r * factor > 0 else 0.0
        rgb[i, 1] = (g * factor) ** gamma if g * factor > 0 else 0.0
        rgb[i, 2] = (b * factor) ** gamma if b * factor > 0 else 0.0
    return rgb


def spectrum_1d_to_rgb_barcode(spec_1d, wavelengths, height=60, width=None):
    """
    Converts a 1D normalized spectrum [0, 1] into a glowing 2D RGB emission strip (H, W, 3) uint8.
    Applies mild horizontal Gaussian glow enhancement so thin 1-bin spikes render visibly cleanly.
    """
    s = np.asarray(spec_1d, dtype=np.float32)
    s_max = np.max(s)
    if s_max > 1e-8:
        s = np.clip(s / s_max, 0.0, 1.0)
    # Power-law gamma boost (0.65) makes secondary emission lines legible like photographic spectrograms
    s_vis = np.power(s, 0.65)
    wl_rgb = wavelength_to_rgb_array(wavelengths)  # (L, 3)
    strip = np.clip(s_vis[:, None] * wl_rgb * 255.0, 0, 255).astype(np.uint8)  # (L, 3)
    img_arr = np.tile(strip[None, :, :], (height, 1, 1))
    img = Image.fromarray(img_arr, mode="RGB")
    if width is not None and width != len(s):
        img = img.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    return img


def colormap_viridis(t):
    t = np.clip(t, 0.0, 1.0)
    # Approximate viridis control points
    pts = np.array([
        [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142],
        [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]
    ], dtype=np.float32)
    idx = t * (len(pts) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(pts) - 1)
    frac = idx - lo
    col = pts[lo] * (1.0 - frac) + pts[hi] * frac
    return tuple(int(c) for c in col)


def colormap_magma(t):
    t = np.clip(t, 0.0, 1.0)
    pts = np.array([
        [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129],
        [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]
    ], dtype=np.float32)
    idx = t * (len(pts) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(pts) - 1)
    frac = idx - lo
    col = pts[lo] * (1.0 - frac) + pts[hi] * frac
    return tuple(int(c) for c in col)


def get_font(bold=False, size=24):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, int(size))
    except Exception:
        return ImageFont.load_default()


class PilFigure:
    """
    2x-supersampled PIL scientific canvas that renders crisp publication figures at 300 DPI.
    All pixel coordinates supplied by caller are at nominal 1x resolution; scaled 2x internally.
    """
    def __init__(self, width=2400, height=1800, bg=(255, 255, 255), scale=2):
        self.W = width
        self.H = height
        self.scale = scale
        self.img = Image.new("RGBA", (width * scale, height * scale), bg + (255,))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def s(self, v):
        return int(round(v * self.scale))

    def sf(self, v):
        return float(v * self.scale)

    def font(self, size, bold=False):
        return get_font(bold=bold, size=int(round(size * self.scale)))

    def text(self, x, y, txt, size=18, bold=False, color=(20, 20, 20), anchor="la"):
        self.draw.text((self.sf(x), self.sf(y)), str(txt), fill=color, font=self.font(size, bold=bold), anchor=anchor)

    def rotated_text(self, x, y, txt, angle=90, size=18, bold=False, color=(20, 20, 20)):
        fnt = self.font(size, bold=bold)
        bbox = self.draw.textbbox((0, 0), str(txt), font=fnt)
        tw, th = bbox[2] - bbox[0] + 10, bbox[3] - bbox[1] + 10
        txt_img = Image.new("RGBA", (tw, th), (255, 255, 255, 0))
        td = ImageDraw.Draw(txt_img)
        td.text((5 - bbox[0], 5 - bbox[1]), str(txt), fill=color + (255,) if len(color) == 3 else color, font=fnt)
        rot = txt_img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        rw, rh = rot.size
        self.img.alpha_composite(rot, (self.s(x) - rw // 2, self.s(y) - rh // 2))

    def line(self, pts, color=(0, 0, 0), width=2, dashed=False):
        if len(pts) < 2:
            return
        s_pts = [(self.sf(px), self.sf(py)) for px, py in pts]
        w = max(1, self.s(width))
        if not dashed:
            self.draw.line(s_pts, fill=color, width=w, joint="curve")
        else:
            dash_len = 12 * self.scale
            gap_len = 8 * self.scale
            for i in range(len(s_pts) - 1):
                x0, y0 = s_pts[i]
                x1, y1 = s_pts[i + 1]
                dx, dy = x1 - x0, y1 - y0
                dist = np.hypot(dx, dy)
                if dist < 1e-3:
                    continue
                ux, uy = dx / dist, dy / dist
                pos = 0.0
                while pos < dist:
                    end = min(dist, pos + dash_len)
                    self.draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=color, width=w)
                    pos += dash_len + gap_len

    def polygon(self, pts, fill=(220, 20, 60, 70), outline=None):
        s_pts = [(self.sf(px), self.sf(py)) for px, py in pts]
        self.draw.polygon(s_pts, fill=fill, outline=outline)

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1):
        self.draw.rectangle([self.sf(x0), self.sf(y0), self.sf(x1), self.sf(y1)],
                            fill=fill, outline=outline, width=max(1, self.s(width)))

    def circle(self, x, y, r, fill=(0, 0, 255), outline=(0, 0, 0), width=1):
        sx, sy, sr = self.sf(x), self.sf(y), self.sf(r)
        self.draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=fill, outline=outline, width=max(1, self.s(width)))

    def paste_pil(self, pil_img, x0, y0, x1, y1):
        tw = max(1, self.s(x1 - x0))
        th = max(1, self.s(y1 - y0))
        resized = pil_img.convert("RGBA").resize((tw, th), Image.Resampling.BILINEAR)
        self.img.alpha_composite(resized, (self.s(x0), self.s(y0)))

    def save(self, out_path, dpi=300):
        final = self.img.convert("RGB").resize((self.W, self.H), Image.Resampling.LANCZOS)
        final.save(out_path, dpi=(dpi, dpi))


class PilAxes:
    """Coordinate mapper inside a PilFigure panel [x0, y0, x1, y1]."""
    def __init__(self, fig, box, xlim, ylim, title="", xlabel="", ylabel="", xticks=None, yticks=None, xticklabels=None):
        self.fig = fig
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0

        # Background fill + border
        self.fig.rect(self.x0, self.y0, self.x1, self.y1, fill=(252, 253, 255), outline=(50, 50, 50), width=2)

        # Grid and ticks
        if xticks is None:
            xticks = np.linspace(xlim[0], xlim[1], 6)
        if yticks is None:
            yticks = np.linspace(ylim[0], ylim[1], 6)

        for idx, xt in enumerate(xticks):
            px = self.mx(xt)
            if self.x0 < px < self.x1:
                self.fig.line([(px, self.y0), (px, self.y1)], color=(220, 224, 230), width=1, dashed=True)
            self.fig.line([(px, self.y1), (px, self.y1 + 6)], color=(40, 40, 40), width=2)
            lbl = xticklabels[idx] if xticklabels is not None else (f"{xt:.0f}" if abs(xlim[1] - xlim[0]) >= 5 else f"{xt:.2f}")
            self.fig.text(px, self.y1 + 12, lbl, size=18, color=(30, 30, 30), anchor="ma")

        for yt in yticks:
            py = self.my(yt)
            if self.y0 < py < self.y1:
                self.fig.line([(self.x0, py), (self.x1, py)], color=(220, 224, 230), width=1, dashed=True)
            self.fig.line([(self.x0 - 6, py), (self.x0, py)], color=(40, 40, 40), width=2)
            yrange = abs(ylim[1] - ylim[0])
            lbl = f"{yt:.0f}" if yrange >= 10 else (f"{yt:.2f}" if yrange >= 0.2 else f"{yt:.3f}")
            self.fig.text(self.x0 - 12, py, lbl, size=18, color=(30, 30, 30), anchor="rm")

        if title:
            self.fig.text((self.x0 + self.x1) / 2, self.y0 - 16, title, size=22, bold=True, color=(15, 20, 35), anchor="md")
        if xlabel:
            self.fig.text((self.x0 + self.x1) / 2, self.y1 + 44, xlabel, size=20, bold=True, color=(25, 25, 25), anchor="ma")
        if ylabel:
            self.fig.rotated_text(self.x0 - 78, (self.y0 + self.y1) / 2, ylabel, angle=90, size=20, bold=True, color=(25, 25, 25))

    def mx(self, x):
        return self.x0 + ((x - self.xlim[0]) / (self.xlim[1] - self.xlim[0] + 1e-12)) * self.w

    def my(self, y):
        return self.y1 - ((y - self.ylim[0]) / (self.ylim[1] - self.ylim[0] + 1e-12)) * self.h

    def plot(self, x_arr, y_arr, color=(0, 0, 0), width=2.5, dashed=False):
        pts = []
        for x, y in zip(x_arr, y_arr):
            px = min(self.x1, max(self.x0, self.mx(x)))
            py = min(self.y1, max(self.y0, self.my(y)))
            pts.append((px, py))
        self.fig.line(pts, color=color, width=width, dashed=dashed)

    def fill_between(self, x_arr, y_low, y_high, fill_rgba=(220, 20, 60, 65)):
        top_pts = [(min(self.x1, max(self.x0, self.mx(x))), min(self.y1, max(self.y0, self.my(yh)))) for x, yh in zip(x_arr, y_high)]
        bot_pts = [(min(self.x1, max(self.x0, self.mx(x))), min(self.y1, max(self.y0, self.my(yl)))) for x, yl in zip(reversed(x_arr), reversed(y_low))]
        self.fig.polygon(top_pts + bot_pts, fill=fill_rgba)

    def scatter(self, x_arr, y_arr, colors, radius=6, outline=(20, 20, 20)):
        for i, (x, y) in enumerate(zip(x_arr, y_arr)):
            col = colors[i] if isinstance(colors, (list, tuple, np.ndarray)) and len(colors) == len(x_arr) and isinstance(colors[0], (tuple, list, np.ndarray)) else colors
            col = tuple(int(c) for c in col[:3])
            px, py = self.mx(x), self.my(y)
            if self.x0 <= px <= self.x1 and self.y0 <= py <= self.y1:
                self.fig.circle(px, py, radius, fill=col, outline=outline, width=1)

    def bar(self, x_center, width_data, height, y_bottom=0.0, fill=(65, 105, 225), outline=(25, 25, 25)):
        px0 = self.mx(x_center - width_data / 2.0)
        px1 = self.mx(x_center + width_data / 2.0)
        py_top = self.my(height)
        py_bot = self.my(y_bottom)
        if py_top > py_bot:
            py_top, py_bot = py_bot, py_top
        self.fig.rect(px0, py_top, px1, py_bot, fill=fill, outline=outline, width=1.5)

    def legend(self, items, loc="tr"):
        """items: list of (label, color_rgb, kind) where kind in ('line', 'dash', 'box', 'dot')."""
        if not items:
            return
        line_h = 30
        pad = 12
        max_len = max(len(lbl) for lbl, _, _ in items)
        box_w = max(210, max_len * 11 + 65)
        box_h = len(items) * line_h + 2 * pad
        if loc == "tr":
            lx0, ly0 = self.x1 - box_w - 14, self.y0 + 14
        elif loc == "tl":
            lx0, ly0 = self.x0 + 14, self.y0 + 14
        elif loc == "bl":
            lx0, ly0 = self.x0 + 14, self.y1 - box_h - 14
        else:  # br
            lx0, ly0 = self.x1 - box_w - 14, self.y1 - box_h - 14
        self.fig.rect(lx0, ly0, lx0 + box_w, ly0 + box_h, fill=(255, 255, 255, 232), outline=(140, 145, 155), width=1.5)
        for idx, (lbl, col, kind) in enumerate(items):
            cy = ly0 + pad + idx * line_h + line_h // 2
            if kind == "line":
                self.fig.line([(lx0 + 12, cy), (lx0 + 44, cy)], color=col, width=3)
            elif kind == "dash":
                self.fig.line([(lx0 + 12, cy), (lx0 + 44, cy)], color=col, width=3, dashed=True)
            elif kind == "dot":
                self.fig.circle(lx0 + 28, cy, 6, fill=col, outline=(20, 20, 20))
            else:
                self.fig.rect(lx0 + 14, cy - 8, lx0 + 42, cy + 8, fill=col, outline=(30, 30, 30), width=1)
            self.fig.text(lx0 + 52, cy, lbl, size=17, bold=False, color=(20, 20, 20), anchor="lm")
