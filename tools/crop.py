# crop a flatbed scan off its black backing: deskew from the left edge, trim, save master jpg; print size in mm (300 dpi)
import sys, numpy as np
from PIL import Image
src, out, rot = sys.argv[1], sys.argv[2], int(sys.argv[3])
im = Image.open(src).convert('RGB')
if rot: im = im.rotate(rot, expand=True)

import os
THR = int(os.environ.get("THR", 70))
BG = os.environ.get("BG")
def mask(im):
    g = np.asarray(im).max(2).astype(int)
    return np.abs(g - int(BG)) > 12 if BG else g > THR

def edges(m, frac=0.5):
    rows = np.where(m.mean(1) > frac * m.mean(1).max())[0]
    cols = np.where(m.mean(0) > frac * m.mean(0).max())[0]
    return rows[0], rows[-1], cols[0], cols[-1]

m = mask(im); t, b, l, r = edges(m)
# skew: first lit column per row along the middle 80% of the height
ys = np.arange(t + (b - t) // 10, b - (b - t) // 10, 20)
xs = np.array([np.argmax(m[y, max(l - 40, 0):]) + max(l - 40, 0) for y in ys])
ang = np.degrees(np.arctan(np.polyfit(ys, xs, 1)[0]))
if abs(ang) > 0.05: im = im.rotate(-ang, resample=Image.BICUBIC, expand=True, fillcolor=(int(BG),)*3 if BG else (0, 0, 0))
m = mask(im); t, b, l, r = edges(m)
inset = 3  # px: drop the dark shadow line at the very edge
im = im.crop((l + inset, t + inset, r - inset + 1, b - inset + 1))
if len(sys.argv) > 4:  # clean: trim each side until its row/column median reaches 96% of the paper's brightness
    g = np.asarray(im.convert('L')).astype(float); H, W = g.shape
    ref = np.median(g[H//4:3*H//4, W//4:3*W//4]); lim = 0.96 * ref; band = slice(H//10, H - H//10)
    def cut(lines):
        for i, ln in enumerate(lines):
            if np.median(ln) >= lim: return i + 2  # 2px past the last dark line
        return 0
    L = cut(g[band, :80].T); R = cut(g[band, :-81:-1].T)
    T = cut(g[:80, W//10:W - W//10]); B = cut(g[:-81:-1, W//10:W - W//10])
    im = im.crop((L, T, W - R, H - B)); print('trimmed', L, R, T, B)
im.save(out, quality=95)
print(f'{out}: skew {ang:.2f}°, {im.width}×{im.height}px = {im.width/300*25.4:.1f} × {im.height/300*25.4:.1f} mm')
