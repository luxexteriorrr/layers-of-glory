# trim rims: per side, drop outer lines whose median colour differs from the line 40px inside by more than tol
import sys, numpy as np
from PIL import Image
def edgetrim(im, tol=20, maxd=60):
    a = np.asarray(im.convert('RGB')).astype(int)
    def depth(lines):  # lines: sequence of 1-D colour arrays from the edge inward
        ref = np.median(lines[40], axis=0)
        for i in range(maxd):
            if np.abs(np.median(lines[i], axis=0) - ref).max() <= tol: return i + 1 if i else 0
        return maxd
    H, W = a.shape[:2]; band = slice(H // 10, H - H // 10); bandw = slice(W // 10, W - W // 10)
    L = depth([a[band, i] for i in range(100)]); R = depth([a[band, W - 1 - i] for i in range(100)])
    T = depth([a[i, bandw] for i in range(100)]); B = depth([a[H - 1 - i, bandw] for i in range(100)])
    return im.crop((L, T, W - R, H - B)), (L, R, T, B)
if __name__ == '__main__':
    im, t = edgetrim(Image.open(sys.argv[1])); im.save(sys.argv[2], quality=95)
    print(sys.argv[2], 'trim', t, f'{im.width/300*25.4:.1f} × {im.height/300*25.4:.1f} mm')
