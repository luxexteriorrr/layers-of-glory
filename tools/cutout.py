# cut an item out of a scan made with white paper behind it (the paper scans cool grey, uneven; books scan warm) -> transparent PNG
# usage: cutout.py in.png out.png [rotate_degrees_ccw]     env WARM = threshold, default 0.03
# shortcut: tells item from ground by warm vs cool only; a cool-coloured (blue, grey, pure white) item needs another rule
import os, sys, numpy as np, cv2
src, out = sys.argv[1], sys.argv[2]; T = float(os.environ.get('WARM', 0.03))
im = cv2.imread(src)
def find(im):
    a = cv2.GaussianBlur(im, (0, 0), 3).astype(np.float32)
    warm = ((a[..., 2] - a[..., 0]) / (a.mean(2) + 8) > T).astype(np.uint8)        # (R - B) / brightness
    if os.environ.get('SAT'): warm |= ((a.max(2) - a.min(2)) / (a.max(2) + 8) > float(os.environ['SAT'])).astype(np.uint8)   # SAT=0.12: also take strongly coloured parts (a blue cover on a near-white ground); leave off when the ground itself is coloured
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))      # drop specks and hairs
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((201, 201), np.uint8))   # bridges the dark gutter notch
    cs, _ = cv2.findContours(warm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    if os.environ.get('HULL'): c = cv2.convexHull(c)   # HULL=1: flat rectangular items whose white paper reaches the edge and reads as ground. shortcut: a dog-eared corner gets filled with ground; drop HULL for torn or irregular items
    m = np.zeros_like(warm); cv2.drawContours(m, [c], -1, 1, -1)   # largest blob, holes filled
    k = 451; m = cv2.morphologyEx(cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k]   # fills bites in the item's own outline up to ~19 mm wide (black gap beside the spine); padded so it can't stick to the scan edge
    m = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 20) > 0.5).astype(np.uint8)   # irons out square steps in the outline (dark board against dark gap); corners round by under 1 mm
    m = cv2.erode(m, np.ones((5, 5), np.uint8))                                     # 2px in: no ground-coloured fringe
    return m, c
m, c = find(im)
# straighten: tilt of the item's long edges, from straight lines fitted to its outline (corners left out)
ys, xs = np.where(m); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); P = c[:, 0, :]
def side(sel, along, across):      # slope of one edge, using the middle 70% of its length
    q = P[sel]; lo, hi = np.percentile(q[:, along], [15, 85]); q = q[(q[:, along] > lo) & (q[:, along] < hi)]
    return np.polyfit(q[:, along], q[:, across], 1)[0]
tol = 0.03 * max(x1 - x0, y1 - y0)
tilts = [np.degrees(np.arctan(side(np.abs(P[:, 0] - x0) < tol, 1, 0))), np.degrees(np.arctan(side(np.abs(P[:, 0] - x1) < tol, 1, 0))),
         -np.degrees(np.arctan(side(np.abs(P[:, 1] - y0) < tol, 0, 1))), -np.degrees(np.arctan(side(np.abs(P[:, 1] - y1) < tol, 0, 1)))]
ang = float(np.median(tilts))
if abs(ang) > 0.03:
    H0, W0 = im.shape[:2]; M = cv2.getRotationMatrix2D((W0 / 2, H0 / 2), -ang, 1)
    im = cv2.warpAffine(im, M, (W0, H0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); m, c = find(im)
print(f'straightened by {ang:.2f} deg (edges: ' + ', '.join(f'{t:.2f}' for t in tilts) + ')')
alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
F = float(os.environ.get('FEATHER', 0))   # FEATHER=px: the item's edge fades to the ground over this many pixels, inward only (24 px = 1 mm at 600 dpi)
if F: t = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / F, 0, 1); alpha = t * t * (3 - 2 * t)
ys, xs = np.where(m)
if os.environ.get('SHADOW'):   # SHADOW=1: opaque, ground pure white, the item in its true colour, its own cast shadow kept as neutral grey
    # after Kirill's Photoshop stack (white fill + scan lifted by Screen): here the lift is measured, not fixed, so an uneven ground also goes white
    H0, W0 = m.shape; band = int(0.03 * max(H0, W0))                             # the real shadow lives within ~3% of the long side of the item
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    k = 8; sm = cv2.resize(im, None, fx=1/k, fy=1/k, interpolation=cv2.INTER_AREA).astype(np.float32).min(2)
    far = cv2.resize((d > band).astype(np.float32), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA)
    if far.mean() < 0.01: far = cv2.resize((d > band / 3).astype(np.float32), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA)   # hardly any ground left: take it closer in
    sg = 2.0 * band / k                                                          # ground brightness away from the item, spread smoothly under item and shadow
    field = cv2.GaussianBlur(sm * far, (0, 0), sg) / np.maximum(cv2.GaussianBlur(far, (0, 0), sg), 1e-3)
    field = np.where(cv2.GaussianBlur(far, (0, 0), sg) > 2e-3, field, np.percentile(sm[far > 0.5], 75) if (far > 0.5).any() else 255)
    field = cv2.resize(field, (W0, H0), interpolation=cv2.INTER_CUBIC)
    shade = im.astype(np.float32).min(2) / np.maximum(field, 1)                  # 1 = same as the ground further out
    HI = float(os.environ.get('HI', 0.93)); G = float(os.environ.get('GAMMA', 1.0))
    shade = np.clip(shade / HI, 0, 1) ** G                                       # HI: anything this close to the ground's brightness is white (kills haze); GAMMA < 1 lightens the shadow
    shade = np.maximum(shade, float(os.environ.get('FLOOR', 0.62)))               # FLOOR: the shadow never goes darker than this, so a badly lit ground can't make a black halo
    shade = 1 - (1 - shade) * np.clip(1.6 - d / band, 0, 1)                      # fades to pure white by 1.6 bands out
    edge = np.minimum.reduce([np.arange(W0)[None, :] + 0 * d, (W0 - 1 - np.arange(W0))[None, :] + 0 * d, np.arange(H0)[:, None] + 0 * d, (H0 - 1 - np.arange(H0))[:, None] + 0 * d])
    shade = 1 - (1 - shade) * np.clip(edge / (band / 2), 0, 1)                   # and to white at the scan's own edges, so the shadow is never cut hard
    shade = cv2.GaussianBlur(shade.astype(np.float32), (0, 0), 9)
    if os.environ.get('SHADOW') == 'soft':   # SHADOW=soft: a drawn shadow from the item's outline (same on every scan), for scans whose ground is too uneven to hold a real one
        L = max(H0, W0); mf = m.astype(np.float32)
        def cast(sig, off): return cv2.GaussianBlur(cv2.warpAffine(mf, np.float32([[1, 0, off], [0, 1, off]]), (W0, H0)), (0, 0), sig)
        shade = 1 - np.clip(0.30 * cast(0.004 * L, 0.002 * L) + 0.22 * cast(0.016 * L, 0.006 * L), 0, 1)   # a tight contact shadow plus a wide soft one, falling down and to the right
    res = np.clip(im * alpha[..., None] + shade[..., None] * 255 * (1 - alpha[..., None]) + 0.5, 0, 255).astype(np.uint8)
    pad = int(1.7 * band)
    frame = lambda x, v: cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=v)[ys.min():ys.max() + 2 * pad, xs.min():xs.max() + 2 * pad]
    res = frame(res, (255, 255, 255))
    if os.environ.get('LAYERS'):   # LAYERS=1: also write the two parts as layers for Photoshop: <out>_shadow.png (grey on white) and <out>_item.png (transparent)
        rot = int(sys.argv[3]) // 90 if len(sys.argv) > 3 else 0
        sh = frame(np.clip(shade * 255 + 0.5, 0, 255).astype(np.uint8), 255)
        itm = frame(np.dstack([im, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)]), (0, 0, 0, 0))
        cv2.imwrite(out[:-4] + '_shadow.png', np.rot90(sh, rot).copy()); cv2.imwrite(out[:-4] + '_item.png', np.rot90(itm, rot).copy())
    g = shade[m == 0]; print(f'ground before: {np.percentile(sm[far > 0.5], [5, 50, 95]).round() if (far > 0.5).any() else "none far"}; after: pure white {np.mean(g > 0.995):.0%} of ground, darkest shadow {g.min():.2f}')
else:
    res = np.dstack([im, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
if len(sys.argv) > 3 and int(sys.argv[3]): res = np.rot90(res, int(sys.argv[3]) // 90).copy()
cv2.imwrite(out, res, [cv2.IMWRITE_PNG_COMPRESSION, 6])
H, W = m.shape; fill = m.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
assert 0.15 < m.mean() < 0.97 and fill > 0.9, f'mask looks wrong: {m.mean():.0%} of scan, {fill:.0%} of its box'
print(f'{out}: {res.shape[1]}x{res.shape[0]} px = {res.shape[1]/600*25.4:.0f} x {res.shape[0]/600*25.4:.0f} mm, item {m.mean():.0%} of scan, fills {fill:.1%} of its box, touches scan edge: '
      + (' '.join(n for n, v in (('left', xs.min() == 0), ('right', xs.max() == W - 1), ('top', ys.min() == 0), ('bottom', ys.max() == H - 1)) if v) or 'no'))
