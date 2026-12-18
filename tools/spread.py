"""Join two scans of one spread (item too wide for the glass) with a seam on the fold: each page comes wholly from one scan.
Alignment is the Zerko stitcher's (SIFT + rigid fit, tries the second scan both ways up).
  spread.py RIGHT.png LEFT.png out.png     RIGHT = the scan that holds the right-hand page whole and upright"""
import sys, os, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../Zerko/scans/_tools')); import stitch
pa, pb, out = sys.argv[1:4]; A, B = stitch.load(pa), stitch.load(pb)
n, rot, M = stitch.best_fit(A, B); assert M is not None and n >= 40, f'no fit ({n} matches)'
Bo = B if rot == 0 else np.ascontiguousarray(B[::-1, ::-1]); M = M.copy(); M[:, 2] *= stitch.S
hA, wA = A.shape[:2]; hB, wB = Bo.shape[:2]
cB = (M[:, :2] @ np.float32([[0, 0], [wB, 0], [wB, hB], [0, hB]]).T).T + M[:, 2]
allc = np.vstack([cB, [[0, 0], [wA, 0], [wA, hA], [0, hA]]])
x0, y0 = np.floor(allc.min(0)).astype(int); x1, y1 = np.ceil(allc.max(0)).astype(int); W, H = x1 - x0, y1 - y0
T = np.float64([[1, 0, -x0], [0, 1, -y0]]); MB = M.copy(); MB[:, 2] += [-x0, -y0]
ground = np.median(A[:200, :200].reshape(-1, 3), 0)                      # canvas corners neither scan covers get the scan's own ground
wa = cv2.warpAffine(A, T, (W, H), flags=cv2.INTER_NEAREST, borderValue=ground.tolist())
wb = cv2.warpAffine(Bo, MB, (W, H), flags=cv2.INTER_CUBIC, borderValue=ground.tolist())
va = cv2.warpAffine(np.ones((hA, wA), np.uint8), T, (W, H)); vb = cv2.warpAffine(np.ones((hB, wB), np.uint8), MB, (W, H))
both = (va & vb).astype(bool); cols = np.where(both.mean(0) > 0.5)[0]; assert len(cols) > 200, 'scans barely overlap'
# the fold: the thin vertical line (thread, staples, crease) that stands out most from its neighbours inside the overlap
def thin(w):   # how much each column differs from BOTH its neighbours 15 px away: a thin line, not the edge of a printed bar
    g = cv2.cvtColor(w, cv2.COLOR_RGB2GRAY).astype(np.float32)[H // 5: 4 * H // 5, cols.min():cols.max() + 1]
    return np.minimum(np.abs(g - np.roll(g, 15, 1)), np.abs(g - np.roll(g, -15, 1))).mean(0)
line = np.minimum(thin(wa), thin(wb)); line[:30] = line[-30:] = 0        # the fold shows in both scans; a mark only one scan has (glass edge, dust) is ruled out
if os.environ.get('FOLD'):   # FOLD=x: roughly where the fold is, in pixels of the stitched picture, for pages with a printed hairline that beats the fold; the nearest thin line within 80 px is taken
    f = int(os.environ['FOLD']) - cols.min(); line[:max(f - 80, 0)] = 0; line[f + 80:] = 0
fold = cols.min() + int(cv2.GaussianBlur(line[None], (0, 0), 3)[0].argmax())
ov = both & (np.abs(np.arange(W)[None, :] - fold) < 300)                 # same print seen by both scans, around the fold
gain = np.median(wa[ov].reshape(-1, 3).astype(np.float32), 0) / np.median(wb[ov].reshape(-1, 3).astype(np.float32), 0)
wb = (wb.astype(np.float32) * gain).clip(0, 255).astype(np.uint8); wb[vb == 0] = ground   # the two scans' exposures differ (lid open); the left one is matched to the right on the print both see
diff = np.abs(wa[ov].astype(np.float32) - wb[ov].astype(np.float32)).mean()
t = np.clip((np.arange(W)[None, :] - fold) / 24 + 0.5, 0, 1).astype(np.float32).repeat(H, 0)   # 0 = left scan, 1 = right scan, 24 px feather
t = np.where(va == 0, 0, np.where(vb == 0, 1, t))[..., None]
res = (wa.astype(np.float32) * t + wb.astype(np.float32) * (1 - t)).clip(0, 255).astype(np.uint8)
cv2.imwrite(out, cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
print(f'{out}: {W}x{H} px, {n} matches, second scan turned {rot}, fold at x={fold}, overlap {len(cols)} px wide, '
      f'left scan brightened by {[round(float(x), 3) for x in gain]}, mean difference at the fold after that {diff:.1f}/255')
