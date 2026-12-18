# crop a straightened spread (from cutout.py) to its page block: the open pages only, no boards, no stacked page edges
# usage: pages.py in.png out.png
import sys, numpy as np, cv2
im = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED); rgb = im[..., :3]
g = cv2.GaussianBlur(rgb, (0, 0), 2).min(2).astype(np.float32)          # darkest channel: boards and gaps read dark, paper light
if im.shape[2] == 4: g[im[..., 3] < 250] = 0
H, W = g.shape; ref = np.median(g[H//3:2*H//3, W//8:7*W//8]); light = g > 0.8 * ref
def run(profile, n):               # first and last line that is at least 60% paper (boards are 0%; a heavy rule or the gutter must not stop it)
    ok = np.where(profile > 0.6)[0]; return ok[0], ok[-1] + 1
t, b = run(light[:, W//8:7*W//8].mean(1), H); l, r = run(light[t:b].mean(1 - 1), W)
# stacked page edges at the sides are paper-coloured but striped: step in while a column is much rougher than the open page
band = g[t + (b - t)//6: b - (b - t)//6]; rough = np.abs(np.diff(band, axis=1)).mean(0); calm = np.median(rough[l + (r - l)//4: r - (r - l)//4])
sm = np.convolve(rough, np.ones(25) / 25, 'same')
while l < r - 100 and sm[l + 12] > 2.2 * calm: l += 4
while r > l + 100 and sm[r - 13] > 2.2 * calm: r -= 4
ins = 6; out = rgb[t + ins:b - ins, l + ins:r - ins]
cv2.imwrite(sys.argv[2], out, [cv2.IMWRITE_PNG_COMPRESSION, 6])
assert out.shape[0] > 0.7 * H and out.shape[1] > 0.7 * W, 'crop looks too small'
print(f'{sys.argv[2]}: {out.shape[1]}x{out.shape[0]} px = {out.shape[1]/600*25.4:.0f} x {out.shape[0]/600*25.4:.0f} mm, cut left {l} right {W - r} top {t} bottom {H - b}')
