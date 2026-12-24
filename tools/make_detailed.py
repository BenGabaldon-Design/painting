"""Photo -> high-detail color-by-number page (Happy Color 'detailed' style).

Superpixel segmentation (Felzenszwalb) follows edges; superpixel colors are quantized
into a large palette; touching superpixels with the same palette color are merged.
Usage: python make_detailed.py photo.jpg outdir [--colors 140] [--scale 60] [--min-size 120]
"""
import argparse, json, os
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.segmentation import felzenszwalb
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("photo"); ap.add_argument("out")
ap.add_argument("--colors", type=int, default=140)
ap.add_argument("--scale", type=float, default=60)
ap.add_argument("--min-size", type=int, default=120)   # px at working res
ap.add_argument("--min-radius", type=float, default=4)  # thinnest allowed region (inscribed radius, px)
ap.add_argument("--width", type=int, default=1200)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

img = cv2.imread(a.photo)
s = a.width / img.shape[1]
img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
H, W = img.shape[:2]
sm = cv2.bilateralFilter(cv2.bilateralFilter(cv2.medianBlur(img, 5), 9, 30, 7), 9, 30, 7)

# 1. superpixels
seg = felzenszwalb(cv2.cvtColor(sm, cv2.COLOR_BGR2RGB), scale=a.scale, sigma=0.6, min_size=a.min_size)

# 2. palette: area-weighted k-means over superpixel mean colors (Lab)
lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
n = seg.max() + 1
cnt = np.bincount(seg.ravel(), minlength=n).astype(np.float64)
mean = np.stack([np.bincount(seg.ravel(), lab[:, k], n) for k in range(3)], 1) / cnt[:, None]
reps = np.repeat(mean, np.maximum(1, (cnt / 40).astype(int)), 0).astype(np.float32)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
_, _, centers = cv2.kmeans(reps, a.colors, None, crit, 3, cv2.KMEANS_PP_CENTERS)
d = ((mean[:, None, :] - centers[None].astype(np.float64)) ** 2).sum(-1)
spcol = d.argmin(1)

# 3. merge touching superpixels that share a palette color -> final regions
cmap = spcol[seg]
reg = np.zeros((H, W), np.int32); rcol = []
for c in np.unique(spcol):
    k, cc = cv2.connectedComponents((cmap == c).astype(np.uint8), connectivity=4)
    reg[cc > 0] = cc[cc > 0] + len(rcol) - 1; rcol += [c] * (k - 1)
rcol = np.array(rcol)

# 3b. merge slivers into the closest-colored neighbour, smallest first
cl = centers.astype(np.float64)
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
def relabel():
    global reg, rcol
    cm = rcol[reg]; nreg = np.zeros_like(reg); nc_ = []
    for c in np.unique(cm):
        k, cc = cv2.connectedComponents((cm == c).astype(np.uint8), connectivity=4)
        nreg[cc > 0] = cc[cc > 0] + len(nc_) - 1; nc_ += [c] * (k - 1)
    reg, rcol = nreg, np.array(nc_)
def merge_pass():
    changed = 0
    areas = np.bincount(reg.ravel()); objs = ndi.find_objects(reg + 1); alive = np.ones(len(rcol), bool)
    for rid in np.argsort(areas):
        if not alive[rid] or objs[rid] is None: continue
        sl = objs[rid]
        y0, y1 = max(sl[0].start-1, 0), min(sl[0].stop+1, H); x0, x1 = max(sl[1].start-1, 0), min(sl[1].stop+1, W)
        sub = reg[y0:y1, x0:x1]; m = sub == rid
        if not m.any(): continue
        if cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 3).max() >= a.min_radius: continue
        ring = cv2.dilate(m.astype(np.uint8), CROSS).astype(bool) & ~m
        nbs, nc = np.unique(sub[ring], return_counts=True)
        if not len(nbs): continue
        tgt = nbs[(np.linalg.norm(cl[rcol[nbs]] - cl[rcol[rid]], axis=1) - 0.3 * nc).argmin()]
        sub[m] = tgt; alive[rid] = False; changed += 1
        t = objs[tgt]
        objs[tgt] = (slice(min(t[0].start, sl[0].start), max(t[0].stop, sl[0].stop)), slice(min(t[1].start, sl[1].start), max(t[1].stop, sl[1].stop)))
    relabel(); return changed
for _ in range(12):
    if merge_pass() == 0: break

# 3c. smooth outlines: each pixel goes to the region with the highest blurred membership
def smooth_labels(sigma=2.0):
    global reg
    best = np.zeros((H, W), np.float32); out = reg.copy(); pad = int(sigma * 3) + 1
    areas = np.bincount(reg.ravel()); objs = ndi.find_objects(reg + 1)
    for rid in np.argsort(-areas):
        sl = objs[rid]
        if sl is None: continue
        y0, y1 = max(sl[0].start-pad, 0), min(sl[0].stop+pad, H); x0, x1 = max(sl[1].start-pad, 0), min(sl[1].stop+pad, W)
        b = cv2.GaussianBlur((reg[y0:y1, x0:x1] == rid).astype(np.float32), (0, 0), sigma)
        win = b > best[y0:y1, x0:x1]; best[y0:y1, x0:x1][win] = b[win]; out[y0:y1, x0:x1][win] = rid
    reg = out
smooth_labels()
for _ in range(6):
    if merge_pass() == 0: break

# 4. palette RGB (slight lift so darks stay distinguishable), ordered dark -> light, numbered 1..N
used = np.unique(rcol)
cen = centers[used].reshape(1, -1, 3).astype(np.uint8)
rgb = cv2.cvtColor(cen, cv2.COLOR_LAB2RGB)[0].astype(np.float32)
hsv = cv2.cvtColor(rgb.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255); hsv[..., 2] = 255 * (hsv[..., 2] / 255) ** 0.9
rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)[0]
order = np.argsort(cen[0, :, 0])  # by L
num_of = {int(used[i]): r + 1 for r, i in enumerate(order)}
palette = [[int(v) for v in rgb[i]] for i in order]
region_num = [num_of[int(c)] for c in rcol]

# 5. outputs
edges = np.zeros((H, W), bool)
edges[:, 1:] |= reg[:, 1:] != reg[:, :-1]; edges[1:, :] |= reg[1:, :] != reg[:-1, :]
lines = np.zeros((H, W, 4), np.uint8); lines[..., :3] = (120, 120, 130)
lines[..., 3] = np.clip(cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 0.6) * 255 * 1.6, 0, 255).astype(np.uint8)
Image.fromarray(lines).save(f"{a.out}/lines.png", optimize=True)
colored = np.array(palette, np.uint8)[np.array(region_num)[reg] - 1]
Image.fromarray(colored).save(f"{a.out}/colored.png")
pos = []
for rid, sl in enumerate(ndi.find_objects(reg + 1)):
    m = (reg[sl] == rid).astype(np.uint8)
    dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    yy, xx = np.unravel_index(dt.argmax(), dt.shape)
    pos.append([int(xx + sl[1].start), int(yy + sl[0].start), round(float(np.clip(dt.max() * 1.1, 3, 34)), 1)])
e = np.zeros((H, W, 3), np.uint8); e[..., 0] = reg % 256; e[..., 1] = reg // 256
Image.fromarray(e).save(f"{a.out}/labels.png")
json.dump({"w": W, "h": H, "palette": palette, "regionNum": region_num, "labelPos": pos}, open(f"{a.out}/data.json", "w"))
r = np.array([p[2] for p in pos])
print("colors", len(palette), "regions", len(region_num), "label size px: median", np.median(r), "small(<6)", int((r < 6).sum()))
