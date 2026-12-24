"""Gentle restoration for old scanned prints: fix color fade, lift contrast, remove grain, enlarge, sharpen.
Nothing is invented: no AI face 'enhancement', just cleanup of what's in the scan."""
import sys, cv2, numpy as np
from PIL import Image, ImageOps

def restore(path, out, long_side=1600, cast=0.5):
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    # 1. color fade: neutralize the overall cast (gray-world in Lab, partial so it doesn't go cold)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in (1, 2): lab[..., c] -= (lab[..., c].mean() - 128) * cast
    img = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    # 2. contrast: per-channel levels stretch with 0.5% clipping
    lo = np.percentile(img, 0.4, axis=(0, 1)); hi = np.full(3, 255.0)
    lut = np.stack([np.clip((np.arange(256) - lo[c]) * 255.0 / max(1, hi[c] - lo[c]), 0, 255) for c in range(3)], 1).astype(np.uint8)
    img = np.dstack([cv2.LUT(img[..., c], lut[:, c]) for c in range(3)])
    # 3. grain / scan noise (stronger on small scans, which get enlarged)
    small = max(img.shape[:2]) < 1000
    img = cv2.fastNlMeansDenoisingColored(img, None, 7 if small else 4, 7 if small else 4, 7, 21)
    # 4. enlarge to working size
    s = long_side / max(img.shape[:2])
    if s > 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    # 5. local contrast + gentle sharpening
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = cv2.addWeighted(img, 1.45, blur, -0.45, 0)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 94])

if __name__ == '__main__':
    restore(sys.argv[1], sys.argv[2], cast=float(sys.argv[3]) if len(sys.argv) > 3 else 0.5)
