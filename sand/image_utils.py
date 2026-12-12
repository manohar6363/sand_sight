"""
image_utils.py  —  SandSight CV pipeline
────────────────────────────────────────
Pipeline
  Raw image
    → Quality validation
    → ROI crop  (remove ruler / labels / borders)
    → Glare suppression + CLAHE
    → Multi-method segmentation  (Otsu + adaptive + LAB/HSV colour)
    → Morphological cleanup
    → Watershed separation of touching particles
    → Contour detection + size filtering
    → ECD = sqrt(4A/π)  [projected 2D area, pixels]
    → Pixel → mm  via calibration factor
    → D10 / D50 / D90  (percentile interpolation)

Scientific note
  ECD is a 2D projected measurement, NOT the true 3D grain diameter.
  Validate against lab sieve data before regulatory use.
"""

import io, math, base64
import numpy as np
from typing import Tuple, Dict, List, Optional

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


# ── Constants ────────────────────────────────────────────────────────────────
BLUR_THRESHOLD  = 40.0
BRIGHTNESS_MIN  = 20.0
BRIGHTNESS_MAX  = 235.0
CLAHE_CLIP      = 2.5
CLAHE_TILE      = (8, 8)
MIN_PARTICLE_PX = 15       # minimum valid contour area (px²)
MAX_PARTICLE_PX = 80_000   # maximum (whole-image blobs)

# Default ROI margins as fraction of image dimensions
# (top, bottom, left, right) — fraction of H or W to EXCLUDE
DEFAULT_ROI_MARGINS = (0.05, 0.12, 0.03, 0.03)


# ─────────────────────────────────────────────────────────────────────────────
#  DECODE / ENCODE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _decode(image_bytes: bytes) -> Optional[np.ndarray]:
    """bytes → uint8 RGB ndarray"""
    if CV2_AVAILABLE:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if PIL_AVAILABLE:
        try:
            return np.array(Image.open(io.BytesIO(image_bytes)).convert('RGB'))
        except Exception:
            return None
    return None


def _to_grey(rgb: np.ndarray) -> np.ndarray:
    if CV2_AVAILABLE:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (0.299*rgb[...,0]+0.587*rgb[...,1]+0.114*rgb[...,2]).astype(np.uint8)


def _b64(arr_rgb: np.ndarray, fmt='.jpg', quality=88) -> str:
    if not CV2_AVAILABLE or arr_rgb is None:
        return ''
    bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if fmt == '.jpg' else []
    ok, buf = cv2.imencode(fmt, bgr, params)
    if not ok:
        return ''
    mime = 'image/png' if fmt == '.png' else 'image/jpeg'
    return f'data:{mime};base64,{base64.b64encode(buf.tobytes()).decode()}'


# ─────────────────────────────────────────────────────────────────────────────
#  QUALITY VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate_image(image_bytes: bytes) -> Tuple[bool, list]:
    issues = []
    if len(image_bytes) < 5_000:
        issues.append("File too small (<5 KB) — may be blank or corrupt")
        return False, issues
    img = _decode(image_bytes)
    if img is None:
        issues.append("Cannot decode image — unsupported format or corrupt file")
        return False, issues
    h, w = img.shape[:2]
    if h < 100 or w < 100:
        issues.append(f"Resolution too low ({w}×{h}) — need at least 100×100 px")
    grey = _to_grey(img)
    if CV2_AVAILABLE:
        blur = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        if blur < BLUR_THRESHOLD:
            issues.append(f"Image may be blurry (sharpness={blur:.0f})")
    mean_b = float(grey.mean())
    if mean_b < BRIGHTNESS_MIN:
        issues.append(f"Image very dark (mean={mean_b:.0f})")
    if mean_b > BRIGHTNESS_MAX:
        issues.append(f"Image over-exposed (mean={mean_b:.0f})")
    return len(issues) == 0, issues


# ─────────────────────────────────────────────────────────────────────────────
#  ROI  —  crop out ruler / labels / borders
# ─────────────────────────────────────────────────────────────────────────────
def apply_roi(img: np.ndarray,
              roi_rect: Optional[Tuple[int,int,int,int]] = None,
              margins: Tuple[float,float,float,float] = DEFAULT_ROI_MARGINS
              ) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    """
    Crop the image to the sand region.

    Parameters
    ──────────
    roi_rect : (x, y, w, h) in pixels — explicit crop rectangle, takes priority
    margins  : (top, bottom, left, right) fractions to trim when roi_rect is None

    Returns
    ───────
    cropped image (RGB), actual (x, y, w, h) used
    """
    H, W = img.shape[:2]
    if roi_rect is not None:
        x, y, rw, rh = roi_rect
        x  = max(0, min(x,  W-1))
        y  = max(0, min(y,  H-1))
        rw = max(1, min(rw, W-x))
        rh = max(1, min(rh, H-y))
        return img[y:y+rh, x:x+rw].copy(), (x, y, rw, rh)

    # Margin-based auto crop
    mt, mb, ml, mr = margins
    y1 = int(H * mt)
    y2 = int(H * (1 - mb))
    x1 = int(W * ml)
    x2 = int(W * (1 - mr))
    y1, y2 = max(0,y1), min(H,y2)
    x1, x2 = max(0,x1), min(W,x2)
    return img[y1:y2, x1:x2].copy(), (x1, y1, x2-x1, y2-y1)


def draw_roi_on_image(img: np.ndarray,
                      roi: Tuple[int,int,int,int]) -> np.ndarray:
    """Draw the ROI rectangle on a copy of img for display."""
    out = img.copy()
    if CV2_AVAILABLE:
        x, y, w, h = roi
        cv2.rectangle(out, (x, y), (x+w, y+h), (46, 196, 182), 3)
        cv2.putText(out, "Sand ROI", (x+6, y+26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (46, 196, 182), 2)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def _suppress_glare(img: np.ndarray) -> np.ndarray:
    if not CV2_AVAILABLE:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2], 0, 230)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _clahe(img: np.ndarray) -> np.ndarray:
    if not CV2_AVAILABLE:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)


# ─────────────────────────────────────────────────────────────────────────────
#  SEGMENTATION  —  multi-method, picks best result
# ─────────────────────────────────────────────────────────────────────────────
def _morph_clean(mask: np.ndarray,
                 open_sz: int = 3,
                 close_sz: int = 5,
                 open_iter: int = 1,
                 close_iter: int = 2) -> np.ndarray:
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_sz,  open_sz))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ko, iterations=open_iter)
    m = cv2.morphologyEx(m,    cv2.MORPH_CLOSE, kc, iterations=close_iter)
    return m


def _count_valid(mask: np.ndarray) -> int:
    if not CV2_AVAILABLE:
        return 0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for c in cnts
               if MIN_PARTICLE_PX <= cv2.contourArea(c) <= MAX_PARTICLE_PX)


def _try_grey_otsu(grey_blur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (mask_inv, mask_norm) — both morphologically cleaned."""
    _, raw_inv  = cv2.threshold(grey_blur, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, raw_norm = cv2.threshold(grey_blur, 0, 255,
                                cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
    return _morph_clean(raw_inv), _morph_clean(raw_norm)


def _try_adaptive(grey_blur: np.ndarray, block: int = 35, C: int = 6) -> np.ndarray:
    """Adaptive threshold — good for uneven illumination."""
    raw = cv2.adaptiveThreshold(grey_blur, 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, C)
    return _morph_clean(raw, open_iter=1, close_iter=1)


def _try_lab_darkening(img_rgb: np.ndarray) -> np.ndarray:
    """
    Segment dark (low-L*) particles on a bright background.
    Typical real sand photo: grains are darker than white paper.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    # Threshold: pixels with L < (mean - 0.3*std) are 'dark' → particles
    mean_L = L.mean()
    std_L  = L.std()
    thresh = max(10, mean_L - 0.35 * std_L)
    raw = (L < thresh).astype(np.uint8) * 255
    return _morph_clean(raw, open_iter=1, close_iter=2)


def _try_lab_bright(img_rgb: np.ndarray) -> np.ndarray:
    """
    Segment bright (high-L*) particles on a dark background.
    Typical dark-tray setup: grains are lighter than tray.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    mean_L = L.mean()
    std_L  = L.std()
    thresh = min(245, mean_L + 0.35 * std_L)
    raw = (L > thresh).astype(np.uint8) * 255
    return _morph_clean(raw, open_iter=1, close_iter=2)


def _try_multi_otsu(grey_blur: np.ndarray) -> np.ndarray:
    """
    Try several fixed Otsu-like thresholds and pick best.
    Useful when global Otsu picks the wrong mode.
    """
    best_mask, best_n = None, 0
    for lo, hi in [(0, 120), (60, 180), (100, 220), (0, 255)]:
        clipped = np.clip(grey_blur, lo, hi)
        clipped = ((clipped - lo) / max(1, hi - lo) * 255).astype(np.uint8)
        _, raw = cv2.threshold(clipped, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        m = _morph_clean(raw, open_iter=1, close_iter=1)
        n = _count_valid(m)
        if n > best_n:
            best_n, best_mask = n, m
    return best_mask if best_mask is not None else np.zeros_like(grey_blur)


def segment(img_rgb: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    Run all segmentation methods on the (already-ROI-cropped) image.
    Returns (best_mask, method_name_used).

    Tries (in order, keeps best valid-particle count):
      1. Greyscale Otsu INV   (dark grains on light background)
      2. Greyscale Otsu NORM  (light grains on dark background)
      3. LAB dark-particle    (robust to colour variation)
      4. LAB bright-particle  (dark tray)
      5. Adaptive threshold   (uneven illumination fallback)
      6. Multi-range Otsu     (last resort)
    """
    if not CV2_AVAILABLE:
        grey = _to_grey(img_rgb)
        mean = grey.mean()
        return ((grey < mean).astype(np.uint8)*255), 'numpy_fallback'

    grey     = _to_grey(img_rgb)
    blurred  = cv2.GaussianBlur(grey, (5, 5), 0)

    candidates = {}

    # 1 & 2: Otsu both directions
    m_inv, m_norm = _try_grey_otsu(blurred)
    candidates['otsu_inv']  = m_inv
    candidates['otsu_norm'] = m_norm

    # 3 & 4: LAB
    candidates['lab_dark']   = _try_lab_darkening(img_rgb)
    candidates['lab_bright'] = _try_lab_bright(img_rgb)

    # 5: Adaptive
    candidates['adaptive'] = _try_adaptive(blurred)

    # 6: Multi-range Otsu
    candidates['multi_otsu'] = _try_multi_otsu(blurred)

    # Score each
    scores = {name: _count_valid(mask) for name, mask in candidates.items()}
    best_name = max(scores, key=scores.get)
    best_n    = scores[best_name]

    if best_n == 0:
        # Absolute last resort: return the raw Otsu INV without morphology
        _, raw = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return raw, 'raw_otsu_inv (fallback)'

    return candidates[best_name], best_name


# ─────────────────────────────────────────────────────────────────────────────
#  WATERSHED  —  separate touching particles
# ─────────────────────────────────────────────────────────────────────────────
def _watershed_separate(mask: np.ndarray, img_rgb: np.ndarray) -> np.ndarray:
    if not CV2_AVAILABLE:
        return mask
    try:
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        if dist.max() == 0:
            return mask
        _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        sure_bg = cv2.dilate(mask, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers += 1
        markers[unknown == 255] = 0
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        markers = cv2.watershed(img_bgr, markers)
        refined = np.zeros_like(mask)
        refined[markers > 1] = 255
        # Fall back to original mask if watershed destroys everything
        if _count_valid(refined) < _count_valid(mask) // 2:
            return mask
        return refined
    except Exception:
        return mask


# ─────────────────────────────────────────────────────────────────────────────
#  PARTICLE MEASUREMENT
# ─────────────────────────────────────────────────────────────────────────────
def _measure_particles(mask: np.ndarray) -> List[float]:
    """
    Find contours, filter by area, compute ECD (pixels) for each.
    ECD = sqrt(4 * A / pi)
    """
    if not CV2_AVAILABLE:
        return []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ecds = []
    for c in cnts:
        area = cv2.contourArea(c)
        if MIN_PARTICLE_PX <= area <= MAX_PARTICLE_PX:
            ecds.append(math.sqrt(4.0 * area / math.pi))
    return ecds


# ─────────────────────────────────────────────────────────────────────────────
#  D10 / D50 / D90
# ─────────────────────────────────────────────────────────────────────────────
def _percentiles(sizes_mm: List[float]) -> Tuple[float, float, float]:
    arr = np.array(sizes_mm)
    return (float(np.percentile(arr, 10,  method='linear')),
            float(np.percentile(arr, 50,  method='linear')),
            float(np.percentile(arr, 90,  method='linear')))


# ─────────────────────────────────────────────────────────────────────────────
#  VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    out[mask == 255] = [46, 196, 182]
    out[mask == 0]   = [20, 28,  45]
    return out


def _draw_contours(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not CV2_AVAILABLE:
        return img_rgb
    out = img_rgb.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in cnts if MIN_PARTICLE_PX <= cv2.contourArea(c) <= MAX_PARTICLE_PX]
    cv2.drawContours(out, valid, -1, (0, 220, 80), 1)
    # Label count
    cv2.putText(out, f"n={len(valid)}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2)
    return out


def _distribution_chart(sizes_mm: List[float]) -> str:
    if not MPL_AVAILABLE or len(sizes_mm) < 3:
        return ''
    arr = np.array(sorted(sizes_mm))
    d10, d50, d90 = _percentiles(list(arr))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor='#0f1520')
    fig.subplots_adjust(wspace=0.35)
    tc, gc = '#8899bb', '#1e2940'

    # Histogram
    n_bins = max(10, min(50, len(arr)//4))
    ax1.hist(arr, bins=n_bins, color='#2ec4b6', alpha=0.85, edgecolor='none')
    for pct, val, col, lbl in [(10,d10,'#4ade80','D10'),(50,d50,'#d4a853','D50'),(90,d90,'#e05252','D90')]:
        ax1.axvline(val, color=col, lw=1.6, ls='--', label=f'{lbl}={val:.3f} mm')
    ax1.set_facecolor('#0f1520'); ax1.tick_params(colors=tc, labelsize=8)
    ax1.set_xlabel('ECD (mm)', color=tc, fontsize=9)
    ax1.set_ylabel('Count',    color=tc, fontsize=9)
    ax1.set_title('Grain-size distribution', color='#e2e8f0', fontsize=10, pad=8)
    for s in ax1.spines.values(): s.set_color(gc)
    ax1.grid(True, color=gc, lw=0.5, alpha=0.7)
    ax1.legend(fontsize=8, facecolor='#111620', labelcolor='white', edgecolor=gc, framealpha=0.9)

    # Cumulative
    cum = np.arange(1, len(arr)+1) / len(arr) * 100
    ax2.plot(arr, cum, color='#d4a853', lw=1.8)
    ax2.fill_between(arr, cum, alpha=0.12, color='#d4a853')
    for pct, val, col in [(10,d10,'#4ade80'),(50,d50,'#d4a853'),(90,d90,'#e05252')]:
        ax2.axhline(pct, color=col, lw=1, ls=':',  alpha=0.7)
        ax2.axvline(val, color=col, lw=1, ls='--', alpha=0.7)
        ax2.annotate(f'D{pct}', xy=(val, pct), xytext=(4,2),
                     textcoords='offset points', color=col, fontsize=8)
    ax2.set_facecolor('#0f1520'); ax2.tick_params(colors=tc, labelsize=8)
    ax2.set_xlabel('ECD (mm)', color=tc, fontsize=9)
    ax2.set_ylabel('Cumulative %', color=tc, fontsize=9)
    ax2.set_title('Cumulative distribution', color='#e2e8f0', fontsize=10, pad=8)
    for s in ax2.spines.values(): s.set_color(gc)
    ax2.grid(True, color=gc, lw=0.5, alpha=0.7); ax2.set_ylim(0, 100)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight', facecolor='#0f1520')
    plt.close(fig)
    buf.seek(0)
    return 'data:image/png;base64,' + base64.b64encode(buf.read()).decode()


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def analyze_particles(
    image_bytes: bytes,
    px_per_mm: float = 50.0,
    roi_rect: Optional[Tuple[int,int,int,int]] = None,
    roi_margins: Optional[Tuple[float,float,float,float]] = None,
    use_watershed: bool = True,
) -> Dict:
    """
    Full CV pipeline. Returns dict with all results + base64 images.

    Parameters
    ──────────
    image_bytes   : raw image file bytes
    px_per_mm     : calibration factor (pixels per millimetre)
    roi_rect      : explicit (x, y, w, h) crop — takes priority over roi_margins
    roi_margins   : (top, bottom, left, right) fractions to trim; default 5/12/3/3 %
    use_watershed : apply watershed to separate touching particles
    """
    out = dict(d10=None, d50=None, d90=None, sizes_mm=[],
               particle_count=0, mean_mm=None, min_mm=None, max_mm=None,
               px_per_mm=px_per_mm, seg_method='',
               img_original_b64='', img_roi_b64='', img_preprocessed_b64='',
               img_mask_b64='', img_mask_clean_b64='', img_contours_b64='',
               chart_b64='', warning='')

    img = _decode(image_bytes)
    if img is None:
        out['warning'] = 'Cannot decode image'
        return out

    # ── ROI ───────────────────────────────────────────────────────────────
    margins = roi_margins if roi_margins is not None else DEFAULT_ROI_MARGINS
    roi_crop, roi_used = apply_roi(img, roi_rect=roi_rect, margins=margins)

    # Show ROI rectangle on original
    out['img_original_b64'] = _b64(draw_roi_on_image(img, roi_used))
    out['img_roi_b64']       = _b64(roi_crop)

    if roi_crop.size == 0:
        out['warning'] = 'ROI is empty — check crop parameters'
        return out

    # ── Preprocessing ─────────────────────────────────────────────────────
    prep = _clahe(_suppress_glare(roi_crop))
    out['img_preprocessed_b64'] = _b64(prep)

    # ── Segmentation ──────────────────────────────────────────────────────
    raw_mask, method = segment(prep)
    out['seg_method']   = method
    out['img_mask_b64'] = _b64(_mask_rgb(raw_mask))

    # ── Morphological cleanup (final) ─────────────────────────────────────
    clean_mask = _morph_clean(raw_mask, open_sz=3, close_sz=5,
                              open_iter=1, close_iter=2)
    out['img_mask_clean_b64'] = _b64(_mask_rgb(clean_mask))

    # ── Watershed ─────────────────────────────────────────────────────────
    if use_watershed:
        final_mask = _watershed_separate(clean_mask, prep)
    else:
        final_mask = clean_mask

    # ── Contour detection + ECD ───────────────────────────────────────────
    ecds_px = _measure_particles(final_mask)
    out['img_contours_b64'] = _b64(_draw_contours(roi_crop, final_mask))

    n = len(ecds_px)
    out['particle_count'] = n

    if n < 5:
        out['warning'] = (
            f'Only {n} valid particles detected in the ROI. '
            f'Segmentation method tried: {method}. '
            'Try adjusting the ROI to exclude ruler/labels, '
            'or use a higher-contrast image on a contrasting background.'
        )
        return out

    # ── Pixel → mm ────────────────────────────────────────────────────────
    sizes_mm = [round(ecd / px_per_mm, 4) for ecd in ecds_px]
    d10, d50, d90 = _percentiles(sizes_mm)

    out.update(
        d10=round(d10, 4), d50=round(d50, 4), d90=round(d90, 4),
        sizes_mm=sizes_mm,
        mean_mm=round(float(np.mean(sizes_mm)), 4),
        min_mm =round(float(np.min(sizes_mm)),  4),
        max_mm =round(float(np.max(sizes_mm)),  4),
    )

    out['chart_b64'] = _distribution_chart(sizes_mm)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  CALIBRATION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def calibration_from_reference(ref_px: float, ref_mm: float) -> float:
    """
    Compute px_per_mm from a known reference object.
    Example: ruler segment = 500 px, known to be 10 mm → 50 px/mm.
    """
    if ref_mm <= 0 or ref_px <= 0:
        raise ValueError("Both values must be positive")
    return ref_px / ref_mm
