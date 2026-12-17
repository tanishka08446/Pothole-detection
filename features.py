import math
import cv2
import numpy as np

# Precompute Uniform LBP 256-entry lookup table (59 bins: 0..57 uniform, 58 non-uniform)
def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.full(256, 58, dtype=np.int32)
    idx = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[v] = idx
            idx += 1
    return lut


_LBP_LUT = _build_uniform_lbp_lut()


def _build_gabor_kernels() -> list[np.ndarray]:
    kernels = []
    for lambd in (5.0, 10.0, 18.0):
        sigma = 0.56 * lambd
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
            kern = cv2.getGaborKernel(
                (17, 17), sigma, theta, lambd, gamma=0.7, psi=0.0, ktype=cv2.CV_32F
            )
            kern /= np.sum(np.abs(kern)) + 1e-6
            kernels.append(kern)
    return kernels


_GABOR_KERNELS = _build_gabor_kernels()
_ELLIPSE_KERNELS = {
    k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (7, 15, 29)
}


def _compute_lbp_codes(gray: np.ndarray, radius: int = 1) -> np.ndarray:
    g = gray.astype(np.int16)
    r = radius
    c = g[r:-r, r:-r]
    # 8-neighborhood around center pixel (r=1 or r=2 axis/diagonal approximation)
    neighbors = [
        g[0 : -2 * r, 0 : -2 * r],
        g[0 : -2 * r, r:-r],
        g[0 : -2 * r, 2 * r :],
        g[r:-r, 2 * r :],
        g[2 * r :, 2 * r :],
        g[2 * r :, r:-r],
        g[2 * r :, 0 : -2 * r],
        g[r:-r, 0 : -2 * r],
    ]
    code = np.zeros_like(c, dtype=np.int32)
    for bit_idx, nb in enumerate(neighbors):
        code |= ((nb >= c).astype(np.int32)) << bit_idx
    return _LBP_LUT[code]


def _lbp_hist_zones(lbp_map: np.ndarray) -> np.ndarray:
    h, w = lbp_map.shape
    zones = [
        lbp_map,  # Full
        lbp_map[: h // 3, :],  # Upper
        lbp_map[h // 3 : 2 * h // 3, :],  # Mid road
        lbp_map[2 * h // 3 :, :],  # Near road
        lbp_map[int(h * 0.28) : int(h * 0.92), int(w * 0.15) : int(w * 0.85)],  # Center road ROI
    ]
    feats = []
    for z in zones:
        hist = np.bincount(z.ravel(), minlength=59).astype(np.float32)
        hist /= hist.sum() + 1e-6
        feats.append(hist)
    return np.concatenate(feats)


def _vectorized_hog_and_isotropy(gray_128: np.ndarray) -> np.ndarray:
    g = gray_128.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) * (9.0 / np.pi)  # [0, 9)

    bin0 = np.floor(ang).astype(np.int32) % 9
    bin1 = (bin0 + 1) % 9
    frac = ang - np.floor(ang)
    w0 = mag * (1.0 - frac)
    w1 = mag * frac

    # Build 9-channel weighted orientation planes (128, 128, 9)
    planes = np.zeros((128, 128, 9), dtype=np.float32)
    for b in range(9):
        planes[:, :, b] = np.where(bin0 == b, w0, 0.0) + np.where(bin1 == b, w1, 0.0)

    # 1) 8x8 grid of 16x16 cells -> (8, 8, 9)
    cells_8 = planes.reshape(8, 16, 8, 16, 9).sum(axis=(1, 3))
    # 2x2 block normalization (7x7 blocks x 36 = 1764 -> pool block orientations + full 4x4)
    blocks_7 = []
    for r in range(7):
        for c in range(7):
            blk = cells_8[r : r + 2, c : c + 2, :].ravel()
            norm = np.linalg.norm(blk) + 1e-5
            blk = np.minimum(blk / norm, 0.2)
            blk /= np.linalg.norm(blk) + 1e-5
            blocks_7.append(blk)
    hog_fine = np.concatenate(blocks_7)  # 1764 dims -> very informative for SVM/MLP, we also summarize

    # 2) 4x4 grid cell isotropy / orientation entropy (distinguishes circular potholes from straight lane lines!)
    cells_4 = planes.reshape(4, 32, 4, 32, 9).sum(axis=(1, 3))  # (4, 4, 9)
    cell_sums = cells_4.sum(axis=2, keepdims=True) + 1e-6
    probs = cells_4 / cell_sums
    entropy = -np.sum(probs * np.log(probs + 1e-8), axis=2) / math.log(9.0)  # (4, 4) in [0, 1]
    peak_ratio = cells_4.max(axis=2) / (cells_4.mean(axis=2) + 1e-6)  # high for straight line, low for pothole
    energy_4 = cell_sums[:, :, 0] / (32.0 * 32.0)

    return hog_fine, np.concatenate([entropy.ravel(), peak_ratio.ravel(), energy_4.ravel()]).astype(np.float32)


def _morph_and_blob_features(gray_clahe: np.ndarray, gray_raw: np.ndarray) -> np.ndarray:
    """
    Multi-scale Black-Hat (dark potholes/cracks) & Top-Hat (water-filled puddles/bright rims)
    plus connected-component crater/puddle blob geometry in the road region.
    """
    h, w = gray_clahe.shape
    feats = []

    # Spatial zones: Full, Upper(0..35%), Mid-Road(30..70%), Near-Road(60..100%), Core-Road(25..95%, 12..88%)
    def get_zones(arr):
        return [
            arr,
            arr[: int(h * 0.35), :],
            arr[int(h * 0.30) : int(h * 0.70), int(w * 0.10) : int(w * 0.90)],
            arr[int(h * 0.60) :, int(w * 0.08) : int(w * 0.92)],
            arr[int(h * 0.25) : int(h * 0.96), int(w * 0.15) : int(w * 0.85)],
        ]

    bhat_acc = np.zeros_like(gray_clahe, dtype=np.float32)
    that_acc = np.zeros_like(gray_clahe, dtype=np.float32)

    for k, kern in _ELLIPSE_KERNELS.items():
        bhat = cv2.morphologyEx(gray_clahe, cv2.MORPH_BLACKHAT, kern).astype(np.float32) / 255.0
        that = cv2.morphologyEx(gray_clahe, cv2.MORPH_TOPHAT, kern).astype(np.float32) / 255.0
        mgrad = cv2.morphologyEx(gray_clahe, cv2.MORPH_GRADIENT, kern).astype(np.float32) / 255.0

        bhat_acc += bhat
        that_acc += that

        for arr in (bhat, that, mgrad):
            for z in get_zones(arr):
                mu = float(z.mean())
                sd = float(z.std())
                mx = float(z.max())
                f12 = float((z > 0.12).mean())
                f24 = float((z > 0.24).mean())
                f38 = float((z > 0.38).mean())
                feats.extend([mu, sd, mx, f12, f24, f38])

    # Also check raw grayscale top-hat & black-hat (unclipped contrast for bright water reflections!)
    kern19 = _ELLIPSE_KERNELS[15]
    raw_that = cv2.morphologyEx(gray_raw, cv2.MORPH_TOPHAT, kern19).astype(np.float32) / 255.0
    raw_bhat = cv2.morphologyEx(gray_raw, cv2.MORPH_BLACKHAT, kern19).astype(np.float32) / 255.0
    for arr in (raw_that, raw_bhat):
        roi = arr[int(h * 0.22) : int(h * 0.96), int(w * 0.12) : int(w * 0.88)]
        feats.extend([
            float(roi.mean()),
            float(roi.std()),
            float(roi.max()),
            float((roi > 0.15).mean()),
            float((roi > 0.30).mean()),
        ])

    # Blob / Crater / Puddle Contour Analysis inside Road ROI
    y0, y1 = int(h * 0.20), int(h * 0.97)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    roi_area = float((y1 - y0) * (x1 - x0))

    sobel_x = cv2.Sobel(gray_clahe, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_clahe, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)[y0:y1, x0:x1] / 255.0

    for anomaly_map in (bhat_acc[y0:y1, x0:x1] / 3.0, that_acc[y0:y1, x0:x1] / 3.0):
        thr = max(0.14, float(np.percentile(anomaly_map, 86)))
        mask = (anomaly_map >= thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_areas = []
        circularities = []
        solidities = []
        rim_strengths = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            frac = area / roi_area
            if 0.0025 <= frac <= 0.35:
                perim = cv2.arcLength(cnt, True) + 1e-5
                circ = min(1.0, (4.0 * math.pi * area) / (perim * perim))
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull) + 1e-5
                solidity = min(1.0, area / hull_area)

                # Compact potholes/puddles vs thin straight lane markings:
                rect = cv2.minAreaRect(cnt)
                rw, rh = rect[1]
                elongation = max(rw, rh) / (min(rw, rh) + 1e-3)
                if elongation < 7.5:  # filter out long thin lane lines
                    valid_areas.append(frac)
                    circularities.append(circ)
                    solidities.append(solidity)
                    c_mask = np.zeros_like(mask)
                    cv2.drawContours(c_mask, [cnt], -1, 255, thickness=2)
                    rim_strengths.append(float(grad_mag[c_mask > 0].mean()) if np.any(c_mask > 0) else 0.0)

        n_blobs = len(valid_areas)
        feats.extend([
            float(min(n_blobs, 20)) / 10.0,
            float(sum(valid_areas)),
            float(max(valid_areas)) if valid_areas else 0.0,
            float(np.mean(circularities)) if circularities else 0.0,
            float(np.max(circularities)) if circularities else 0.0,
            float(np.mean(solidities)) if solidities else 0.0,
            float(np.mean(rim_strengths)) if rim_strengths else 0.0,
            float(np.max(rim_strengths)) if rim_strengths else 0.0,
        ])

    return np.array(feats, dtype=np.float32)


def _texture_edge_color_features(img_160: np.ndarray, gray_clahe: np.ndarray, gray_raw: np.ndarray) -> np.ndarray:
    feats = []

    # 1) Multi-threshold Canny edge densities on 4x4 spatial grid (48 dims)
    for t1, t2 in ((35, 90), (75, 165), (120, 240)):
        edges = (cv2.Canny(gray_clahe, t1, t2) > 0).astype(np.float32)
        grid = edges.reshape(4, 40, 4, 40).mean(axis=(1, 3))
        feats.append(grid.ravel())

    # 2) Laplacian & Multi-scale Local StdDev roughness on 4x4 grid (64 dims)
    g_f = gray_clahe.astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(g_f, cv2.CV_32F, ksize=3))
    feats.append(lap.reshape(4, 40, 4, 40).mean(axis=(1, 3)).ravel())
    feats.append(lap.reshape(4, 40, 4, 40).std(axis=(1, 3)).ravel())

    g_sq = g_f * g_f
    for k in (5, 15):
        mu = cv2.blur(g_f, (k, k))
        mu2 = cv2.blur(g_sq, (k, k))
        lstd = np.sqrt(np.maximum(0.0, mu2 - mu * mu))
        feats.append(lstd.reshape(4, 40, 4, 40).mean(axis=(1, 3)).ravel())

    # 3) Gabor filter bank responses on 96x96 (12 filters -> 3 scales x 4 orientations)
    g96 = cv2.resize(gray_clahe, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gabor_energies = []
    for kern in _GABOR_KERNELS:
        resp = np.abs(cv2.filter2D(g96, cv2.CV_32F, kern))
        # 3x3 spatial zones mean & p90
        z_mean = resp.reshape(3, 32, 3, 32).mean(axis=(1, 3))  # (3,3)
        z_max = resp.reshape(3, 32, 3, 32).max(axis=(1, 3))
        feats.append(z_mean.ravel())
        feats.append(z_max.ravel())
        gabor_energies.append(z_mean)

    # Cross-orientation isotropy per scale (3 scales x 4 orientations)
    gabor_arr = np.array(gabor_energies).reshape(3, 4, 3, 3)  # (scale, orient, r, c)
    orient_min_max_ratio = gabor_arr.min(axis=1) / (gabor_arr.max(axis=1) + 1e-6)  # high when edges go all directions!
    feats.append(orient_min_max_ratio.ravel())

    # 4) HSV & CIE Lab spatial histograms (Upper, Mid-Road, Near-Road)
    hsv = cv2.cvtColor(img_160, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_160, cv2.COLOR_BGR2LAB)
    slices = [slice(0, 54), slice(54, 108), slice(108, 160)]
    for sp in slices:
        for ch_img, bins, rng in (
            (hsv[sp, :, 0], 12, (0, 180)),
            (hsv[sp, :, 1], 10, (0, 256)),
            (hsv[sp, :, 2], 12, (0, 256)),
            (lab[sp, :, 0], 12, (0, 256)),
            (lab[sp, :, 1], 8, (0, 256)),
            (lab[sp, :, 2], 8, (0, 256)),
        ):
            h_cnt, _ = np.histogram(ch_img, bins=bins, range=rng)
            h_norm = h_cnt.astype(np.float32) / (h_cnt.sum() + 1e-6)
            feats.append(h_norm)

    # 5) Downsampled 16x16 CLAHE + raw spatial thumbnail (512 dims) for coarse scene layout context
    thumb_clahe = (cv2.resize(gray_clahe, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()
    thumb_raw = (cv2.resize(gray_raw, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()
    feats.append(thumb_clahe)
    feats.append(thumb_raw)

    return np.concatenate(feats).astype(np.float32)


def normalize_bgr_image(img: np.ndarray) -> np.ndarray:
    """
    Ensure an input numpy image is a valid 3-channel uint8 BGR array with minimum size >= 4x4.
    Handles 2D grayscale, (H, W, 1), and 4-channel BGRA images without altering standard 3-channel BGR arrays.
    """
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Empty or invalid image array provided.")

    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            scale = 255.0 if float(img.max()) <= 1.0 else 1.0
            img = np.clip(img * scale, 0, 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3:
        ch = img.shape[2]
        if ch == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif ch == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif ch != 3:
            raise ValueError(f"Unsupported image channel count: {ch}")
    else:
        raise ValueError(f"Unsupported image dimensions: {img.ndim}")

    h, w = img.shape[:2]
    if h < 4 or w < 4:
        raise ValueError(f"Image dimensions ({w}x{h}) are too small to analyze.")

    return img


def extract_pothole_features(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - dense_tabular_features: ~1,876 compact engineered texture/morphology/color/isotropy features
      - full_features: dense_tabular_features + 1,764 fine HOG features (~3,640 dims)
    """
    img_bgr = normalize_bgr_image(img_bgr)
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if (h > 160 and w > 160) else cv2.INTER_CUBIC
    img_160 = cv2.resize(img_bgr, (160, 160), interpolation=interp)

    gray_raw = cv2.cvtColor(img_160, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray_raw)

    gray_128 = cv2.resize(gray_clahe, (128, 128), interpolation=cv2.INTER_AREA)
    hog_fine, hog_iso = _vectorized_hog_and_isotropy(gray_128)

    lbp1 = _lbp_hist_zones(_compute_lbp_codes(gray_clahe, radius=1))
    lbp2 = _lbp_hist_zones(_compute_lbp_codes(gray_clahe, radius=2))

    morph_blobs = _morph_and_blob_features(gray_clahe, gray_raw)
    tex_color = _texture_edge_color_features(img_160, gray_clahe, gray_raw)

    #Aspect ratio metadata (normalized)
    aspect = np.array([min(3.0, w / float(max(1, h))) / 3.0], dtype=np.float32)

    tabular = np.concatenate([hog_iso, lbp1, lbp2, morph_blobs, tex_color, aspect]).astype(np.float32)
    full = np.concatenate([tabular, hog_fine]).astype(np.float32)
    return tabular, full
