from pathlib import Path
import cv2
import numpy as np
import pywt

# Mid-frequency coordinates in an 8x8 DCT block
MID_FREQ_COORDS = [
    (1, 2), (2, 1), (2, 2), (1, 3), (3, 1),
    (1, 4), (2, 3), (3, 2), (4, 1), (2, 4),
    (3, 3), (4, 2), (1, 5), (5, 1), (3, 4),
    (4, 3), (2, 5), (5, 2), (3, 5), (5, 3),
]

DEFAULT_SEED = 42
DEFAULT_WAVELET = "haar"
DEFAULT_ITERS = 5
WM_SIZE = 16
TILE_SIZE = 256
TILE_STEP = 128
SEARCH_STEP = 4
SEARCH_RADIUS = 3
SEARCH_TOP = 8
SEARCH_SEPARATION = 64
MIN_SEARCH_SCALE = 0.75
MAX_SEARCH_SCALE = 1.25
SEARCH_SCALE_STEP = 0.025
SCALE_POSITION_STEP = 16
SCALE_REFINE_RADIUS = 16
DETECTION_THRESHOLD = 0.5
MAX_BER = 0.30
_DCT_EYE = np.eye(8, dtype=np.float32)
_DCT_MATRIX = np.stack([
    cv2.dct(_DCT_EYE[row:row + 1, :])[0]
    for row in range(8)
])


def _arnold_step(grid: np.ndarray):
    """Applies one step of the Arnold Cat Map to an n x n grid."""

    n = grid.shape[0]
    out = np.zeros_like(grid)
    for r in range(n):
        for c in range(n):
            out[(r + 2 * c) % n, (r + c) % n] = grid[r, c]
    return out


def _arnold_period(n: int):
    """Finds the cycle length of the Arnold Cat Map for an n x n grid."""

    # Track unique values so returning to the probe marks a full cycle
    probe = np.arange(n * n, dtype=np.int32).reshape(n, n)
    curr = _arnold_step(probe)
    period = 1
    while not np.array_equal(curr, probe):
        curr = _arnold_step(curr)
        period += 1
    return period


def scramble_watermark(wm: np.ndarray, iters: int = DEFAULT_ITERS):
    """Scrambles a square binary (0/1) watermark using Arnold Cat Map."""

    n = wm.shape[0]
    period = _arnold_period(n)
    out = wm.copy()

    # Reduce the iteration count because the map repeats after its period
    for _ in range(iters % period):
        out = _arnold_step(out)
    return out


def unscramble_watermark(scrambled: np.ndarray, iters: int = DEFAULT_ITERS):
    """Reverses Arnold Cat Map scrambling."""

    n = scrambled.shape[0]
    period = _arnold_period(n)
    inv_steps = (period - (iters % period)) % period
    out = scrambled.copy()
    for _ in range(inv_steps):
        out = _arnold_step(out)
    return out


def get_pn_keys(seed, length=None):
    """Generate the +1/-1 patterns used to store 0 and 1 bits."""

    if length is None:
        length = len(MID_FREQ_COORDS)

    rng = np.random.default_rng(seed)

    # Reusing the seed lets extraction regenerate the same bit patterns
    pn0 = rng.choice([-1.0, 1.0], size=length).astype(np.float32)
    pn1 = rng.choice([-1.0, 1.0], size=length).astype(np.float32)
    return pn0, pn1


def nc_score(a: np.ndarray, b: np.ndarray):
    """Normalized Cross-Correlation between two arrays."""

    va = a.astype(np.float64).ravel()
    vb = b.astype(np.float64).ravel()
    denom = np.sqrt(np.sum(va ** 2) * np.sum(vb ** 2)) + 1e-12
    return float(np.sum(va * vb) / denom)


def _resize_watermark(wm, size):
    """Resize a watermark to a square binary grid."""

    wm = cv2.resize(
        wm,
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )
    return (wm > 0).astype(np.uint8)


def _embed_region(
    cover_bgr,
    wm_binary,
    seed,
    alpha,
    wavelet,
    iters,
):
    """Embed one watermark copy in a fixed-size image region."""

    h, w = cover_bgr.shape[:2]
    ycrcb = cv2.cvtColor(cover_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    y = ycrcb[:, :, 0]

    ll1, (lh1, hl1, hh1) = pywt.dwt2(y, wavelet)
    hl1_mod = hl1.copy()
    block_rows, block_cols = hl1.shape[0] // 8, hl1.shape[1] // 8
    max_bits = block_rows * block_cols
    bits = scramble_watermark(wm_binary, iters=iters).flatten()

    if len(bits) > max_bits:
        raise ValueError("The watermark does not fit in the image region.")

    pn0, pn1 = get_pn_keys(seed, len(MID_FREQ_COORDS))
    for idx, bit in enumerate(bits):
        br = idx // block_cols
        bc = idx % block_cols
        r0, c0 = br * 8, bc * 8
        block = hl1_mod[r0:r0 + 8, c0:c0 + 8].astype(np.float32)
        dct_block = cv2.dct(block)

        if bit == 1:
            pn = pn1
        else:
            pn = pn0

        for k, (mr, mc) in enumerate(MID_FREQ_COORDS):
            dct_block[mr, mc] += alpha * pn[k]

        hl1_mod[r0:r0 + 8, c0:c0 + 8] = cv2.idct(dct_block).astype(np.float64)

    y_rec = pywt.idwt2((ll1, (lh1, hl1_mod, hh1)), wavelet)[:h, :w]
    ycrcb[:, :, 0] = np.clip(y_rec, 0, 255)
    return cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def _tile_starts(length, tile_size=TILE_SIZE, step=TILE_STEP):
    """Return tile offsets that cover an image edge to edge."""

    if length < tile_size:
        return []

    starts = list(range(0, length - tile_size + 1, step))
    last_start = length - tile_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def embed_watermark(
    cover_bgr,
    wm_binary,
    seed=DEFAULT_SEED,
    alpha=10.0,
    wavelet=DEFAULT_WAVELET,
    iters=DEFAULT_ITERS,
):
    """Embed overlapping copies of a square watermark."""

    h, w = cover_bgr.shape[:2]
    y_starts = _tile_starts(h)
    x_starts = _tile_starts(w)
    if not y_starts or not x_starts:
        raise ValueError(
            f"Cover image must be at least {TILE_SIZE}x{TILE_SIZE} pixels."
        )

    wm_sq = _resize_watermark(wm_binary, WM_SIZE)
    delta = np.zeros(cover_bgr.shape, dtype=np.float32)
    count = np.zeros((h, w, 1), dtype=np.float32)

    # Add tile changes to shared img
    for y0 in y_starts:
        for x0 in x_starts:
            tile = cover_bgr[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
            marked_tile = _embed_region(
                tile, wm_sq, seed, alpha, wavelet, iters
            )
            area = np.s_[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
            delta[area] += marked_tile.astype(np.float32) - tile.astype(np.float32)
            count[area] += 1

    # Average changes in overlap areas
    watermarked_bgr = np.clip(
        cover_bgr.astype(np.float32) + delta / np.maximum(count, 1),
        0,
        255,
    ).astype(np.uint8)
    info = {
        "seed": seed,
        "wavelet": wavelet,
        "iters": iters,
        "wm_size": WM_SIZE,
        "wm_ref": wm_sq,
    }
    return watermarked_bgr, info


def _decode_coeffs(coeffs, info):
    wm_size = info["wm_size"]
    total_bits = wm_size * wm_size
    pn0, pn1 = get_pn_keys(info["seed"], len(MID_FREQ_COORDS))

    denom = np.sqrt(np.sum(coeffs ** 2, axis=-1))
    denom *= np.sqrt(np.sum(pn0 ** 2))
    denom += 1e-12
    score0 = np.sum(coeffs * pn0, axis=-1) / denom
    score1 = np.sum(coeffs * pn1, axis=-1) / denom
    bits = (score1 >= score0).astype(np.uint8).ravel()[:total_bits]
    if len(bits) < total_bits:
        bits = np.pad(bits, (0, total_bits - len(bits)))

    scrambled_est = bits.reshape((wm_size, wm_size))
    return unscramble_watermark(scrambled_est, iters=info["iters"])


def _extract_from_hl1(hl1, info):
    block_rows, block_cols = hl1.shape[0] // 8, hl1.shape[1] // 8
    hl1 = hl1[:block_rows * 8, :block_cols * 8].astype(np.float32)
    blocks = hl1.reshape(
        block_rows, 8, block_cols, 8
    ).transpose(0, 2, 1, 3)
    dct_blocks = np.einsum(
        "oi,rcij,pj->rcop",
        _DCT_MATRIX.T,
        blocks,
        _DCT_MATRIX.T,
        optimize=True,
    )
    coeffs = np.stack(
        [dct_blocks[:, :, row, col] for row, col in MID_FREQ_COORDS],
        axis=-1,
    )
    return _decode_coeffs(coeffs, info)


def extract_watermark(suspect_bgr, info):
    """Extract the watermark from one image tile."""

    ycrcb = cv2.cvtColor(
        suspect_bgr, cv2.COLOR_BGR2YCrCb
    ).astype(np.float64)
    _, (_, hl1, _) = pywt.dwt2(ycrcb[:, :, 0], info["wavelet"])
    return _extract_from_hl1(hl1, info)


def _haar_hl_phases(y):
    """Create Haar detail bands for each possible pixel alignment."""

    phases = {}
    for row_phase in (0, 1):
        for col_phase in (0, 1):
            top_left = y[row_phase::2, col_phase::2]
            top_right = y[row_phase::2, col_phase + 1::2]
            bottom_left = y[row_phase + 1::2, col_phase::2]
            bottom_right = y[row_phase + 1::2, col_phase + 1::2]

            height = min(
                top_left.shape[0],
                top_right.shape[0],
                bottom_left.shape[0],
                bottom_right.shape[0],
            )
            width = min(
                top_left.shape[1],
                top_right.shape[1],
                bottom_left.shape[1],
                bottom_right.shape[1],
            )
            phases[(row_phase, col_phase)] = (
                top_left[:height, :width]
                - top_right[:height, :width]
                + bottom_left[:height, :width]
                - bottom_right[:height, :width]
            ) / 2.0
    return phases


def _haar_coeff_maps(y):
    """Create mid-frequency DCT maps for each Haar alignment."""

    # Build coeff maps for each Haar phase
    maps = {}
    for phase, hl1 in _haar_hl_phases(y).items():
        hl1 = hl1.astype(np.float32)
        coeffs = []
        for row, col in MID_FREQ_COORDS:
            kernel = np.outer(
                _DCT_MATRIX.T[row],
                _DCT_MATRIX.T[col],
            ).astype(np.float32)
            coeffs.append(
                cv2.filter2D(
                    hl1,
                    cv2.CV_32F,
                    kernel,
                    anchor=(0, 0),
                    borderType=cv2.BORDER_CONSTANT,
                )
            )
        maps[phase] = np.stack(coeffs)
    return maps


def _score_haar_positions(phases, positions, info):
    """Score candidate positions together to reduce per-position overhead."""

    # Score positions in small batches
    positions = np.asarray(positions, dtype=np.int32).reshape((-1, 2))
    pn0, pn1 = get_pn_keys(info["seed"], len(MID_FREQ_COORDS))
    ref = scramble_watermark(
        info["wm_ref"],
        iters=info["iters"],
    ).ravel().astype(np.float64)
    ref_energy = np.sum(ref ** 2)
    row_offsets = np.arange(info["wm_size"]) * 8
    results = []

    for row_phase in (0, 1):
        for col_phase in (0, 1):
            phase_positions = positions[
                (positions[:, 0] % 2 == row_phase)
                & (positions[:, 1] % 2 == col_phase)
            ]
            for start in range(0, len(phase_positions), 128):
                batch = phase_positions[start:start + 128]
                row_starts = (batch[:, 0] - row_phase) // 2
                col_starts = (batch[:, 1] - col_phase) // 2
                rows = row_starts[:, None] + row_offsets
                cols = col_starts[:, None] + row_offsets
                coeffs = np.stack(
                    [
                        coeff_map[
                            rows[:, :, None],
                            cols[:, None, :],
                        ]
                        for coeff_map in phases[(row_phase, col_phase)]
                    ],
                    axis=-1,
                )

                denom = np.sqrt(np.sum(coeffs ** 2, axis=-1))
                denom *= np.sqrt(np.sum(pn0 ** 2))
                denom += 1e-12
                score0 = np.sum(coeffs * pn0, axis=-1) / denom
                score1 = np.sum(coeffs * pn1, axis=-1) / denom
                bits = (score1 >= score0).astype(np.uint8).reshape(
                    len(batch), -1
                )
                bits_float = bits.astype(np.float64)
                ber_values = np.mean(bits != ref, axis=1)
                nc_values = (
                    np.sum(bits_float * ref, axis=1)
                    / (
                        np.sqrt(
                            np.sum(bits_float ** 2, axis=1) * ref_energy
                        )
                        + 1e-12
                    )
                )

                for position, ber, nc in zip(
                    batch, ber_values, nc_values
                ):
                    results.append(
                        (float(ber), -float(nc), int(position[0]), int(position[1]))
                    )

    return results


def _score_tile(tile, info):
    """Extract and score one candidate tile."""

    ext = extract_watermark(tile, info)
    ref = info["wm_ref"]
    score = nc_score(ext, ref)
    ber = float(np.mean(ref != ext))
    return ext, score, ber


def _best_embedded_tile(img, info):
    """Find the best tile at the original overlapping tile locations."""

    h, w = img.shape[:2]
    best = None

    for y0 in _tile_starts(h):
        for x0 in _tile_starts(w):
            tile = img[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
            ext, score, ber = _score_tile(tile, info)
            hit = (ber, -score, y0, x0, ext, score)
            if best is None or hit[:2] < best[:2]:
                best = hit

    if best is None:
        return np.zeros_like(info["wm_ref"]), 0.0, 1.0, None

    return best[4], best[5], best[0], (best[2], best[3])


def _search_watermark_at_scale(
    suspect_bgr,
    info,
    search_step=SEARCH_STEP,
    position_hint=None,
    position_radius=SEARCH_RADIUS,
):
    """Search candidate tile positions at one normalized image scale."""

    h, w = suspect_bgr.shape[:2]
    y_starts = _tile_starts(h, step=search_step)
    x_starts = _tile_starts(w, step=search_step)
    if not y_starts or not x_starts:
        ext = np.zeros_like(info["wm_ref"])
        return ext, 0.0, float(np.mean(info["wm_ref"] != ext)), None

    phases = None
    if info["wavelet"] == "haar":
        ycrcb = cv2.cvtColor(
            suspect_bgr, cv2.COLOR_BGR2YCrCb
        ).astype(np.float64)
        # Reuse Haar maps while checking tile positions
        phases = _haar_coeff_maps(ycrcb[:, :, 0])

    def score_at(y0, x0):
        if phases is not None:
            row_phase, col_phase = y0 % 2, x0 % 2
            row_start = (y0 - row_phase) // 2
            col_start = (x0 - col_phase) // 2
            rows = row_start + np.arange(info["wm_size"]) * 8
            cols = col_start + np.arange(info["wm_size"]) * 8
            coeffs = np.stack(
                [
                    coeff_map[np.ix_(rows, cols)]
                    for coeff_map in phases[(row_phase, col_phase)]
                ],
                axis=-1,
            )
            ext = _decode_coeffs(coeffs, info)
            ref = info["wm_ref"]
            return ext, nc_score(ext, ref), float(np.mean(ref != ext))

        tile = suspect_bgr[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
        return _score_tile(tile, info)

    max_y = h - TILE_SIZE
    max_x = w - TILE_SIZE
    if position_hint is None:
        # Check coarse positions before refining strong matches
        positions = [
            (y0, x0)
            for y0 in y_starts
            for x0 in x_starts
        ]
        if phases is not None:
            coarse = _score_haar_positions(phases, positions, info)
        else:
            coarse = []
            for y0, x0 in positions:
                _, score, ber = score_at(y0, x0)
                coarse.append((ber, -score, y0, x0))

        coarse.sort()
        centers = []
        for candidate in coarse:
            _, _, y0, x0 = candidate
            is_near = False
            for _, _, other_y, other_x in centers:
                if (
                    abs(y0 - other_y) < SEARCH_SEPARATION
                    and abs(x0 - other_x) < SEARCH_SEPARATION
                ):
                    is_near = True
                    break
            if not is_near:
                centers.append(candidate)
            if len(centers) >= SEARCH_TOP:
                break
    else:
        centers = [(0.0, 0.0, position_hint[0], position_hint[1])]

    best = None
    checked = set()

    # Refine selected positions within nearby pixels
    for _, _, y0, x0 in centers:
        y_from = max(0, y0 - position_radius)
        y_to = min(max_y, y0 + position_radius)
        x_from = max(0, x0 - position_radius)
        x_to = min(max_x, x0 + position_radius)

        for y in range(y_from, y_to + 1):
            for x in range(x_from, x_to + 1):
                if (y, x) in checked:
                    continue
                checked.add((y, x))
                ext, score, ber = score_at(y, x)
                hit = (ber, -score, y, x, ext, score)
                if best is None or hit[:2] < best[:2]:
                    best = hit

    if best is None:
        return np.zeros_like(info["wm_ref"]), 0.0, 1.0, None

    return best[4], best[5], best[0], (best[2], best[3])


def search_watermark(suspect_bgr, info):
    """Search for a watermark across positions and scales from 75% to 125%."""

    h, w = suspect_bgr.shape[:2]
    best = None
    best_image = None

    scale_steps = int(round(
        (MAX_SEARCH_SCALE - MIN_SEARCH_SCALE) / SEARCH_SCALE_STEP
    ))
    # Check candidate scales across supported range
    for i in range(scale_steps + 1):
        scale = MIN_SEARCH_SCALE + i * SEARCH_SCALE_STEP
        if abs(scale - 1.0) < 1e-9:
            normalized = suspect_bgr
        else:
            normalized_w = max(1, int(round(w / scale)))
            normalized_h = max(1, int(round(h / scale)))
            interpolation = (
                cv2.INTER_CUBIC if scale < 1.0 else cv2.INTER_AREA
            )
            normalized = cv2.resize(
                suspect_bgr,
                (normalized_w, normalized_h),
                interpolation=interpolation,
            )

        ext, score, ber, position = _search_watermark_at_scale(
            normalized,
            info,
            search_step=SCALE_POSITION_STEP,
            position_radius=0,
        )
        if position is None:
            continue

        hit = (
            ber,
            -score,
            abs(scale - 1.0),
            scale,
            position[0],
            position[1],
            ext,
            score,
        )
        if best is None or hit[:3] < best[:3]:
            best = hit
            best_image = normalized

    if best is None:
        ext = np.zeros_like(info["wm_ref"])
        return ext, 0.0, float(np.mean(info["wm_ref"] != ext)), None

    scale, y0, x0 = best[3], best[4], best[5]
    # Refine strongest coarse match
    ext, score, ber, position = _search_watermark_at_scale(
        best_image,
        info,
        search_step=1,
        position_hint=(y0, x0),
        position_radius=SCALE_REFINE_RADIUS,
    )
    if position is None:
        scale_position = None
    else:
        scale_position = (
            int(round(position[0] * scale)),
            int(round(position[1] * scale)),
        )

    if score < DETECTION_THRESHOLD or ber > MAX_BER:
        # Check original scale if multiscale match is weak
        base_ext, base_score, base_ber, base_position = (
            _search_watermark_at_scale(suspect_bgr, info)
        )
        if (
            base_score >= DETECTION_THRESHOLD
            and base_ber <= MAX_BER
        ):
            return base_ext, base_score, base_ber, base_position
        if (base_ber, -base_score) < (ber, -score):
            return base_ext, base_score, base_ber, base_position

    return ext, score, ber, scale_position


def compute_psnr(orig_bgr, wm_bgr):
    """Compute the PSNR between two images."""

    mse = np.mean((orig_bgr.astype(np.float64) - wm_bgr.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(orig_bgr, wm_bgr):
    """Compute the SSIM between two images."""

    a = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(wm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2

    # Compute local means, variances, and covariance using Gaussian blur
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    sig_a2 = cv2.GaussianBlur(a ** 2, (11, 11), 1.5) - mu_a ** 2
    sig_b2 = cv2.GaussianBlur(b ** 2, (11, 11), 1.5) - mu_b ** 2
    sig_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b

    # Compute the SSIM map and return the mean value
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / (den + 1e-12)))


def jpeg_sample_test(img_bgr, quality=70):
    """Simulate JPEG compression and decompression."""

    # Encode/decode in memory to simulate compression without altering the source
    ok, enc = cv2.imencode(
        ".jpg",
        img_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise RuntimeError("JPEG encode failed.")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def default_watermark():
    """Create the default 16x16 binary watermark pattern."""

    wm = np.zeros((WM_SIZE, WM_SIZE), dtype=np.uint8)
    wm[2:14, 2:14] = 1
    wm[5:11, 5:11] = 0
    return wm


def get_work_folder():
    """Return the shared folder used for both embedding and checking images."""

    folder = Path(__file__).with_name("wm_images")
    folder.mkdir(exist_ok=True)
    return folder


def resolve_image_path(folder: Path, image_name: str):
    """Resolve an image filename inside the shared folder."""

    name = image_name.strip().strip('"').strip("'")
    path = folder / name
    if path.is_file():
        return path

    # Allow entering a stem name without extension
    if not Path(name).suffix:
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            path = folder / f"{name}{ext}"
            if path.is_file():
                return path
    return folder / name


def save_watermarked_image(folder: Path, source_name: str, wm_bgr, info: dict):
    """Save watermarked image and its extraction metadata in the shared folder."""

    wm_size = int(info["wm_size"])
    if wm_size < 1 or wm_size > WM_SIZE:
        raise ValueError(f"Invalid watermark size: {wm_size}")

    ref = _resize_watermark(default_watermark(), wm_size)
    if not np.array_equal(info["wm_ref"], ref):
        raise ValueError(
            "Size-only metadata can only be used with the default watermark."
        )

    stem = Path(source_name.strip()).stem
    img_path = folder / f"{stem}_watermarked.png"
    ok = cv2.imwrite(str(img_path), wm_bgr)
    if not ok:
        raise RuntimeError(f"Could not save watermarked image: {img_path}")

    meta_path = folder / f"{stem}_watermarked_info.npz"
    np.savez(
        str(meta_path),
        wm_size=wm_size,
    )
    return img_path, meta_path


def load_saved_info(folder: Path, image_path: Path):
    """Load saved watermark info if present, or fall back to default settings."""

    stem = image_path.stem
    paths = [
        folder / f"{stem}_info.npz",
        folder / f"{stem.replace('_watermarked', '')}_watermarked_info.npz",
    ]
    for path in paths:
        if path.is_file():
            data = np.load(str(path), allow_pickle=False)
            wm_size = int(data["wm_size"])
            if wm_size < 1 or wm_size > WM_SIZE:
                raise ValueError(f"Invalid watermark size in metadata: {wm_size}")

            ref = _resize_watermark(default_watermark(), wm_size)
            return {
                "seed": DEFAULT_SEED,
                "wavelet": DEFAULT_WAVELET,
                "iters": DEFAULT_ITERS,
                "wm_size": wm_size,
                "wm_ref": ref,
            }, True

    ref = default_watermark()
    return {
        "seed": DEFAULT_SEED,
        "wavelet": DEFAULT_WAVELET,
        "iters": DEFAULT_ITERS,
        "wm_size": WM_SIZE,
        "wm_ref": ref,
    }, False


def check_image_for_watermark(
    folder: Path,
    image_name: str,
    threshold: float = DETECTION_THRESHOLD,
):
    """Check whether an image in the shared folder contains a watermark."""

    img_path = resolve_image_path(folder, image_name)
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    info, has_meta = load_saved_info(folder, img_path)
    _, score, ber, _ = search_watermark(img, info)
    detected = score >= threshold and ber <= MAX_BER
    return detected, score, ber, has_meta, img_path


def run_further_tests(cover_bgr, wm):
    """Test embedding strengths, wavelets, and resistance to basic attacks."""

    print("\n--- Further Testing: Scaling Factors (alpha) ---")
    for alpha in (5.0, 10.0, 15.0, 20.0):
        wm_img, info = embed_watermark(
            cover_bgr,
            wm,
            seed=DEFAULT_SEED,
            alpha=alpha,
            wavelet=DEFAULT_WAVELET,
            iters=DEFAULT_ITERS,
        )
        _, score, ber, _ = _best_embedded_tile(wm_img, info)
        print(
            f"alpha={alpha:4.1f} -> PSNR: {compute_psnr(cover_bgr, wm_img):.2f} dB, "
            f"SSIM: {compute_ssim(cover_bgr, wm_img):.4f}, "
            f"NC: {score:.4f}, BER: {ber:.4f}"
        )

    print("\n--- Further Testing: Wavelets ---")
    for wavelet in ("haar", "db1", "db2", "sym2", "coif1"):
        wm_img, info = embed_watermark(
            cover_bgr,
            wm,
            seed=DEFAULT_SEED,
            alpha=10.0,
            wavelet=wavelet,
            iters=DEFAULT_ITERS,
        )
        _, score, ber, _ = _best_embedded_tile(wm_img, info)
        print(
            f"wavelet={wavelet:5s} -> PSNR: {compute_psnr(cover_bgr, wm_img):.2f} dB, "
            f"SSIM: {compute_ssim(cover_bgr, wm_img):.4f}, "
            f"NC: {score:.4f}, BER: {ber:.4f}"
        )

    base_wm, base_info = embed_watermark(
        cover_bgr,
        wm,
        seed=DEFAULT_SEED,
        alpha=10.0,
        wavelet=DEFAULT_WAVELET,
        iters=DEFAULT_ITERS,
    )
    print("\n--- Basic Attack Resilience ---")

    def report_attack(name, attacked_img, attacked_cover):
        _, score, ber, _ = search_watermark(attacked_img, base_info)
        detected = score >= DETECTION_THRESHOLD and ber <= MAX_BER
        result = "DETECTED" if detected else "NOT DETECTED"
        print(
            f"{name:28s} -> {result:12s} "
            f"| PSNR: {compute_psnr(attacked_cover, attacked_img):.2f} dB, "
            f"SSIM: {compute_ssim(attacked_cover, attacked_img):.4f}, "
            f"NC: {score:.4f}, BER: {ber:.4f}"
        )

    report_attack("No attack", base_wm, cover_bgr)

    # Compare same compression on marked img and cover
    for quality in (90, 70, 50, 30):
        jpg_img = jpeg_sample_test(base_wm, quality=quality)
        cover_jpg = jpeg_sample_test(cover_bgr, quality=quality)
        report_attack(
            f"JPEG compression Q={quality}",
            jpg_img,
            cover_jpg,
        )

    # Apply same random noise to both imgs
    rng = np.random.default_rng(DEFAULT_SEED)
    for sigma in (5, 10):
        noise = rng.normal(0, sigma, size=base_wm.shape)
        noisy_img = np.clip(
            base_wm.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)
        noisy_cover = np.clip(
            cover_bgr.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)
        report_attack(
            f"Gaussian noise sigma={sigma}",
            noisy_img,
            noisy_cover,
        )

    for kernel_size, sigma in ((3, 0.8), (5, 1.2)):
        blurred_img = cv2.GaussianBlur(
            base_wm,
            (kernel_size, kernel_size),
            sigma,
        )
        blurred_cover = cv2.GaussianBlur(
            cover_bgr,
            (kernel_size, kernel_size),
            sigma,
        )
        report_attack(
            f"Gaussian blur {kernel_size}x{kernel_size}",
            blurred_img,
            blurred_cover,
        )

    height, width = base_wm.shape[:2]
    # Crop same region from marked img and cover
    for retained in (0.90, 0.75, 0.60):
        crop_height = int(height * retained)
        crop_width = int(width * retained)
        top = (height - crop_height) // 2
        left = (width - crop_width) // 2
        cropped_img = base_wm[
            top:top + crop_height,
            left:left + crop_width,
        ]
        cropped_cover = cover_bgr[
            top:top + crop_height,
            left:left + crop_width,
        ]
        report_attack(
            f"Center crop {retained:.0%}",
            cropped_img,
            cropped_cover,
        )

    # Resize marked img and cover in same way
    for scale in (0.90, 0.75, 1.10, 1.25):
        scaled_width = max(1, int(width * scale))
        scaled_height = max(1, int(height * scale))
        interpolation = (
            cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        scaled_img = cv2.resize(
            base_wm,
            (scaled_width, scaled_height),
            interpolation=interpolation,
        )
        scaled_cover = cv2.resize(
            cover_bgr,
            (scaled_width, scaled_height),
            interpolation=interpolation,
        )
        direction = "Downscale" if scale < 1 else "Upscale"
        report_attack(
            f"{direction} to {scale:.0%}",
            scaled_img,
            scaled_cover,
        )


if __name__ == "__main__":
    folder = get_work_folder()
    wm = default_watermark()

    choice = input(
        "Do you want to embed a watermark? "
        "(y = embed, n = test for watermark, f = further tests) "
        f"[folder: '{folder.name}']: "
    ).strip().lower()

    if choice in ("y", "yes", "e", "embed"):
        img_name = input(
            f"Enter image name as it is saved in '{folder.name}': "
        ).strip()
        img_path = resolve_image_path(folder, img_name)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read cover image: {img_path}")

        wm_img, info = embed_watermark(
            img,
            wm,
            seed=DEFAULT_SEED,
            alpha=10.0,
            wavelet=DEFAULT_WAVELET,
            iters=DEFAULT_ITERS,
        )
        out_path, _ = save_watermarked_image(
            folder, img_path.name, wm_img, info
        )
        print(f"Saved watermarked image to: {out_path}")
        print(f"PSNR: {compute_psnr(img, wm_img):.2f} dB")
        print(f"SSIM: {compute_ssim(img, wm_img):.4f}")

    elif choice in ("n", "no", "t", "test"):
        img_name = input(
            f"Enter image name as it is saved in '{folder.name}': "
        ).strip()
        found, score, ber, has_meta, img_path = check_image_for_watermark(
            folder, img_name
        )
        status = "WATERMARK DETECTED" if found else "NO WATERMARK DETECTED"
        print(f"\nImage: {img_path.name}")
        print(f"Result: {status}")
        print(f"NC Score: {score:.4f} | BER: {ber:.4f}")
        if not has_meta:
            print("Note: No saved metadata found. Checked using default parameters.")

    elif choice in ("f", "further"):
        img_name = input(
            f"Enter image name as it is saved in '{folder.name}': "
        ).strip()
        img_path = resolve_image_path(folder, img_name)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read cover image: {img_path}")
        run_further_tests(img, wm)

    else:
        print(
            "Invalid selection. Please enter 'y' to embed, "
            "'n' to test for a watermark, or 'f' for further tests."
        )