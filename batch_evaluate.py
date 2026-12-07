from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watermark as wm_mod

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def build_attacks(base_wm, cover_bgr, seed=wm_mod.DEFAULT_SEED):
    """Return list of (attack_name, attacked_wm_bgr, attacked_cover_bgr)."""
    attacks = [("No attack", base_wm, cover_bgr)]

    for q in (90, 70, 50, 30):
        attacks.append((
            f"JPEG Q={q}",
            wm_mod.jpeg_sample_test(base_wm, quality=q),
            wm_mod.jpeg_sample_test(cover_bgr, quality=q),
        ))

    rng = np.random.default_rng(seed)
    for sigma in (5, 10):
        noise = rng.normal(0, sigma, size=base_wm.shape)
        noisy_wm = np.clip(base_wm.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        noisy_cov = np.clip(cover_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        attacks.append((f"Noise σ={sigma}", noisy_wm, noisy_cov))

    for ksize, sigma in ((3, 0.8), (5, 1.2)):
        attacks.append((
            f"Blur {ksize}x{ksize}",
            cv2.GaussianBlur(base_wm, (ksize, ksize), sigma),
            cv2.GaussianBlur(cover_bgr, (ksize, ksize), sigma),
        ))

    h, w = base_wm.shape[:2]
    for retained in (0.90, 0.75, 0.60):
        ch, cw = int(h * retained), int(w * retained)
        top, left = (h - ch) // 2, (w - cw) // 2
        attacks.append((
            f"Crop {int(retained * 100)}%",
            base_wm[top:top + ch, left:left + cw],
            cover_bgr[top:top + ch, left:left + cw],
        ))

    for scale in (0.90, 0.75, 1.10, 1.25):
        sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        label = f"Down {int(scale * 100)}%" if scale < 1 else f"Up {int(scale * 100)}%"
        attacks.append((
            label,
            cv2.resize(base_wm, (sw, sh), interpolation=interp),
            cv2.resize(cover_bgr, (sw, sh), interpolation=interp),
        ))

    return attacks


def run_batch(
    input_dir="dataset_30",
    output_csv="results_30_images.csv",
    alpha=10.0,
    wavelet=wm_mod.DEFAULT_WAVELET,
):
    img_dir = Path(input_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_files:
        raise ValueError(f"No images found in {img_dir.resolve()}")

    wm_pattern = wm_mod.default_watermark()
    rows = []

    for idx, img_path in enumerate(image_files, start=1):
        cover = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if cover is None:
            print(f"[{idx}/{len(image_files)}] Skipping unreadable image: {img_path.name}")
            continue

        h, w = cover.shape[:2]
        if h < wm_mod.TILE_SIZE or w < wm_mod.TILE_SIZE:
            print(
                f"[{idx}/{len(image_files)}] Skipping {img_path.name} "
                f"({w}x{h} < {wm_mod.TILE_SIZE}x{wm_mod.TILE_SIZE})"
            )
            continue

        base_wm, base_info = wm_mod.embed_watermark(
            cover,
            wm_pattern,
            seed=wm_mod.DEFAULT_SEED,
            alpha=alpha,
            wavelet=wavelet,
            iters=wm_mod.DEFAULT_ITERS,
        )
        clean_psnr = wm_mod.compute_psnr(cover, base_wm)
        clean_ssim = wm_mod.compute_ssim(cover, base_wm)

        for attack_name, atk_wm, atk_cov in build_attacks(base_wm, cover):
            _, score, ber, _ = wm_mod.search_watermark(atk_wm, base_info)
            detected = int(
                score >= wm_mod.DETECTION_THRESHOLD and ber <= wm_mod.MAX_BER
            )
            rows.append({
                "image": img_path.name,
                "attack": attack_name,
                "clean_psnr_db": round(clean_psnr, 4),
                "clean_ssim": round(clean_ssim, 4),
                "attack_psnr_db": round(wm_mod.compute_psnr(atk_cov, atk_wm), 4),
                "attack_ssim": round(wm_mod.compute_ssim(atk_cov, atk_wm), 4),
                "nc": round(score, 4),
                "ber": round(ber, 4),
                "detected": detected,
            })

        print(f"[{idx}/{len(image_files)}] Evaluated {img_path.name}")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved {len(df)} evaluation rows to {output_csv}")
    return df


def plot_results(df: pd.DataFrame, out_dir="plots"):
    plots_path = Path(out_dir)
    plots_path.mkdir(exist_ok=True)

    summary = df.groupby("attack", sort=False).agg(
        mean_nc=("nc", "mean"),
        std_nc=("nc", "std"),
        mean_ber=("ber", "mean"),
        std_ber=("ber", "std"),
        detection_rate=("detected", lambda s: 100.0 * s.mean()),
    ).reset_index()

    x = np.arange(len(summary))

    # 1. Mean NC and BER across attacks
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.bar(x, summary["mean_nc"], yerr=summary["std_nc"], capsize=4)
    ax1.axhline(wm_mod.DETECTION_THRESHOLD, linestyle="--", label="NC Threshold (0.50)")
    ax1.set_ylabel("Mean NC")
    ax1.set_ylim(0, 1.1)
    ax1.set_title(f"Watermark Robustness Across {df['image'].nunique()} Images")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, summary["mean_ber"], yerr=summary["std_ber"], capsize=4)
    ax2.axhline(wm_mod.MAX_BER, linestyle="--", label="Max BER Threshold (0.30)")
    ax2.set_ylabel("Mean BER")
    ax2.set_ylim(0, max(0.5, (summary["mean_ber"] + summary["std_ber"].fillna(0)).max() * 1.15))
    ax2.set_xticks(x)
    ax2.set_xticklabels(summary["attack"], rotation=35, ha="right")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    nc_ber_file = plots_path / "attack_nc_ber.png"
    plt.savefig(nc_ber_file, dpi=200)
    plt.close(fig)

    # 2. Detection rate (%) across attacks
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(x, summary["detection_rate"])
    ax.set_ylabel("Detection Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Detection Rate Across {df['image'].nunique()} Images")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["attack"], rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    det_file = plots_path / "attack_detection_rate.png"
    plt.savefig(det_file, dpi=200)
    plt.close(fig)

    print(f"Saved charts to: {nc_ber_file} and {det_file}")

# ... existing plot_results(df, out_dir="plots") function ends here ...


def save_summary_table(df: pd.DataFrame, out_dir="plots", csv_path="summary_table_30_images.csv"):
    """Generate a clean summary table (CSV + PNG) matching the report format across all 30 images."""
    plots_path = Path(out_dir)
    plots_path.mkdir(exist_ok=True)

    summary = df.groupby("attack", sort=False).agg(
        psnr=("attack_psnr_db", "mean"),
        ssim=("attack_ssim", "mean"),
        nc=("nc", "mean"),
        ber=("ber", "mean"),
        det_rate=("detected", lambda s: 100.0 * s.mean()),
    ).reset_index()

    table_df = pd.DataFrame({
        "Attack": summary["attack"],
        "PSNR": summary["psnr"].map(lambda v: f"{v:.2f} dB"),
        "SSIM": summary["ssim"].map(lambda v: f"{v:.4f}"),
        "NC": summary["nc"].map(lambda v: f"{v:.4f}"),
        "BER": summary["ber"].map(lambda v: f"{v:.4f}"),
        "DETECTED": summary.apply(
            lambda r: f"YES ({r['det_rate']:.0f}%)"
            if r["nc"] >= wm_mod.DETECTION_THRESHOLD and r["ber"] <= wm_mod.MAX_BER
            else f"NO ({r['det_rate']:.0f}%)",
            axis=1,
        ),
    })

    table_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(9.5, 0.45 * (len(table_df) + 1.5)))
    ax.axis("off")

    tbl = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.55)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.get_text().set_weight("bold")
            cell.set_facecolor("#F2F2F2")

    plt.tight_layout()
    img_out = plots_path / "results_summary_table.png"
    plt.savefig(img_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary table to {csv_path} and {img_out}")


if __name__ == "__main__":
    results_df = run_batch()
    plot_results(results_df)
    save_summary_table(results_df)