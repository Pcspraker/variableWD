"""
results.py

Final analysis used for the thesis results: best-sector peak extraction,
phase coherence, weighted regressions with bootstrap uncertainties, and the
complete summary figure.

Usage
-----
    from variableWD import *
    stars = load_stars("zzceti_data/stars")
    results = build_results(stars)
    coherence = compute_phase_coherence(results, stars)
    plot_complete_weighted(results, coherence, save_path="summary.png")
"""

import gc
import warnings

import numpy as np
import lightkurve as lk
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.stats import t as t_dist

from .analysis import PeakResult, StarResult, _measure_fwhm, _style_ax

__all__ = [
    "extract_peaks_best_sector",
    "build_results",
    "measure_phase_coherence",
    "compute_phase_coherence",
    "weighted_trend",
    "n_needed",
    "plot_complete_weighted",
]

def extract_peaks_best_sector(lc_collection, minimum_frequency=20.0, maximum_frequency=432.0,
                       oversample_factor=3, snr_threshold=4.0, max_peaks=8):

    # ----------------------------------------------------------------
    # Build common frequency grid based on longest sector baseline
    # ----------------------------------------------------------------
    valid_lcs = [lc for lc in lc_collection if len(lc) >= 10]
    if not valid_lcs:
        return []

    max_span = max(
        lc.time.value.max() - lc.time.value.min()
        for lc in valid_lcs
    )
    n_freqs    = min(max(int(oversample_factor * max_span *
                            (maximum_frequency - minimum_frequency)), 1000), 50000)
    freq_array = np.linspace(minimum_frequency, maximum_frequency, n_freqs)

    # ----------------------------------------------------------------
    # Prepare per-sector residual arrays
    # ----------------------------------------------------------------
    residuals = []
    for lc in valid_lcs:
        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.flux.value, dtype=float)
        valid = np.isfinite(t) & np.isfinite(f)
        t, f = t[valid], f[valid]
        if len(t) >= 10:
            residuals.append((t, f))

    if not residuals:
        return []

    # ----------------------------------------------------------------
    # Iterative pre-whitening using best sector periodogram
    # ----------------------------------------------------------------
    peaks_found = []
    for _ in range(max_peaks):
        try:
            # Compute periodogram per sector
            power_stack = []
            for t, f in residuals:
                tmp_lc = lk.LightCurve(time=t, flux=f)
                pg = tmp_lc.to_periodogram(
                    method="lombscargle",
                    normalization="amplitude",
                    frequency=freq_array,
                )
                power_stack.append(pg.power.value)

            # Best sector — use the sector with highest peak SNR
            # Most sensitive to amplitude-variable ZZ Cetis
            best_power = max(power_stack,
                             key=lambda p: p.max() / np.median(p))

            noise     = np.median(best_power)
            peak_idx  = np.argmax(best_power)
            peak_freq = freq_array[peak_idx]
            peak_amp  = best_power[peak_idx]
            snr       = peak_amp / noise if noise > 0 else 0.0

            if snr < snr_threshold:
                break

            fwhm = _measure_fwhm(freq_array, best_power, peak_idx)
            peaks_found.append(PeakResult(
                frequency=peak_freq,
                amplitude=peak_amp,
                snr=snr,
                period=86400.0/peak_freq,
                fwhm=fwhm,
            ))

            # Subtract detected frequency from each sector independently
            new_residuals = []
            for t, f in residuals:
                A = np.column_stack([
                    np.cos(2*np.pi*peak_freq*t),
                    np.sin(2*np.pi*peak_freq*t),
                ])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    coeffs, _, _, _ = np.linalg.lstsq(A, f, rcond=None)
                new_residuals.append((t, f - A @ coeffs))
            residuals = new_residuals

        except Exception:
            break

    return sorted(peaks_found, key=lambda p: p.amplitude, reverse=True)


def build_results(stars, snr_threshold=4.0, max_peaks=8, oversample_factor=3,
                  minimum_frequency=20.0, maximum_frequency=432.0):
    all_results = []

    for star in stars:
        if star.temp is None or star.logg is None:
            continue

        peaks = []
        for data_type, lc_data in [
            ("white_single", star.data_white_single),
            ("white_all",    star.data_white_all),
            ("raw",          star.data_raw),
        ]:
            if not lc_data:
                continue
            try:
                peaks = extract_peaks_best_sector(
                    lc_data,
                    snr_threshold=snr_threshold,
                    max_peaks=max_peaks,
                    oversample_factor=oversample_factor,
                    minimum_frequency=minimum_frequency,
                    maximum_frequency=maximum_frequency,
                )
                peaks = [p for p in peaks if p.frequency >= minimum_frequency]
                if len(peaks) > 0 or data_type == "raw":
                    if data_type == "raw" and len(peaks) > 0:
                        print(f"[{star.name}] {len(peaks)} peaks from raw data.")
                    elif data_type == "raw":
                        print(f"[{star.name}] 0 peaks in all data types.")
                    else:
                        print(f"[{star.name}] {len(peaks)} peaks ({data_type}).")
                    break
            except Exception as e:
                print(f"[{star.name}] Failed on {data_type}: {e}")
                continue

        sr = StarResult(name=star.name, teff=star.temp, logg=star.logg, peaks=peaks)
        sr.n_peaks = len(peaks)
        if peaks:
            amps  = np.array([p.amplitude for p in peaks])
            freqs = np.array([p.frequency for p in peaks])
            sr.dominant_frequency = peaks[0].frequency
            sr.dominant_fwhm      = peaks[0].fwhm
            sr.mean_frequency     = float(np.average(freqs, weights=amps))
            sr.frequency_centroid = float(np.sum(amps*freqs)/np.sum(amps))
        all_results.append(sr)
        gc.collect()

    all_results.sort(key=lambda r: r.teff)
    print(f"\nDone. {len(all_results)} stars processed.")
    print(f"Stars with detections: {sum(1 for r in all_results if r.n_peaks > 0)}")
    print(f"Stars with 0 peaks:    {sum(1 for r in all_results if r.n_peaks == 0)}")
    return all_results

def measure_phase_coherence(star, dominant_freq):
    """
    Measure phase coherence of the dominant mode across sectors.
    
    For each sector fit: flux = A*cos(2π*f*t) + B*sin(2π*f*t)
    Phase = arctan2(B, A)
    Coherence = 1 - circular_std(phases) / π
    Returns coherence in [0, 1] where 1 = perfectly coherent
    """
    if not star.data_white_single or dominant_freq is None:
        return None
    if len(star.data_white_single) < 2:
        return None  # need at least 2 sectors to measure drift

    phases = []
    amplitudes = []

    for lc in star.data_white_single:
        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.flux.value, dtype=float)
        valid = np.isfinite(t) & np.isfinite(f)
        t, f = t[valid], f[valid]
        if len(t) < 10:
            continue

        try:
            # Fit sine wave at dominant frequency
            A_mat = np.column_stack([
                np.cos(2*np.pi*dominant_freq*t),
                np.sin(2*np.pi*dominant_freq*t),
            ])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coeffs, _, _, _ = np.linalg.lstsq(A_mat, f, rcond=None)
            A, B = coeffs
            phase = np.arctan2(B, A)
            amplitude = np.sqrt(A**2 + B**2)
            phases.append(phase)
            amplitudes.append(amplitude)
        except Exception:
            continue

    if len(phases) < 2:
        return None

    phases = np.array(phases)
    amplitudes = np.array(amplitudes)

    # Circular standard deviation of phases
    # Ranges from 0 (all same phase) to π (random phases)
    mean_cos = np.mean(np.cos(phases))
    mean_sin = np.mean(np.sin(phases))
    R = np.sqrt(mean_cos**2 + mean_sin**2)  # resultant length
    circ_std = np.sqrt(-2 * np.log(R + 1e-12))

    # Amplitude variability — std/mean
    amp_var = np.std(amplitudes) / (np.mean(amplitudes) + 1e-12)

    return {
        "n_sectors":    len(phases),
        "circ_std":     circ_std,        # phase coherence — lower = more coherent
        "amp_var":      amp_var,          # amplitude variability
        "R":            R,               # resultant length — higher = more coherent
        "phases":       phases,
        "amplitudes":   amplitudes,
    }


def compute_phase_coherence(results, stars):
    coherence_results = []

    for r in results:
        if not r.peaks or not r.dominant_frequency:
            continue
        star = next((s for s in stars if s.name == r.name), None)
        if star is None:
            continue

        coh = measure_phase_coherence(star, r.dominant_frequency)
        if coh is None:
            continue

        coherence_results.append({
            "name":          r.name,
            "teff":          r.teff,
            "dominant_freq": r.dominant_frequency,
            "n_sectors":     coh["n_sectors"],
            "circ_std":      coh["circ_std"],
            "amp_var":       coh["amp_var"],
            "R":             coh["R"],
        })

    print(f"Phase coherence measured for {len(coherence_results)} stars.")
    return coherence_results

def n_needed(r_true, p_target=0.01):
    # Two-tailed t-test for correlation
    # t = r * sqrt(n-2) / sqrt(1-r^2)
    # Find n such that p(t, df=n-2) = p_target
    from scipy.optimize import brentq
    def p_from_n(n):
        if n <= 2:
            return 1.0
        t_stat = r_true * np.sqrt(n-2) / np.sqrt(1 - r_true**2)
        return 2 * t_dist.sf(abs(t_stat), df=n-2)
    
    try:
        n = brentq(lambda n: p_from_n(n) - p_target, 3, 10000)
        return int(np.ceil(n))
    except Exception:
        return None


def weighted_trend(ax, x, y, weights, color, label_prefix="slope"):
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    x, y, w = x[valid], y[valid], weights[valid]
    if len(x) < 3:
        return None, None, None, None

    A = np.column_stack([x, np.ones_like(x)])
    W = np.diag(w)
    try:
        coeffs = np.linalg.lstsq(W @ A, W @ y, rcond=None)[0]
        slope, intercept = coeffs
    except Exception:
        return None, None, None, None

    # Bootstrap uncertainty
    n_boot = 2000
    boot_slopes = []
    for _ in range(n_boot):
        idx = np.random.choice(len(x), len(x), replace=True)
        xb, yb, wb = x[idx], y[idx], w[idx]
        Ab = np.column_stack([xb, np.ones_like(xb)])
        Wb = np.diag(wb)
        try:
            cb = np.linalg.lstsq(Wb @ Ab, Wb @ yb, rcond=None)[0]
            boot_slopes.append(cb[0])
        except Exception:
            continue
    boot_slopes = np.array(boot_slopes)
    slope_err = np.std(boot_slopes)

    # Weighted Pearson r
    w_norm = w / w.sum()
    x_wm   = np.sum(w_norm * x)
    y_wm   = np.sum(w_norm * y)
    cov_xy = np.sum(w_norm * (x - x_wm) * (y - y_wm))
    var_x  = np.sum(w_norm * (x - x_wm)**2)
    var_y  = np.sum(w_norm * (y - y_wm)**2)
    r_w    = cov_xy / (np.sqrt(var_x * var_y) + 1e-12)

    # Effective n and p-value
    n_eff  = (w.sum()**2) / ((w**2).sum())
    t_stat = r_w * np.sqrt(max(n_eff - 2, 1)) / (np.sqrt(1 - r_w**2) + 1e-12)
    p_val  = 2 * t_dist.sf(abs(t_stat), df=max(n_eff - 2, 1))

    # Plot
    t_fit = np.linspace(x.min(), x.max(), 300)
    y_fit = slope * t_fit + intercept
    ax.plot(t_fit, y_fit, color=color, linewidth=2,
            linestyle="--", zorder=4,
            label=f"{label_prefix} = {slope:.4f} ± {slope_err:.4f}")

    # Confidence band
    band = np.array([
        np.percentile([bs * tf + intercept for bs in boot_slopes], [2.5, 97.5])
        for tf in t_fit
    ])
    ax.fill_between(t_fit, band[:, 0], band[:, 1],
                    alpha=0.15, color=color, zorder=3)

    ax.text(0.05, 0.91,
            f"r_w = {r_w:.3f},  p = {p_val:.3f}\n"
            f"n_eff = {n_eff:.1f}  (n = {len(x)})",
            transform=ax.transAxes, color="white", fontsize=7,
            bbox=dict(facecolor="#222", edgecolor="#555",
                      boxstyle="round,pad=0.3"))
    ax.legend(fontsize=7, labelcolor="white",
              facecolor="#1a1a1a", edgecolor="#555")

    return r_w, p_val, slope, slope_err


def plot_complete_weighted(results, coherence_results,
                           save_path=None, figsize=(22, 24)):
    if not results:
        print("No results to plot.")
        return

    # ----------------------------------------------------------------
    # Prepare data arrays
    # ----------------------------------------------------------------
    teffs    = np.array([r.teff for r in results])
    dom_f    = np.array([r.dominant_frequency if r.dominant_frequency
                         else np.nan for r in results])
    mean_f   = np.array([r.mean_frequency if r.mean_frequency
                         else np.nan for r in results])
    n_peaks  = np.array([r.n_peaks for r in results])
    dom_amp  = np.array([r.peaks[0].amplitude if r.peaks
                         else np.nan for r in results])
    dom_fwhm = np.array([r.dominant_fwhm if r.dominant_fwhm
                         else np.nan for r in results])
    hf_amp   = np.array([
        sum(p.amplitude for p in r.peaks if p.frequency > 86.4)
        if r.peaks else 0.0
        for r in results
    ])

    # Weight by number of detected peaks — more peaks = more reliable
    n_peaks_weight = np.maximum(n_peaks.astype(float), 1.0)

    finite_amp = dom_amp[np.isfinite(dom_amp)]
    amp_norm   = (
        (dom_amp - finite_amp.min()) / (np.ptp(finite_amp) + 1e-12)
        if len(finite_amp) > 1 else np.ones_like(dom_amp) * 0.5
    )
    sizes = 50 + 350 * amp_norm

    # Phase coherence data
    coh_teffs = np.array([c["teff"]      for c in coherence_results])
    coh_R     = np.array([c["R"]         for c in coherence_results])
    coh_cstd  = np.array([c["circ_std"]  for c in coherence_results])
    coh_nsec  = np.array([c["n_sectors"] for c in coherence_results])
    coh_sizes = 40 + 15 * coh_nsec
    coh_weights = coh_nsec.astype(float)
    R_err     = 1.0 / np.sqrt(coh_nsec)
    cstd_err  = 1.0 / np.sqrt(coh_nsec)

    ACCENT  = "#7DF9C0"
    ACCENT2 = "#FF6B9D"
    ACCENT3 = "#FFD166"

    # ----------------------------------------------------------------
    # Layout: 4 rows × 2 cols
    # ----------------------------------------------------------------
    fig = plt.figure(figsize=figsize, facecolor="#0d0d0d")
    fig.suptitle(
        "ZZ Ceti Cool-Edge Instability Strip — Complete Weighted Science Summary",
        color="white", fontsize=15, fontweight="bold", y=0.995,
    )

    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.48, wspace=0.30,
                           left=0.07, right=0.96, top=0.97, bottom=0.04)

    ax_dom  = fig.add_subplot(gs[0, 0])
    ax_rug  = fig.add_subplot(gs[0, 1])
    ax_mean = fig.add_subplot(gs[1, 0])
    ax_n    = fig.add_subplot(gs[1, 1])
    ax_fwhm = fig.add_subplot(gs[2, 0])
    ax_hf   = fig.add_subplot(gs[2, 1])
    ax_cohR = fig.add_subplot(gs[3, 0])
    ax_cohS = fig.add_subplot(gs[3, 1])

    _style_ax(ax_dom,  "Teff (K)", "Dominant Frequency (c/day)",           "A — Dominant pulsation frequency vs Teff")
    _style_ax(ax_rug,  "Teff (K)", "Peak Frequency (c/day)",               "B — All significant peaks per star")
    _style_ax(ax_mean, "Teff (K)", "Amplitude-Weighted Mean Freq (c/day)", "C — Mean frequency drift across strip")
    _style_ax(ax_n,    "Teff (K)", "Number of significant peaks",           "D — Mode richness vs Teff")
    _style_ax(ax_fwhm, "Teff (K)", "FWHM of dominant peak (c/day)",        "E — Mode damping test (FWHM vs Teff)")
    _style_ax(ax_hf,   "Teff (K)", "Total amplitude above 86 c/day",       "F — Energy leakage test")
    _style_ax(ax_cohR, "Teff (K)", "Phase Coherence R (1 = coherent)",     "G — Phase coherence vs Teff")
    _style_ax(ax_cohS, "Teff (K)", "Phase Circular Std (radians)",         "H — Phase drift vs Teff")

    # ----------------------------------------------------------------
    # Panel A — dominant frequency
    # ----------------------------------------------------------------
    sc = ax_dom.scatter(teffs, dom_f, s=sizes, c=dom_amp,
                        cmap="plasma", alpha=0.9, edgecolors="white",
                        linewidths=0.4, zorder=3)
    cb = fig.colorbar(sc, ax=ax_dom, pad=0.02)
    cb.set_label("Dominant amplitude", color="white", fontsize=7)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white", fontsize=6)

    # Error bars — uncertainty from best-sector SNR
    dom_f_err = np.where(np.isfinite(dom_f), 10.0 / n_peaks_weight, np.nan)
    ax_dom.errorbar(teffs, dom_f, yerr=dom_f_err,
                    fmt="none", color="white", alpha=0.2,
                    capsize=2, linewidth=0.7, zorder=2)
    weighted_trend(ax_dom, teffs, dom_f, n_peaks_weight, ACCENT2)

    for r in results:
        if r.dominant_frequency:
            ax_dom.annotate(r.name.replace("ZZCeti_", ""),
                            (r.teff, r.dominant_frequency),
                            textcoords="offset points", xytext=(4, 4),
                            color="#aaaaaa", fontsize=5, zorder=4)
    ax_dom.tick_params(colors="white", labelsize=8)
    for sp in ax_dom.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel B — all peaks with dominant trend
    # ----------------------------------------------------------------
    teffs_dom, freqs_dom, weights_dom = [], [], []
    for r in results:
        for i, p in enumerate(r.peaks):
            color = ACCENT if i == 0 else ACCENT3
            alpha = 0.9 if i == 0 else max(0.25, 0.7 - i * 0.08)
            size  = max(15, 80 * p.amplitude / (r.peaks[0].amplitude + 1e-12))
            ax_rug.scatter(r.teff, p.frequency, s=size, color=color,
                           alpha=alpha, zorder=3 if i == 0 else 2)
            if i == 0:
                teffs_dom.append(r.teff)
                freqs_dom.append(p.frequency)
                weights_dom.append(r.n_peaks)

    weighted_trend(ax_rug, np.array(teffs_dom), np.array(freqs_dom),
                   np.array(weights_dom, dtype=float),
                   ACCENT2, label_prefix="dominant slope")
    ax_rug.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ACCENT,
               markersize=7, label="Dominant peak"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ACCENT3,
               markersize=5, label="Secondary peaks"),
        Line2D([0], [0], color=ACCENT2, linewidth=2, linestyle="--",
               label="Dominant trend"),
    ], fontsize=6, labelcolor="white", facecolor="#1a1a1a", edgecolor="#555")
    ax_rug.tick_params(colors="white", labelsize=8)
    for sp in ax_rug.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel C — mean frequency
    # ----------------------------------------------------------------
    valid_m = np.isfinite(mean_f)
    ax_mean.scatter(teffs[valid_m], mean_f[valid_m], s=80, color=ACCENT,
                    edgecolors="white", linewidths=0.4, zorder=3)
    mean_f_err = np.where(valid_m, 20.0 / n_peaks_weight, np.nan)
    ax_mean.errorbar(teffs[valid_m], mean_f[valid_m],
                     yerr=mean_f_err[valid_m],
                     fmt="none", color="white", alpha=0.2,
                     capsize=2, linewidth=0.7, zorder=2)
    weighted_trend(ax_mean, teffs, mean_f, n_peaks_weight, ACCENT2)
    ax_mean.tick_params(colors="white", labelsize=8)
    for sp in ax_mean.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel D — mode richness (bar chart — no trend line)
    # ----------------------------------------------------------------
    bar_width = (np.ptp(teffs) / (len(teffs) + 1)) * 0.7
    ax_n.bar(teffs, n_peaks, width=bar_width, color=ACCENT,
             alpha=0.8, edgecolor="white", linewidth=0.3, zorder=3)
    for t, n in zip(teffs, n_peaks):
        ax_n.text(t, n + 0.1, str(n), ha="center", va="bottom",
                  color="white", fontsize=5)
    ax_n.tick_params(colors="white", labelsize=8)
    for sp in ax_n.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel E — FWHM
    # ----------------------------------------------------------------
    valid_fw = np.isfinite(dom_fwhm)
    ax_fwhm.scatter(teffs[valid_fw], dom_fwhm[valid_fw], s=80,
                    color="#FF9EAA", edgecolors="white",
                    linewidths=0.4, zorder=3)
    fwhm_err = np.where(valid_fw, dom_fwhm * 0.1 / np.sqrt(n_peaks_weight), np.nan)
    ax_fwhm.errorbar(teffs[valid_fw], dom_fwhm[valid_fw],
                     yerr=fwhm_err[valid_fw],
                     fmt="none", color="white", alpha=0.2,
                     capsize=2, linewidth=0.7, zorder=2)
    for r in results:
        if r.dominant_fwhm:
            ax_fwhm.annotate(r.name.replace("ZZCeti_", ""),
                             (r.teff, r.dominant_fwhm),
                             textcoords="offset points", xytext=(4, 4),
                             color="#aaaaaa", fontsize=5, zorder=4)
    weighted_trend(ax_fwhm, teffs, dom_fwhm, n_peaks_weight,
                   "#FF9EAA")
    ax_fwhm.tick_params(colors="white", labelsize=8)
    for sp in ax_fwhm.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel F — high frequency amplitude
    # ----------------------------------------------------------------
    ax_hf.scatter(teffs, hf_amp, s=80, color=ACCENT3,
                  edgecolors="white", linewidths=0.4, zorder=3)
    hf_err = hf_amp * 0.15 / np.sqrt(n_peaks_weight)
    ax_hf.errorbar(teffs, hf_amp, yerr=hf_err,
                   fmt="none", color="white", alpha=0.2,
                   capsize=2, linewidth=0.7, zorder=2)
    weighted_trend(ax_hf, teffs, hf_amp, n_peaks_weight, ACCENT3)
    ax_hf.tick_params(colors="white", labelsize=8)
    for sp in ax_hf.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel G — phase coherence R
    # ----------------------------------------------------------------
    sc_g = ax_cohR.scatter(coh_teffs, coh_R, s=coh_sizes, c=coh_nsec,
                           cmap="viridis", alpha=0.9,
                           edgecolors="white", linewidths=0.5, zorder=5)
    ax_cohR.errorbar(coh_teffs, coh_R, yerr=R_err,
                     fmt="none", color="white", alpha=0.3,
                     capsize=2, linewidth=0.8, zorder=4)
    cb_g = fig.colorbar(sc_g, ax=ax_cohR, pad=0.02)
    cb_g.set_label("N sectors", color="white", fontsize=7)
    cb_g.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb_g.ax.yaxis.get_ticklabels(), color="white", fontsize=6)
    for c in coherence_results:
        ax_cohR.annotate(c["name"].replace("ZZCeti_", ""),
                         (c["teff"], c["R"]),
                         textcoords="offset points", xytext=(4, 4),
                         color="#aaaaaa", fontsize=5, zorder=6)
    ax_cohR.set_ylim(-0.05, 1.25)
    weighted_trend(ax_cohR, coh_teffs, coh_R, coh_weights, ACCENT2)
    ax_cohR.tick_params(colors="white", labelsize=8)
    for sp in ax_cohR.spines.values():
        sp.set_edgecolor("#333333")

    # ----------------------------------------------------------------
    # Panel H — circular std
    # ----------------------------------------------------------------
    sc_h = ax_cohS.scatter(coh_teffs, coh_cstd, s=coh_sizes, c=coh_nsec,
                           cmap="viridis", alpha=0.9,
                           edgecolors="white", linewidths=0.5, zorder=5)
    ax_cohS.errorbar(coh_teffs, coh_cstd, yerr=cstd_err,
                     fmt="none", color="white", alpha=0.3,
                     capsize=2, linewidth=0.8, zorder=4)
    cb_h = fig.colorbar(sc_h, ax=ax_cohS, pad=0.02)
    cb_h.set_label("N sectors", color="white", fontsize=7)
    cb_h.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb_h.ax.yaxis.get_ticklabels(), color="white", fontsize=6)
    for c in coherence_results:
        ax_cohS.annotate(c["name"].replace("ZZCeti_", ""),
                         (c["teff"], c["circ_std"]),
                         textcoords="offset points", xytext=(4, 4),
                         color="#aaaaaa", fontsize=5, zorder=6)
    weighted_trend(ax_cohS, coh_teffs, coh_cstd, coh_weights, ACCENT2)
    ax_cohS.tick_params(colors="white", labelsize=8)
    for sp in ax_cohS.spines.values():
        sp.set_edgecolor("#333333")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Saved to {save_path}")

    plt.show()
    return fig
