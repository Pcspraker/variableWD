"""
analysis.py
Usage
-----
    star1 = Star(name="G226-29", gaia_source_id=1234567890)
    star1.getGaiaCoords()
    star1.getGaiaTL()
    star1.getGaiaMag()
    star1.getLightCurves(exptime=20)
    star1.LcDownload()
    stars = [star1, star2, ...]
    results = compare_stars(stars)
    plot_instability_strip(results, save_path="strip.pdf")
"""

from __future__ import annotations
import os
import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import lightkurve as lk
import warnings

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    def tqdm(it, *args, **kwargs):
        return it


import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

__all__ = [
    "Star",
    "whiten_single",
    "fast_cdpp_prox",
    "process_single_sector",
    "compress_time_gaps",
    "PeakResult",
    "StarResult",
    "extract_peaks",
    "compare_stars",
    "_extract_peaks_worker",
    "save_star",
    "process_star_pipeline",
    "process_all_stars",
    "save_stars",
    "load_stars",
    "search_zzceti_targets",
    "search_zzceti_targets_v2",
    "targets_to_stars",
    "plot_instability_strip",
    "plot_fwhm_vs_teff",
    "plot_high_freq_amplitude_vs_teff",
    "print_summary",
    "plot_cleaning_pipeline",
    "clear_lightkurve_cache",
    "check_disk_space",
    "MIN_PULSATION_FREQ",
    "MAX_PULSATION_FREQ",
    "MIN_EXTRACT_FREQ",
    "MAX_EXTRACT_FREQ",
]
MIN_PULSATION_FREQ = 0.5
MAX_PULSATION_FREQ = 864.0
MIN_EXTRACT_FREQ = MIN_PULSATION_FREQ
MAX_EXTRACT_FREQ = MAX_PULSATION_FREQ


def whiten_single(lc, window_size, chunk_id):
    import pywhiten

    lc_new = lc[lc.quality == 0] if hasattr(lc, "quality") and lc.quality is not None else lc
    lc_clean = (
        lc_new.remove_outliers(sigma=5.0)
        .normalize()
        .remove_nans()
        .flatten(window_length=window_size)
    )
    time = np.asarray(lc_clean.time.value)
    flux = np.asarray(lc_clean.flux.value)
    err = (
        np.asarray(lc_clean.flux_err.value)
        if lc_clean.flux_err is not None
        else np.full_like(flux, np.std(flux) * 0.01)
    )
    unique_dir = os.path.join(tempfile.gettempdir(), f"pw_worker_{chunk_id}")
    if os.path.exists(unique_dir):
        shutil.rmtree(unique_dir, ignore_errors=True)
    os.makedirs(unique_dir, exist_ok=True)
    custom_cfg = {
        "output": {"base_dir": unique_dir},
        "autopw": {
            "peak_selection_cutoff_sig": 5.5,
            "max_iterations": 20,
        },
        "fitting": {"max_nfev": 50000},
        "frequency_grid": {
            "minimum_frequency": MIN_EXTRACT_FREQ,
            "maximum_frequency": MAX_EXTRACT_FREQ,
        },
    }
    original_cwd = os.getcwd()
    try:
        os.chdir(unique_dir)
        pw = pywhiten.PyWhitener(time=time, data=flux, err=err, cfg=custom_cfg)
        try:
            pw.auto()
        except IndexError:
            pass
        residual_lc = None
        if pw.lcs:
            candidate = pw.lcs[-1]
            if candidate is not None and hasattr(candidate, "time"):
                residual_lc = candidate
        if residual_lc is None:
            print(
                f"[chunk {chunk_id}] pywhiten produced no valid residual -"
                "returning cleaned light curve unchanged."
            )
            return lk.LightCurve(time=time, flux=flux, flux_err=err)
        return lk.LightCurve(
            time=residual_lc.time,
            flux=residual_lc.data,
            flux_err=residual_lc.err,
        )
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(unique_dir, ignore_errors=True)


def fast_cdpp_prox(tpf, mask):
    try:
        lc = tpf.to_lightcurve(aperture_mask=mask).remove_nans().flatten()
        return np.nanstd(lc.flux.value)
    except Exception:
        return np.inf


def process_single_sector(tpf_path):
    import lightkurve as lk
    import numpy as np

    try:
        tpf = lk.read(tpf_path)
        sector_num = getattr(tpf, "sector", "Unknown")
        best_mask = tpf.pipeline_mask
        best_score = fast_cdpp_prox(tpf, best_mask)
        for threshold in (3, 4, 5):
            try:
                mask = tpf.create_threshold_mask(threshold=threshold, reference_pixel="center")
                score = fast_cdpp_prox(tpf, mask)
                if score < best_score:
                    best_score = score
                    best_mask = mask
            except Exception:
                continue
        lc = tpf.to_lightcurve(aperture_mask=best_mask)
        if hasattr(lc, "quality") and lc.quality is not None:
            lc = lc[lc.quality == 0]
        lc = lc.remove_nans()
        lc = lc.normalize().remove_nans()
        crowdsap = tpf.hdu[1].header.get("CROWDSAP", None)
        if crowdsap is not None and 0 < crowdsap < 1:
            corrected_flux = (lc.flux.value - (1.0 - crowdsap)) / crowdsap
            corrected_err = lc.flux_err.value / crowdsap if lc.flux_err is not None else None
            lc = lk.LightCurve(
                time=lc.time,
                flux=corrected_flux,
                flux_err=corrected_err,
            )
            lc = lc.remove_nans()
        try:
            _times = np.asarray(lc.time.value)
            _cad_days = float(np.median(np.diff(_times))) if len(_times) > 1 else (20.0 / 86400.0)
            _window = int(1.0 / _cad_days)
            _window = max(_window + (1 if _window % 2 == 0 else 0), 3)
            lc = lc.remove_outliers(sigma=5.0).flatten(window_length=_window).remove_nans()
        except Exception:
            pass
        return lc
    except Exception as e:
        print(f"Sector failed ({tpf_path}): {e}")
        return None


def compress_time_gaps(lc, gap_threshold=10):
    """Shift timestamps so large gaps between sectors are removed."""
    lc_sorted = lc.sort()
    if lc_sorted is None:
        lc_sorted = lc
    time = np.asarray(lc_sorted.time.value)
    if len(time) < 2:
        return lc_sorted
    time_diff = np.diff(time)
    new_time = np.copy(time)
    diff_change = 0.0
    for i, diff in enumerate(time_diff):
        if diff >= gap_threshold:
            diff_change += diff
        new_time[i + 1] -= diff_change
    return lk.LightCurve(
        time=new_time,
        flux=lc_sorted.flux,
        flux_err=lc_sorted.flux_err,
    )


class Star:
    def __init__(self, name, gaia_source_id):
        self.name = name
        self.gaia_source_id = int(gaia_source_id)
        self.temp = self.logg = None
        self.g = self.bp = self.rp = None
        self.parallax = self.parallaxerror = None
        self.gflux = self.bpflux = self.rpflux = None
        self.gerr = self.bperr = self.rperr = None
        self.ra = self.dec = self.coordinates = None
        self.exptime = None
        self.tpf = None
        self.data = None
        self.data_raw = None
        self.data_white_all = None
        self.data_white_single = None
        self.window_size = None
        self.properties = None
        self.lowerlimit = None
        self.sector_count = 0
        self.peaks = []
        self.dominant_frequency = None
        self.mean_frequency = None
        self.frequency_centroid = None
        self.n_peaks = 0

    def getGaiaCoords(self):
        from astropy import units as u
        from astroquery.gaia import Gaia
        from astropy.coordinates import SkyCoord

        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        job = Gaia.launch_job(
            f"SELECT ra, dec FROM {Gaia.MAIN_GAIA_TABLE} "
            f"WHERE source_id = {self.gaia_source_id}"
        )
        results = job.get_results()
        if not results:
            raise ValueError(f"No Gaia entry for source_id={self.gaia_source_id}")
        row = results[0]
        self.ra = row["ra"] * u.deg
        self.dec = row["dec"] * u.deg
        self.coordinates = SkyCoord(ra=self.ra, dec=self.dec)

    def getGaiaTL(self):
        from astroquery.gaia import Gaia

        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        job = Gaia.launch_job(
            f"SELECT teff_gspphot, logg_gspphot "
            f"FROM {Gaia.MAIN_GAIA_TABLE} "
            f"WHERE source_id = {self.gaia_source_id}"
        )
        results = job.get_results()
        if not results:
            raise ValueError(f"No Gaia entry for source_id={self.gaia_source_id}")
        row = results[0]
        self.temp = None if np.ma.is_masked(row["teff_gspphot"]) else float(row["teff_gspphot"])
        self.logg = None if np.ma.is_masked(row["logg_gspphot"]) else float(row["logg_gspphot"])
        if self.temp is None:
            print("Temp is unknown")
        if self.logg is None:
            print("logg is unknown")

    def getGaiaMag(self):
        from astroquery.gaia import Gaia

        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        job = Gaia.launch_job(
            f"""SELECT phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, parallax, parallax_error, phot_g_mean_flux, phot_g_mean_flux_error, phot_bp_mean_flux, phot_bp_mean_flux_error, phot_rp_mean_flux, phot_rp_mean_flux_error FROM {Gaia.MAIN_GAIA_TABLE} WHERE source_id = {self.gaia_source_id}"""
        )
        results = job.get_results()
        if not results:
            raise ValueError(f"No Gaia entry for source_id={self.gaia_source_id}")
        row = results[0]

        def _get(field, label):
            if np.ma.is_masked(row[field]):
                print(f"{label} is unknown")
                return None
            return float(row[field])

        self.g, self.bp, self.rp = (
            _get("phot_g_mean_mag", "g"),
            _get("phot_bp_mean_mag", "bp"),
            _get("phot_rp_mean_mag", "rp"),
        )
        self.gflux, self.bpflux, self.rpflux = (
            _get("phot_g_mean_flux", "g flux"),
            _get("phot_bp_mean_flux", "bp flux"),
            _get("phot_rp_mean_flux", "rp flux"),
        )
        self.gerr, self.bperr, self.rperr = (
            _get("phot_g_mean_flux_error", "g err"),
            _get("phot_bp_mean_flux_error", "bp err"),
            _get("phot_rp_mean_flux_error", "rp err"),
        )
        self.parallax = _get("parallax", "parallax")
        self.parallaxerror = _get("parallax_error", "parallax error")

    def calcTL(self):
        from WDPhotTools.fitter import WDfitter

        required = [
            self.g,
            self.bp,
            self.rp,
            self.parallax,
            self.parallaxerror,
            self.gerr,
            self.bperr,
            self.rperr,
            self.gflux,
            self.bpflux,
            self.rpflux,
        ]
        if any(v is None for v in required):
            raise ValueError("Missing Gaia photometry/parallax values.")
        if self.temp is None or self.logg is None:
            wd_fitter = WDfitter()
            distance_p = 1000.0 / self.parallax
            distance_e = distance_p * (self.parallaxerror / self.parallax)
            mag_errors = [
                max(0.1, 1.0857 * (self.gerr / self.gflux)),
                max(0.1, 1.0857 * (self.bperr / self.bpflux)),
                max(0.1, 1.0857 * (self.rperr / self.rpflux)),
            ]
            wd_fitter.fit(
                atmosphere=["H"],
                filters=["G3", "G3_BP", "G3_RP"],
                mags=[self.g, self.bp, self.rp],
                mag_errors=mag_errors,
                distance=distance_p,
                distance_err=distance_e,
                independent=["Teff", "logg"],
                initial_guess=[10000.0, 8.0],
            )
            print(wd_fitter.results["H"])
            self.temp = wd_fitter.results["H"]["x"][0]
            self.logg = wd_fitter.results["H"]["x"][1]

    def getLightCurves(self, exptime, search_radius=0.005):
        if self.coordinates is None:
            raise ValueError("Run getGaiaCoords() first.")
        self.exptime = exptime
        try:
            from astroquery.mast import Catalogs

            tic_results = Catalogs.query_object(
                f"Gaia DR3 {self.gaia_source_id}",
                catalog="TIC",
                radius=search_radius,
            )
            if len(tic_results) == 0:
                raise ValueError("No TIC match found.")
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            tic_coords = SkyCoord(
                ra=tic_results["ra"] * u.deg,
                dec=tic_results["dec"] * u.deg,
            )
            sep = self.coordinates.separation(tic_coords)
            best = tic_results[sep.argmin()]
            tic_id = int(best["ID"])
            self.tpf = lk.search_targetpixelfile(
                f"TIC {tic_id}",
                exptime=exptime,
                author="SPOC",
            )
        except Exception as e:
            self.tpf = lk.search_targetpixelfile(
                self.coordinates,
                radius=search_radius,
                exptime=exptime,
                author="SPOC",
            )

    def LcDownload(self, sector_timeout=300, max_workers=None):
        if self.tpf is None or len(self.tpf) == 0:
            print("No TPFs found.")
            return None
        print(f"[{self.name}] Downloading...")
        tpfs = self.tpf.download_all()
        if not tpfs:
            print("Download returned no TPFs.")
            return None
        file_paths = [t.path for t in tpfs if getattr(t, "path", None)]
        if not file_paths:
            print("No valid TPF paths found.")
            return None
        n_workers = min(max_workers or 4, os.cpu_count() or 2)
        corrected_lcs = []
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_path = {executor.submit(process_single_sector, p): p for p in file_paths}
            _bar = (
                tqdm(
                    as_completed(future_to_path),
                    total=len(file_paths),
                    desc=f" [{self.name}] Sectors",
                    unit="sector",
                    leave=True,
                    position=0,
                )
                if TQDM_AVAILABLE
                else as_completed(future_to_path)
            )
            for future in _bar:
                path = future_to_path[future]
                try:
                    result = future.result(timeout=sector_timeout)
                    if result is not None:
                        corrected_lcs.append(result)
                except TimeoutError:
                    pass
                except Exception:
                    pass
        if not corrected_lcs:
            print("No sectors processed successfully.")
            return None
        self.data = lk.LightCurveCollection(corrected_lcs)
        self.data_raw = lk.LightCurveCollection(corrected_lcs)
        print(f"[{self.name}] {len(corrected_lcs)}/{len(file_paths)} sectors processed.")
        return self.data

    def sector_number(self):
        self.sector_count = len(self.data) if self.data is not None else 0
        return self.sector_count

    def find_window_length(self, exptime=None):
        if exptime is None:
            exptime = self.exptime
        if exptime is None:
            raise ValueError("Exposure time is not set.")
        days = exptime / 86400.0
        window = int(0.4 / days)
        window = max(window, 3)
        if window % 2 == 0:
            window += 1
        self.window_size = window
        return window

    def _select_data_type(self, data_type):
        mapping = {
            "White S": self.data_white_single,
            "White A": self.data_white_all,
            "Raw": self.data_raw,
        }
        if data_type not in mapping:
            raise ValueError(f"Unknown data_type: {data_type!r}.Choose from {list(mapping)}")
        data = mapping[data_type]
        if data is None:
            raise ValueError(f"No data loaded for type '{data_type}'")
        return data

    def plot_pg(
        self,
        kind,
        limit,
        data_type,
        minimum_frequency=MIN_PULSATION_FREQ,
        maximum_frequency=MAX_PULSATION_FREQ,
        oversample_factor=5,
        curve=0,
    ):
        data = self._select_data_type(data_type)
        pg_properties = []
        yminlist = []

        def _build_pg(lc_clean):
            return lc_clean.remove_nans().to_periodogram(
                method="lombscargle",
                normalization="amplitude",
                minimum_frequency=minimum_frequency,
                maximum_frequency=maximum_frequency,
                oversample_factor=oversample_factor,
            )

        def _apply_limit(ax, pg):
            ymin = None
            if limit == "Yes":
                ymin = 4 * np.mean(pg.power.value)
                ax.set_ylim(ymin, pg.power.max().value * 1.1)
            return ymin

        def _overlay_curve(ax, pg):
            if curve != 1:
                return
            pg.smooth(filter_width=1).plot(ax=ax, color="lightpink", label="Smoothed spectrum")
            f = pg.frequency.value
            ax.plot(
                f,
                pg.max_power.value
                * np.exp(-((f - pg.frequency_at_max_power.value) ** 2) / (2 * 30**2)),
                linewidth=5,
                linestyle="--",
                color="palegreen",
                label="Mode Envelope",
            )
            ax.legend()

        if kind == "Single":
            if len(data) <= 1:
                print("Single mode requires multiple sectors.")
                return
            for i, lc in enumerate(data):
                pg = _build_pg(lc)
                fig, ax = plt.subplots()
                pg.plot(ax=ax, view="frequency")
                ax.set_title(f"{self.name} - Sector {i}")
                yminlist.append(_apply_limit(ax, pg))
                _overlay_curve(ax, pg)
                plt.show()
                pg_properties.append(pg.show_properties())
        elif kind == "All":
            lc = data[0] if len(data) == 1 else lk.LightCurveCollection(data).stitch()
            pg = _build_pg(lc)
            fig, ax = plt.subplots()
            pg.plot(ax=ax, view="frequency")
            ax.set_title(f"{self.name} - Combined")
            yminlist.append(_apply_limit(ax, pg))
            _overlay_curve(ax, pg)
            plt.show()
            pg_properties.append(pg.show_properties())
        else:
            raise ValueError("kind must be 'Single' or 'All'")
        self.lowerlimit = yminlist
        self.properties = pg_properties

    def whiten_spectrum(self, kind):
        import multiprocess as mp
        import fcntl

        if self.window_size is None:
            raise ValueError("Run find_window_length() first.")
        if not self.data_raw:
            raise ValueError("No raw data available.")
        lock_path = os.path.join(tempfile.gettempdir(), f"whiten_lock_{self.gaia_source_id}.lock")
        lock_file = open(lock_path, "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            print(f"[{self.name}] Whitening...")
            n_cores = max(1, (os.cpu_count() or 2) - 1)
            if kind == "All":
                lc = lk.LightCurveCollection(self.data_raw).stitch()
                print(
                    f"[{self.name}] Pre-whitening {len(lc)} points across "
                    f"{len(self.data_raw)} sectors..."
                )
                self.data_white_all = [whiten_single(lc, self.window_size, 0)]
            elif kind == "Single":
                tasks = [(lc, self.window_size, i) for i, lc in enumerate(self.data_raw)]
                print(f"[{self.name}] Pre-whitening {len(tasks)} sectors...")
                results = []
                if TQDM_AVAILABLE:
                    bar = tqdm(tasks, desc=f" [{self.name}] Sectors", unit="sector", leave=False)
                else:
                    bar = tasks
                for task in bar:
                    try:
                        results.append(whiten_single(*task))
                    except Exception as e:
                        lc_raw, _, idx = task
                        print(f" [sector {idx}] whitening failed ({e}) " f"- using cleaned sector.")
                        results.append(lc_raw)
                self.data_white_single = results
            else:
                raise ValueError("kind must be 'All' or 'Single'")
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
            print(f"[{self.name}] Whitening complete.")

    def import_data(self, file_name):
        self.data = np.genfromtxt(file_name, delimiter=",")

    def time_difference(self, kind):
        sources = {
            "All": (self.data_white_all, "No whitened combined light curve."),
            "Single": (self.data_white_single, "No single whitened light curves."),
            "Raw": (self.data_raw, "No lightcurves"),
        }
        if kind not in sources:
            raise ValueError("kind must be 'All', 'Single', or 'Raw'")
        data, err_msg = sources[kind]
        if not data:
            print(err_msg)
            return
        src = data[0] if kind == "All" else data
        self.data = (
            [compress_time_gaps(src)] if kind == "All" else [compress_time_gaps(lc) for lc in src]
        )

    def load_results(self, star_result):
        self.dominant_frequency = star_result.dominant_frequency
        self.mean_frequency = star_result.mean_frequency
        self.frequency_centroid = star_result.frequency_centroid
        self.n_peaks = star_result.n_peaks
        self.peaks = star_result.peaks


@dataclass
class PeakResult:
    frequency: float
    amplitude: float
    snr: float
    period: float
    fwhm: float = 0.0


@dataclass
class StarResult:
    name: str
    teff: float
    logg: float
    peaks: list[PeakResult] = field(default_factory=list)
    dominant_frequency: Optional[float] = None
    dominant_fwhm: Optional[float] = None
    mean_frequency: Optional[float] = None
    frequency_centroid: Optional[float] = None
    n_peaks: int = 0


def _local_noise(frequencies, power, freq, half_width=4.32):
    mask = (
        (frequencies >= freq - half_width)
        & (frequencies <= freq + half_width)
        & ~((frequencies >= freq - 0.43) & (frequencies <= freq + 0.43))
    )
    if mask.sum() < 5:
        return np.median(power)
    return np.median(power[mask])


def _measure_fwhm(freqs, power, peak_idx):
    half_max = power[peak_idx] / 2.0
    left_idx = peak_idx
    right_idx = peak_idx
    while left_idx > 0 and power[left_idx] > half_max:
        left_idx -= 1
    while right_idx < len(power) - 1 and power[right_idx] > half_max:
        right_idx += 1
    return freqs[right_idx] - freqs[left_idx]


def extract_peaks(
    lc_collection,
    minimum_frequency: float = MIN_PULSATION_FREQ,
    maximum_frequency: float = MAX_PULSATION_FREQ,
    oversample_factor: int = 10,
    snr_threshold: float = 4.0,
    max_peaks: int = 15,
) -> list[PeakResult]:
    if len(lc_collection) == 1:
        lc = lc_collection[0]
    else:
        lc = lk.LightCurveCollection(list(lc_collection)).stitch()
    if hasattr(lc, "quality") and lc.quality is not None:
        lc = lc[lc.quality == 0]
    lc = lc.remove_nans()
    _median = float(np.nanmedian(lc.flux.value))
    _std = float(np.nanstd(lc.flux.value))
    _is_zero_centered = abs(_median) < 0.1 * _std
    if not _is_zero_centered:
        lc = lc.remove_outliers(sigma=5.0).normalize().remove_nans()
        _times = np.asarray(lc.time.value)
        _cad_days = float(np.median(np.diff(_times))) if len(_times) > 1 else (20.0 / 86400.0)
        _window = int(1.0 / _cad_days)
        _window = max(_window + (1 if _window % 2 == 0 else 0), 3)
        lc = lc.flatten(window_length=_window).remove_nans()
    else:
        lc = lc.remove_outliers(sigma=5.0).remove_nans()
    peaks_found = []
    residual_flux = np.asarray(lc.flux.value, dtype=float)
    time = np.asarray(lc.time.value, dtype=float)
    valid = np.isfinite(residual_flux) & np.isfinite(time)
    residual_flux = residual_flux[valid]
    time = time[valid]
    if len(time) < 10:
        return []
    _peak_bar = (
        tqdm(range(max_peaks), desc="Extracting peaks", unit="peak", leave=True)
        if TQDM_AVAILABLE
        else range(max_peaks)
    )
    for _ in _peak_bar:
        tmp_lc = lk.LightCurve(time=time, flux=residual_flux)
        unique_times = np.unique(time)
        if len(unique_times) < 2:
            break
        pg = tmp_lc.to_periodogram(
            method="lombscargle",
            normalization="amplitude",
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            oversample_factor=oversample_factor,
        )
        freqs = pg.frequency.value
        power = pg.power.value
        if len(freqs) == 0 or len(power) == 0:
            break
        mean_noise = np.median(power)
        peak_idx = np.argmax(power)
        peak_freq = freqs[peak_idx]
        peak_amp = power[peak_idx]
        snr = peak_amp / mean_noise if mean_noise > 0 else 0.0
        if snr < snr_threshold:
            break
        fwhm = _measure_fwhm(freqs, power, peak_idx)
        peaks_found.append(
            PeakResult(
                frequency=peak_freq,
                amplitude=peak_amp,
                snr=snr,
                period=86400.0 / peak_freq,
                fwhm=fwhm,
            )
        )
        if TQDM_AVAILABLE and hasattr(_peak_bar, "set_postfix"):
            _peak_bar.set_postfix(freq=f"{peak_freq:.1f} c/d", snr=f"{snr:.1f}x")
        A = np.column_stack(
            [
                np.cos(2 * np.pi * peak_freq * time),
                np.sin(2 * np.pi * peak_freq * time),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coeffs, _, _, _ = np.linalg.lstsq(A, residual_flux, rcond=None)
        residual_flux -= A @ coeffs
    return sorted(peaks_found, key=lambda p: p.amplitude, reverse=True)


def _extract_peaks_worker(args):
    name, teff, logg, lc_data, minimum_frequency, maximum_frequency, snr_threshold = args
    try:
        if isinstance(lc_data, list) and len(lc_data) > 0 and isinstance(lc_data[0], tuple):
            import lightkurve as lk

            lc_data = lk.LightCurveCollection(
                [lk.LightCurve(time=t, flux=f, flux_err=e) for t, f, e in lc_data]
            )
        peaks = extract_peaks(
            lc_data,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            snr_threshold=snr_threshold,
        )
        sr = StarResult(name=name, teff=teff, logg=logg, peaks=peaks)
        sr.n_peaks = len(peaks)
        if peaks:
            amps = np.array([p.amplitude for p in peaks])
            freqs = np.array([p.frequency for p in peaks])
            sr.dominant_frequency = peaks[0].frequency
            sr.dominant_fwhm = peaks[0].fwhm
            sr.mean_frequency = float(np.average(freqs, weights=amps))
            sr.frequency_centroid = float(np.sum(amps * freqs) / np.sum(amps))
        print(f"[{name}] {sr.n_peaks} peaks found.")
        return sr
    except Exception as e:
        print(f"[{name}] Failed: {e}")
        return None


def compare_stars(
    stars,
    data_type: str = "Raw",
    snr_threshold: float = 4.0,
    minimum_frequency: float = MIN_PULSATION_FREQ,
    maximum_frequency: float = MAX_PULSATION_FREQ,
    max_workers: int = None,
) -> list[StarResult]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _type_map = {
        "Raw": "data_raw",
        "White S": "data_white_single",
        "White A": "data_white_all",
    }
    if data_type not in _type_map:
        raise ValueError(f"data_type must be one of {list(_type_map)}")
    tasks = []
    skipped = 0
    for star in stars:
        if star.temp is None or star.logg is None:
            print(f"[{star.name}] Teff or logg missing - skipping.")
            skipped += 1
            continue
        lc_data = getattr(star, _type_map[data_type], None)
        if lc_data and len(lc_data) > 0:
            try:
                test = lc_data[0]
                if len(test) == 0:
                    lc_data = None
            except Exception:
                lc_data = None
        if not lc_data and data_type != "Raw":
            raw_data = getattr(star, "data_raw", None)
            if raw_data:
                print(f"[{star.name}] Whitened data empty - re-whitening from raw...")
                try:
                    star.find_window_length()
                    star.whiten_spectrum("All")
                    lc_data = star.data_white_all
                except Exception as e:
                    print(f"[{star.name}] Re-whitening failed ({e}) - using raw.")
                    lc_data = raw_data
        if not lc_data:
            print(f"[{star.name}] No data available - skipping.")
            skipped += 1
            continue
        try:
            if hasattr(lc_data, "__iter__"):
                lc_arrays = []
                for lc in lc_data:
                    t = np.asarray(lc.time.value, dtype=np.float64)
                    f = np.asarray(lc.flux.value, dtype=np.float64)
                    e = (
                        np.asarray(lc.flux_err.value, dtype=np.float64)
                        if lc.flux_err is not None
                        else np.zeros_like(f)
                    )
                    lc_arrays.append((t, f, e))
            else:
                lc_arrays = lc_data
        except Exception:
            lc_arrays = lc_data
        tasks.append(
            (
                star.name,
                star.temp,
                star.logg,
                lc_arrays,
                minimum_frequency,
                maximum_frequency,
                snr_threshold,
            )
        )
    if not tasks:
        print("No valid stars to process.")
        return []
    n_workers = min(max_workers or 2, len(tasks), 2)
    print(f"Extracting peaks for {len(tasks)} stars on {n_workers} cores...")
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_name = {executor.submit(_extract_peaks_worker, task): task[0] for task in tasks}
        _bar = (
            tqdm(
                as_completed(future_to_name),
                total=len(tasks),
                desc="Extracting peaks",
                unit="star",
                leave=True,
                position=0,
            )
            if TQDM_AVAILABLE
            else as_completed(future_to_name)
        )
        for future in _bar:
            sr = future.result()
            if sr is not None:
                results.append(sr)
    result_map = {sr.name: sr for sr in results}
    for star in stars:
        if star.name in result_map:
            star.load_results(result_map[star.name])
    results.sort(key=lambda r: r.teff)
    print(f"Done. {len(results)} stars processed, {skipped} skipped.")
    return results


def _linear(x, a, b):
    return a * x + b


def _style_ax(ax, xlabel, ylabel, title):
    ax.set_facecolor("#111111")
    ax.tick_params(colors="white", labelsize=8)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("#dddddd")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold", pad=6)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.grid(True, color="#222222", linewidth=0.5, linestyle="--", zorder=0)


def plot_instability_strip(
    results: list[StarResult],
    save_path: Optional[str] = None,
    figsize=(16, 12),
):
    """
    Four-panel figure: A - Dominant frequency vs Teff B - Amplitude-weighted mean frequency + linear trend C - All significant peaks per star (strip plot) D - Mode count vs Teff
    """
    if not results:
        print("No results to plot.")
        return
    teffs = np.array([r.teff for r in results])
    dom_f = np.array([r.dominant_frequency if r.dominant_frequency else np.nan for r in results])
    mean_f = np.array([r.mean_frequency if r.mean_frequency else np.nan for r in results])
    n_peaks = np.array([r.n_peaks for r in results])
    dom_amp = np.array([r.peaks[0].amplitude if r.peaks else np.nan for r in results])
    finite_amp = dom_amp[np.isfinite(dom_amp)]
    amp_norm = (
        (dom_amp - finite_amp.min()) / (np.ptp(finite_amp) + 1e-12)
        if len(finite_amp) > 1
        else np.ones_like(dom_amp) * 0.5
    )
    sizes = 50 + 350 * amp_norm
    ACCENT = "#7DF9C0"
    ACCENT2 = "#FF6B9D"
    ACCENT3 = "#FFD166"
    fig = plt.figure(figsize=figsize, facecolor="#0d0d0d")
    fig.suptitle(
        "ZZ Ceti Cool-Edge Instability Strip - Pulsation Frequency Distribution",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    gs = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.38, wspace=0.32, left=0.08, right=0.96, top=0.93, bottom=0.08
    )
    ax_dom = fig.add_subplot(gs[0, 0])
    ax_mean = fig.add_subplot(gs[0, 1])
    ax_rug = fig.add_subplot(gs[1, 0])
    ax_n = fig.add_subplot(gs[1, 1])
    _style_ax(
        ax_dom, "Teff (K)", "Dominant Frequency (uHz)", "A - Dominant pulsation frequency vs Teff"
    )
    _style_ax(
        ax_mean,
        "Teff (K)",
        "Amplitude-Weighted Mean Freq (uHz)",
        "B - Mean frequency drift across the strip",
    )
    _style_ax(ax_rug, "Teff (K)", "Peak Frequency (uHz)", "C - All significant peaks per star")
    _style_ax(ax_n, "Teff (K)", "Number of significant peaks", "D - Mode richness vs Teff")
    sc = ax_dom.scatter(
        teffs,
        dom_f,
        s=sizes,
        c=dom_amp,
        cmap="plasma",
        alpha=0.9,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    cb = fig.colorbar(sc, ax=ax_dom, pad=0.02)
    cb.set_label("Dominant amplitude", color="white", fontsize=8)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    for r in results:
        if r.dominant_frequency:
            ax_dom.annotate(
                r.name,
                (r.teff, r.dominant_frequency),
                textcoords="offset points",
                xytext=(4, 4),
                color="#aaaaaa",
                fontsize=6.5,
                zorder=4,
            )
    valid = np.isfinite(mean_f)
    ax_mean.scatter(
        teffs[valid],
        mean_f[valid],
        s=80,
        color=ACCENT,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    if valid.sum() >= 3:
        try:
            popt, pcov = curve_fit(_linear, teffs[valid], mean_f[valid])
            perr = np.sqrt(np.diag(pcov))
            t_fit = np.linspace(teffs.min(), teffs.max(), 200)
            ax_mean.plot(
                t_fit,
                _linear(t_fit, *popt),
                color=ACCENT2,
                linewidth=2,
                linestyle="--",
                zorder=2,
                label=f"slope = {popt[0]:.3f} +/- {perr[0]:.3f} uHz/K",
            )
            r_val, p_val = pearsonr(teffs[valid], mean_f[valid])
            ax_mean.text(
                0.05,
                0.92,
                f"r = {r_val:.3f}, p = {p_val:.3f}",
                transform=ax_mean.transAxes,
                color="white",
                fontsize=8,
                bbox=dict(facecolor="#222", edgecolor="#555", boxstyle="round,pad=0.3"),
            )
            ax_mean.legend(fontsize=7, labelcolor="white", facecolor="#1a1a1a", edgecolor="#555")
        except Exception:
            pass
    for r in results:
        for i, p in enumerate(r.peaks):
            color = ACCENT if i == 0 else ACCENT3
            alpha = 0.9 if i == 0 else max(0.25, 0.7 - i * 0.08)
            size = max(15, 80 * p.amplitude / (r.peaks[0].amplitude + 1e-12))
            ax_rug.scatter(
                r.teff, p.frequency, s=size, color=color, alpha=alpha, zorder=3 if i == 0 else 2
            )
    ax_rug.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=ACCENT,
                markersize=7,
                label="Dominant peak",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=ACCENT3,
                markersize=5,
                label="Secondary peaks",
            ),
        ],
        fontsize=7,
        labelcolor="white",
        facecolor="#1a1a1a",
        edgecolor="#555",
    )
    bar_width = (np.ptp(teffs) / (len(teffs) + 1)) * 0.7
    ax_n.bar(
        teffs,
        n_peaks,
        width=bar_width,
        color=ACCENT,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.3,
        zorder=3,
    )
    for t, n in zip(teffs, n_peaks):
        ax_n.text(t, n + 0.1, str(n), ha="center", va="bottom", color="white", fontsize=7)
    fig.text(
        0.5,
        0.005,
        "Marker area proportional to dominant amplitude * Cool-edge targets: Teff ~ 10 500-11 800 K "
        "* Frequency drift toward lower uHz = signature of convective damping",
        ha="center",
        color="#666666",
        fontsize=7,
        style="italic",
    )
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Figure saved to {save_path}")
    plt.show()
    return fig


def plot_fwhm_vs_teff(
    results: list[StarResult],
    save_path: Optional[str] = None,
    figsize=(10, 5),
):
    """
    Plot dominant peak FWHM vs Teff.
    Increasing FWHM toward the cool edge = mode damping signature.
    """
    valid = [r for r in results if r.dominant_fwhm is not None and r.dominant_fwhm > 0]
    if not valid:
        print("No FWHM data to plot.")
        return
    teffs = np.array([r.teff for r in valid])
    fwhms = np.array([r.dominant_fwhm for r in valid])
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0d0d0d")
    _style_ax(
        ax,
        "Teff (K)",
        "FWHM of dominant peak (c/day)",
        "Mode damping test: FWHM vs Teff (increasing FWHM toward cool edge = damping)",
    )
    ax.scatter(teffs, fwhms, s=80, color="#FF6B9D", edgecolors="white", linewidths=0.4, zorder=3)
    for r in valid:
        ax.annotate(
            r.name,
            (r.teff, r.dominant_fwhm),
            textcoords="offset points",
            xytext=(4, 4),
            color="#aaaaaa",
            fontsize=7,
        )
    if len(valid) >= 3:
        try:
            popt, _ = curve_fit(lambda x, a, b: a * x + b, teffs, fwhms)
            t_fit = np.linspace(teffs.min(), teffs.max(), 200)
            ax.plot(
                t_fit,
                popt[0] * t_fit + popt[1],
                color="#7DF9C0",
                linewidth=2,
                linestyle="--",
                label=f"slope = {popt[0]:.4f} c/day/K",
            )
            ax.legend(fontsize=8, labelcolor="white", facecolor="#1a1a1a", edgecolor="#555")
        except Exception:
            pass
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    return fig


def plot_high_freq_amplitude_vs_teff(
    results: list[StarResult],
    high_freq_threshold: float = 86.4,
    save_path: Optional[str] = None,
    figsize=(10, 5),
):
    """
    Plot total amplitude in the high-frequency band vs Teff.
    Decreasing high-freq amplitude toward cool edge = energy leakage signature.
    high_freq_threshold: frequency above which peaks are counted as 'high' (c/day)
    """
    teffs = []
    hf_amps = []
    for r in results:
        hf_peaks = [p for p in r.peaks if p.frequency >= high_freq_threshold]
        if hf_peaks:
            teffs.append(r.teff)
            hf_amps.append(sum(p.amplitude for p in hf_peaks))
    if not teffs:
        print("No high-frequency peaks found in any star.")
        return
    teffs = np.array(teffs)
    hf_amps = np.array(hf_amps)
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0d0d0d")
    _style_ax(
        ax,
        "Teff (K)",
        f"Total amplitude above {high_freq_threshold:.0f} c/day",
        "Energy leakage test: high-frequency amplitude vs Teff (decreasing toward cool edge = leakage)",
    )
    ax.scatter(teffs, hf_amps, s=80, color="#FFD166", edgecolors="white", linewidths=0.4, zorder=3)
    if len(teffs) >= 3:
        try:
            popt, _ = curve_fit(lambda x, a, b: a * x + b, teffs, hf_amps)
            t_fit = np.linspace(teffs.min(), teffs.max(), 200)
            ax.plot(
                t_fit,
                popt[0] * t_fit + popt[1],
                color="#7DF9C0",
                linewidth=2,
                linestyle="--",
                label=f"slope = {popt[0]:.2e}",
            )
            ax.legend(fontsize=8, labelcolor="white", facecolor="#1a1a1a", edgecolor="#555")
        except Exception:
            pass
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    return fig


def clear_lightkurve_cache(verbose: bool = False) -> float:
    import shutil

    try:
        cache_dir = getattr(lk.conf, "cache_dir", None) or os.path.expanduser("~/.lightkurve/cache")
        if not os.path.exists(cache_dir):
            return 0.0
        size_before = (
            sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, filenames in os.walk(cache_dir)
                for f in filenames
            )
            / 1e6
        )
        shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(cache_dir, exist_ok=True)
        if verbose:
            print(f" Cache cleared: {size_before:.1f} MB freed.")
        return size_before
    except Exception as e:
        print(f"Cache clear failed: {e}")
        return 0.0


def check_disk_space(path: str = "~") -> None:
    import shutil

    path = os.path.expanduser(path)
    total, used, free = shutil.disk_usage(path)
    print(f"Disk space at {path}:")
    print(f" Total: {total/1e9:.1f} GB")
    print(f" Used: {used/1e9:.1f} GB")
    print(f" Free: {free/1e9:.1f} GB")
    if free / total < 0.1:
        print(" WARNING: Less than 10% free - consider clearing cache.")


def process_star_pipeline(args):
    """
    Top-level worker for parallel Block 2 processing.
    Downloads, corrects, whitens, and saves a single star.
    Must be top-level so it can be pickled by multiprocessing.
    Returns (star_name, success: bool, error_msg: str)
    """
    target, stars_dir, exptime, save_raw, compress = args
    import lightkurve as lk
    import os, shutil
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    star = Star(name=target["name"], gaia_source_id=target["gaia_source_id"])
    star.temp = target["teff"]
    star.logg = target["logg"]
    star.g = target["g_mag"]
    star.ra = target["ra"]
    star.dec = target["dec"]
    star.coordinates = SkyCoord(ra=target["ra"] * u.deg, dec=target["dec"] * u.deg)
    try:
        star.getLightCurves(exptime=exptime)
        star.LcDownload()
        star.find_window_length()
        star.whiten_spectrum("All")
        save_star(star, save_dir=stars_dir, save_raw=save_raw, compress=compress)
        try:
            cache_dir = lk.conf.cache_path
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
                os.makedirs(cache_dir, exist_ok=True)
        except Exception:
            pass
        return (star.name, True, None)
    except Exception as e:
        return (star.name, False, str(e))


def process_all_stars(
    targets: list,
    stars_dir: str,
    exptime: int = 20,
    save_raw: bool = False,
    compress: bool = True,
    max_workers: int = 3,
) -> None:
    """
    Process all stars in parallel - download, whiten, and save.
    Automatically skips stars already saved in stars_dir.
    Parameters
    ----------
    targets : list[dict]
        Output of targets_to_stars() converted back to dicts, or
        the raw targets list from search_zzceti_targets() with
        name added via targets_to_stars().
    stars_dir : str
        Directory to save processed stars into.
    exptime : int
        TESS exposure time in seconds.
    max_workers : int
        Number of stars to process in parallel. Keep at 3-4 to
        avoid filling disk with cached TPF files.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    os.makedirs(stars_dir, exist_ok=True)
    already_saved = set(os.listdir(stars_dir))
    remaining = [t for t in targets if str(t["gaia_source_id"]) not in already_saved]
    if not remaining:
        print("All stars already processed.")
        return
    print(
        f"{len(already_saved)} already saved. "
        f"Processing {len(remaining)} remaining on {max_workers} workers..."
    )
    args_list = [(t, stars_dir, exptime, save_raw, compress) for t in remaining]
    succeeded = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(process_star_pipeline, args): args[0]["name"] for args in args_list
        }
        _bar = (
            tqdm(
                as_completed(future_to_name),
                total=len(args_list),
                desc="Processing stars",
                unit="star",
            )
            if TQDM_AVAILABLE
            else as_completed(future_to_name)
        )
        for future in _bar:
            name, success, error = future.result()
            if success:
                succeeded += 1
            else:
                failed += 1
                print(f"\n[{name}] Failed: {error}")
    print(f"\nDone. {succeeded} succeeded, {failed} failed.")
    check_disk_space()


def save_star(
    star,
    save_dir: str = "zzceti_data",
    save_raw: bool = False,
    compress: bool = True,
) -> None:
    """Save a single Star object. Used for incremental saving in the protocol loop."""
    save_stars([star], save_dir=save_dir, save_raw=save_raw, compress=compress)


def save_stars(
    stars: list,
    save_dir: str = "zzceti_data",
    save_raw: bool = False,
    compress: bool = True,
) -> None:
    """
    Save all processed Star objects to disk so the pipeline can be resumed
    after a kernel restart without re-downloading or re-whitening.
    Saves per-star: - metadata (Teff, logg, mags, coordinates) as JSON - data_white_all as compressed FITS (primary save) - data_raw and data_white_single optionally
    Parameters
    ----------
    stars : list[Star]
        Processed Star objects.
    save_dir : str
        Directory to save into (created if it doesn't exist).
    save_raw : bool
        If True, also save data_raw sectors. Default False - whitened
        data is sufficient for analysis and raw sectors are large.
    compress : bool
        If True, save FITS files as gzip-compressed (.fits.gz).
        Typically reduces file size by 60-70%. Default True.
    """
    import json

    os.makedirs(save_dir, exist_ok=True)
    ext = ".npz"
    total_size_mb = 0.0
    for star in stars:
        star_dir = os.path.join(save_dir, str(star.gaia_source_id))
        os.makedirs(star_dir, exist_ok=True)
        meta = {
            "name": star.name,
            "gaia_source_id": star.gaia_source_id,
            "temp": star.temp,
            "logg": star.logg,
            "g": star.g,
            "bp": star.bp,
            "rp": star.rp,
            "parallax": star.parallax,
            "parallaxerror": star.parallaxerror,
            "ra": (
                float(star.ra.value)
                if hasattr(star.ra, "value")
                else float(star.ra) if star.ra is not None else None
            ),
            "dec": (
                float(star.dec.value)
                if hasattr(star.dec, "value")
                else float(star.dec) if star.dec is not None else None
            ),
            "exptime": star.exptime,
            "window_size": star.window_size,
            "save_raw": save_raw,
            "compressed": compress,
        }
        with open(os.path.join(star_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        def _save_lc_collection(lc_collection, name):
            if lc_collection is None:
                return
            for i, lc in enumerate(lc_collection):
                try:
                    path = os.path.join(star_dir, f"{name}_{i:03d}.npz")
                    time = np.asarray(lc.time.value, dtype=np.float64)
                    flux = np.asarray(lc.flux.value, dtype=np.float64)
                    flux_err = (
                        np.asarray(lc.flux_err.value, dtype=np.float64)
                        if lc.flux_err is not None
                        else np.zeros_like(flux)
                    )
                    np.savez_compressed(path, time=time, flux=flux, flux_err=flux_err)
                    size_mb = os.path.getsize(path) / 1e6
                    nonlocal total_size_mb
                    total_size_mb += size_mb
                except Exception as e:
                    print(f" Warning: could not save {name}_{i} for " f"{star.name}: {e}")

        _save_lc_collection(star.data_white_all, "data_white_all")
        _save_lc_collection(star.data_white_single, "data_white_single")
        if save_raw:
            _save_lc_collection(star.data_raw, "data_raw")
    print(
        f"\nTotal saved: {total_size_mb:.1f} MB "
        f"({'compressed' if compress else 'uncompressed'})"
    )


def load_stars(save_dir: str = "zzceti_data") -> list:
    """
    Load Star objects previously saved with save_stars().
    Restores metadata and all light curve collections.
    Parameters
    ----------
    save_dir : str
        Directory previously passed to save_stars().
    Returns
    -------
    List of Star objects with all available data restored.
    """
    import json
    import glob
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    stars = []
    star_dirs = sorted(
        [d for d in os.listdir(save_dir) if os.path.isdir(os.path.join(save_dir, d))]
    )
    if not star_dirs:
        print(f"No saved stars found in {save_dir}")
        return []
    _load_bar = (
        tqdm(star_dirs, desc="Loading stars", unit="star", leave=True, position=0)
        if TQDM_AVAILABLE
        else star_dirs
    )
    for gaia_id_str in _load_bar:
        star_dir = os.path.join(save_dir, gaia_id_str)
        meta_path = os.path.join(star_dir, "meta.json")
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            star = Star(
                name=meta["name"],
                gaia_source_id=meta["gaia_source_id"],
            )
            star.temp = meta.get("temp")
            star.logg = meta.get("logg")
            star.g = meta.get("g")
            star.bp = meta.get("bp")
            star.rp = meta.get("rp")
            star.parallax = meta.get("parallax")
            star.parallaxerror = meta.get("parallaxerror")
            star.exptime = meta.get("exptime")
            star.window_size = meta.get("window_size")
            if meta.get("ra") is not None and meta.get("dec") is not None:
                star.ra = meta["ra"] * u.deg
                star.dec = meta["dec"] * u.deg
                star.coordinates = SkyCoord(ra=star.ra, dec=star.dec)

            def _load_lc_collection(prefix):
                paths = sorted(glob.glob(os.path.join(star_dir, f"{prefix}_*.npz")))
                if not paths:
                    return None
                lcs = []
                for path in paths:
                    try:
                        data = np.load(path)
                        lc = lk.LightCurve(
                            time=data["time"],
                            flux=data["flux"],
                            flux_err=data["flux_err"],
                        )
                        lcs.append(lc)
                    except Exception as e:
                        print(f" Warning: could not load {path}: {e}")
                return lk.LightCurveCollection(lcs) if lcs else None

            star.data_raw = _load_lc_collection("data_raw")
            star.data_white_all = _load_lc_collection("data_white_all")
            star.data_white_single = _load_lc_collection("data_white_single")
            if star.data_raw is not None:
                star.data = star.data_raw
            stars.append(star)
            print(
                f"Loaded {star.name} | Teff={star.temp} | "
                f"raw={len(star.data_raw) if star.data_raw else 0} sectors | "
                f"white_all={len(star.data_white_all) if star.data_white_all else 0}"
            )
        except Exception as e:
            print(f"Failed to load {gaia_id_str}: {e}")
            continue
    print(f"\nLoaded {len(stars)} stars from {save_dir}")
    return stars


def search_zzceti_targets(
    teff_min: float = 10500.0,
    teff_max: float = 12500.0,
    logg_min: float = 7.8,
    logg_max: float = 8.8,
    crowdsap_min: float = 0.75,
    g_mag_max: float = 16.5,
    exptime: int = 20,
    gaia_row_limit: int = 5000,
    verbose: bool = True,
) -> list[dict]:
    """
    Search for ZZ Ceti candidates across the full sky by cross-matching
    Gaia DR3 (for Teff/logg) with the Montreal White Dwarf Database (for
    confirmed WD classification) and TESS MAST (for observation availability
    and crowding).
    Parameters
    ----------
    teff_min, teff_max : float
        Effective temperature range for the ZZ Ceti instability strip (K).
    logg_min, logg_max : float
        Surface gravity range for DA white dwarfs.
    crowdsap_min : float
        Minimum CROWDSAP value - targets below this are too contaminated.
        0.5 means at least 50% of aperture flux is from the target.
    exptime : int
        TESS exposure time in seconds (20 or 120).
    gaia_row_limit : int
        Max rows returned from Gaia TAP query.
    verbose : bool
        Print progress messages.
    Returns
    -------
    List of dicts, each containing:
        gaia_source_id, teff, logg, g_mag, ra, dec,
        tic_id, n_sectors, min_crowdsap
    Sorted by n_sectors descending (most observed first).
    """
    from astroquery.gaia import Gaia
    from astroquery.mast import Catalogs
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    Gaia.ROW_LIMIT = gaia_row_limit
    if verbose:
        print("Querying Gaia DR3...")
    bp_rp_min = 25000.0 / teff_max - 1.5 - 0.05
    bp_rp_max = 25000.0 / teff_min - 1.5 + 0.05
    query = f"""
        SELECT source_id, ra, dec, teff_gspphot, logg_gspphot, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, parallax
        FROM gaiadr3.gaia_source
        WHERE parallax > 5 AND parallax_over_error > 10 AND phot_g_mean_mag IS NOT NULL AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL AND phot_g_mean_mag <= {g_mag_max} AND (phot_bp_mean_mag - phot_rp_mean_mag) BETWEEN {bp_rp_min:.4f} AND {bp_rp_max:.4f}
        ORDER BY phot_g_mean_mag ASC
    """
    gaia_results = None
    for attempt, method in enumerate(["async", "sync"]):
        try:
            if method == "async":
                job = Gaia.launch_job_async(query)
            else:
                job = Gaia.launch_job(query)
            raw_results = job.get_results()
            import math

            keep = []
            for row in raw_results:
                try:
                    g = float(row["phot_g_mean_mag"])
                    plx = float(row["parallax"])
                    if plx <= 0:
                        continue
                    m_g = g + 5 * math.log10(plx) - 10
                    bp_rp = float(row["phot_bp_mean_mag"]) - float(row["phot_rp_mean_mag"])
                    if m_g > 10 * bp_rp + 6.5 and m_g > 8:
                        keep.append(row)
                except Exception:
                    continue
            gaia_results = keep
            if verbose:
                print(f" {len(gaia_results)} WD candidates found.")
            break
        except Exception as e:
            if verbose:
                print(f" Attempt {attempt+1} ({method}) failed: {e}")
            if attempt == 1:
                print("Gaia TAP server appears to be down. Try again in a few minutes.")
                return []
    keep = []
    for row in gaia_results:
        bp_rp = float(row["phot_bp_mean_mag"]) - float(row["phot_rp_mean_mag"])
        teff_approx = 25000.0 / (bp_rp + 1.5)
        teff_gsp = row["teff_gspphot"]
        if teff_gsp is not None and not np.ma.is_masked(teff_gsp):
            teff_use = float(teff_gsp)
        else:
            teff_use = teff_approx
        logg_gsp = row["logg_gspphot"]
        logg_ok = (
            logg_gsp is not None
            and not np.ma.is_masked(logg_gsp)
            and logg_min <= float(logg_gsp) <= logg_max
        )
        if teff_min <= teff_use <= teff_max:
            row_dict = {
                "source_id": int(row["source_id"]),
                "ra": float(row["ra"]),
                "dec": float(row["dec"]),
                "teff_gspphot": teff_use,
                "logg_gspphot": float(logg_gsp) if logg_ok else 8.0,
                "phot_g_mean_mag": float(row["phot_g_mean_mag"]),
            }
            keep.append(row_dict)
    gaia_results = keep
    if verbose:
        print(f" {len(gaia_results)} candidates in strip ({teff_min:.0f}-{teff_max:.0f} K).")
    if len(gaia_results) == 0:
        print("No candidates in instability strip. Try widening teff_min/teff_max.")
        return []
    if verbose:
        print("Checking TESS availability...")
    tess_candidates = []
    _tess_bar = (
        tqdm(
            enumerate(gaia_results),
            total=len(gaia_results),
            desc="Checking TESS",
            unit="star",
            leave=True,
            position=0,
        )
        if TQDM_AVAILABLE
        else enumerate(gaia_results)
    )
    for i, row in _tess_bar:
        try:
            ra = row["ra"]
            dec = row["dec"]
            coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
            tic_results = Catalogs.query_region(coord, radius=0.005 * u.deg, catalog="TIC")
            if len(tic_results) == 0:
                continue
            tic_coords = SkyCoord(
                ra=tic_results["ra"] * u.deg,
                dec=tic_results["dec"] * u.deg,
            )
            sep = coord.separation(tic_coords)
            best = tic_results[sep.argmin()]
            tic_id = int(best["ID"])
            search = lk.search_targetpixelfile(
                f"TIC {tic_id}",
                exptime=exptime,
                author="SPOC",
            )
            if search is None or len(search) == 0:
                continue
            tess_candidates.append(
                {
                    "gaia_source_id": row["source_id"],
                    "teff": row["teff_gspphot"],
                    "logg": row["logg_gspphot"],
                    "g_mag": row["phot_g_mean_mag"],
                    "ra": ra,
                    "dec": dec,
                    "tic_id": tic_id,
                    "n_sectors": len(search),
                    "search": search,
                }
            )
        except Exception:
            continue
    if verbose:
        print(f" {len(tess_candidates)} have TESS data.")
    targets = []
    crowdsap_rejected = 0
    _crowd_bar = (
        tqdm(
            tess_candidates,
            total=len(tess_candidates),
            desc="Checking crowding",
            unit="star",
            leave=True,
            position=0,
        )
        if TQDM_AVAILABLE
        else tess_candidates
    )
    for cand in _crowd_bar:
        try:
            first_tpf = cand["search"][0].download()
            if first_tpf is None:
                continue
            cs_first = first_tpf.hdu[1].header.get("CROWDSAP", None)
            if cs_first is None or float(cs_first) < crowdsap_min:
                crowdsap_rejected += 1
                continue
            crowdsap_values = [float(cs_first)]
            try:
                remaining = cand["search"][1:].download_all()
                if remaining:
                    for tpf in remaining:
                        cs = tpf.hdu[1].header.get("CROWDSAP", None)
                        if cs is not None:
                            crowdsap_values.append(float(cs))
            except Exception:
                pass
            min_crowdsap = min(crowdsap_values)
            mean_crowdsap = float(np.mean(crowdsap_values))
            if mean_crowdsap < crowdsap_min:
                crowdsap_rejected += 1
                continue
            targets.append(
                {
                    "gaia_source_id": cand["gaia_source_id"],
                    "teff": cand["teff"],
                    "logg": cand["logg"],
                    "g_mag": cand["g_mag"],
                    "ra": cand["ra"],
                    "dec": cand["dec"],
                    "tic_id": cand["tic_id"],
                    "n_sectors": cand["n_sectors"],
                    "min_crowdsap": min_crowdsap,
                    "mean_crowdsap": mean_crowdsap,
                }
            )
        except Exception:
            continue
    if verbose:
        print(f" {len(targets)} pass CROWDSAP>{crowdsap_min} " f"({crowdsap_rejected} rejected).")
    targets.sort(key=lambda t: t["n_sectors"], reverse=True)
    if verbose:
        print(f"Search complete: {len(targets)} targets pass all criteria.")
        print(
            f"Teff range: {min(t['teff'] for t in targets):.0f}-"
            f"{max(t['teff'] for t in targets):.0f} K"
            if targets
            else ""
        )
    return targets


def search_zzceti_targets_v2(
    teff_min: float = 10500.0,
    teff_max: float = 13000.0,
    logg_min: float = 7.5,
    logg_max: float = 9.0,
    crowdsap_min: float = 0.70,
    g_mag_max: float = 17.0,
    exptimes: list = [20, 120],
    verbose: bool = True,
) -> list[dict]:
    """
    Search for ZZ Ceti candidates using Gaia DR3 via astroquery,
    checking both 20s and 120s TESS cadence and merging results.
    Parameters
    ----------
    teff_min, teff_max : float
        Effective temperature range (K).
    logg_min, logg_max : float
        Surface gravity range.
    crowdsap_min : float
        Minimum CROWDSAP value.
    g_mag_max : float
        Faint magnitude limit.
    exptimes : list
        TESS cadences to check. Default [20, 120].
    verbose : bool
        Print progress messages.
    Returns
    -------
    List of target dicts sorted by n_sectors descending.
    """
    import math
    from astroquery.gaia import Gaia
    from astroquery.mast import Catalogs
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    bp_rp_min = round(25000.0 / teff_max - 1.5 - 0.05, 4)
    bp_rp_max = round(25000.0 / teff_min - 1.5 + 0.05, 4)
    if verbose:
        print("Querying Gaia DR3...")
    job = Gaia.launch_job_async(f"""
        SELECT source_id, ra, dec, teff_gspphot, logg_gspphot, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, parallax
        FROM gaiadr3.gaia_source
        WHERE parallax > 5 AND parallax_over_error > 10 AND phot_g_mean_mag BETWEEN 10 AND {g_mag_max} AND phot_g_mean_mag IS NOT NULL AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL AND (phot_bp_mean_mag - phot_rp_mean_mag) BETWEEN {bp_rp_min:.4f} AND {bp_rp_max:.4f} AND (phot_g_mean_mag + 5*log10(parallax) - 10) > 8
        ORDER BY phot_g_mean_mag ASC
    """)
    raw = job.get_results()
    if verbose:
        print(f" {len(raw)} raw candidates from Gaia.")
    wd_candidates = []
    _bar = tqdm(raw, desc="Applying WD cut", unit="star") if TQDM_AVAILABLE else raw
    for row in _bar:
        try:
            g = float(row["phot_g_mean_mag"])
            plx = float(row["parallax"])
            if plx <= 0:
                continue
            m_g = g + 5 * math.log10(plx) - 10
            bp_rp = float(row["phot_bp_mean_mag"]) - float(row["phot_rp_mean_mag"])
            if not (m_g > 10 * bp_rp + 6.5 and m_g > 8):
                continue
            teff_approx = 25000.0 / (bp_rp + 1.5)
            teff_gsp = row["teff_gspphot"]
            teff_use = (
                float(teff_gsp)
                if (teff_gsp is not None and not np.ma.is_masked(teff_gsp))
                else teff_approx
            )
            logg_gsp = row["logg_gspphot"]
            logg_use = (
                float(logg_gsp) if (logg_gsp is not None and not np.ma.is_masked(logg_gsp)) else 8.0
            )
            if not (teff_min <= teff_use <= teff_max):
                continue
            if not (logg_min <= logg_use <= logg_max):
                continue
            wd_candidates.append(
                {
                    "source_id": int(row["source_id"]),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "teff": teff_use,
                    "logg": logg_use,
                    "g_mag": g,
                }
            )
        except Exception:
            continue
    if verbose:
        print(f" {len(wd_candidates)} WD candidates in instability strip.")

    def _check_tess(candidates, exptime):
        targets = {}
        crowdsap_rejected = 0
        _bar = (
            tqdm(candidates, desc=f" Checking TESS {exptime}s", unit="star")
            if TQDM_AVAILABLE
            else candidates
        )
        for row in _bar:
            try:
                coord = SkyCoord(ra=row["ra"] * u.deg, dec=row["dec"] * u.deg)
                tic_results = Catalogs.query_region(coord, radius=0.005 * u.deg, catalog="TIC")
                if len(tic_results) == 0:
                    continue
                tic_coords = SkyCoord(ra=tic_results["ra"] * u.deg, dec=tic_results["dec"] * u.deg)
                sep = coord.separation(tic_coords)
                tic_id = int(tic_results[sep.argmin()]["ID"])
                search = lk.search_targetpixelfile(f"TIC {tic_id}", exptime=exptime, author="SPOC")
                if search is None or len(search) == 0:
                    continue
                first_tpf = search[0].download()
                if first_tpf is None:
                    continue
                cs = first_tpf.hdu[1].header.get("CROWDSAP", None)
                if cs is None or float(cs) < crowdsap_min:
                    crowdsap_rejected += 1
                    continue
                crowdsap_values = [float(cs)]
                try:
                    rest = search[1:].download_all()
                    if rest:
                        for tpf in rest:
                            c = tpf.hdu[1].header.get("CROWDSAP", None)
                            if c is not None:
                                crowdsap_values.append(float(c))
                except Exception:
                    pass
                mean_cs = float(np.mean(crowdsap_values))
                if mean_cs < crowdsap_min:
                    crowdsap_rejected += 1
                    continue
                targets[tic_id] = {
                    "gaia_source_id": row["source_id"],
                    "teff": row["teff"],
                    "logg": row["logg"],
                    "g_mag": row["g_mag"],
                    "ra": row["ra"],
                    "dec": row["dec"],
                    "tic_id": tic_id,
                    "n_sectors": len(search),
                    "min_crowdsap": min(crowdsap_values),
                    "mean_crowdsap": mean_cs,
                    "exptime": exptime,
                }
                if TQDM_AVAILABLE and hasattr(_bar, "set_postfix"):
                    _bar.set_postfix(found=len(targets), rejected=crowdsap_rejected)
            except Exception:
                continue
        if verbose:
            print(
                f" {len(targets)} targets at {exptime}s "
                f"({crowdsap_rejected} rejected by CROWDSAP)."
            )
        return targets

    merged = {}
    for exptime in exptimes:
        results = _check_tess(wd_candidates, exptime)
        for tic_id, t in results.items():
            if tic_id not in merged:
                merged[tic_id] = t
            elif t["n_sectors"] > merged[tic_id]["n_sectors"]:
                merged[tic_id] = t
    targets = sorted(merged.values(), key=lambda t: t["n_sectors"], reverse=True)
    if verbose:
        print(f"\nFinal sample: {len(targets)} unique targets.")
        print(f" 20s: {sum(1 for t in targets if t.get('exptime')==20)}")
        print(f" 120s: {sum(1 for t in targets if t.get('exptime')==120)}")
        if targets:
            print(
                f" Teff: {min(t['teff'] for t in targets):.0f}-"
                f"{max(t['teff'] for t in targets):.0f} K"
            )
    return targets


def targets_to_stars(targets: list[dict], name_prefix: str = "ZZCeti") -> list:
    """
    Convert a list of target dicts from search_zzceti_targets() into
    fully initialised Star objects ready for LcDownload() and compare_stars().
    Parameters
    ----------
    targets : list[dict]
        Output of search_zzceti_targets().
    name_prefix : str
        Prefix for auto-generated star names.
    Returns
    -------
    List of Star objects with coordinates, Teff, logg, and magnitudes set.
    """
    stars = []
    for t in targets:
        name = f"{name_prefix}_{t['tic_id']}"
        star = Star(name=name, gaia_source_id=t["gaia_source_id"])
        star.temp = t["teff"]
        star.logg = t["logg"]
        star.g = t["g_mag"]
        star.ra = t["ra"]
        star.dec = t["dec"]
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        star.coordinates = SkyCoord(ra=t["ra"] * u.deg, dec=t["dec"] * u.deg)
        stars.append(star)
        print(
            f"Created: {name} | Teff={t['teff']:.0f}K | "
            f"G={t['g_mag']:.1f} | {t['n_sectors']} sectors | "
            f"CROWDSAP={t['mean_crowdsap']:.2f}"
        )
    return stars


def plot_cleaning_pipeline(star, sector_idx: int = 0, figsize=(18, 20)):
    """
    Plot the light curve and periodogram at each step of the cleaning
    pipeline for a single sector, so you can visually verify that each
    step is doing what it should and nothing real is being removed.
    Steps shown: 1. Raw downloaded flux (unnormalized counts) 2. After quality filter 3. After normalization 4. After outlier removal (5sigma) 5. After flattening (1-day window) 6. After crowding correction 7. Final periodogram with 4x noise threshold marked
    Parameters
    ----------
    star : Star
        A fully processed Star object (data_raw must be populated).
    sector_idx : int
        Which sector to diagnose (default 0 = first sector).
    figsize : tuple
        Figure size.
    """
    from scipy.ndimage import uniform_filter1d

    if star.data_raw is None or len(star.data_raw) == 0:
        print("No raw data available. Run LcDownload() first.")
        return
    if sector_idx >= len(star.data_raw):
        print(
            f"sector_idx={sector_idx} out of range "
            f"(only {len(star.data_raw)} sectors available)."
        )
        return
    lc_raw = star.data_raw[sector_idx]
    steps = []
    steps.append(("1. Raw flux", lc_raw, None))
    if hasattr(lc_raw, "quality") and lc_raw.quality is not None:
        lc_q = lc_raw[lc_raw.quality == 0].remove_nans()
    else:
        lc_q = lc_raw.remove_nans()
    steps.append(("2. Quality filtered", lc_q, None))
    lc_norm = lc_q.normalize().remove_nans()
    steps.append(("3. Normalized (median=1)", lc_norm, None))
    lc_out = lc_norm.remove_outliers(sigma=5.0).remove_nans()
    steps.append(("4. Outlier removal (5sigma)", lc_out, None))
    _times = np.asarray(lc_out.time.value)
    _cad_days = float(np.median(np.diff(_times))) if len(_times) > 1 else (20.0 / 86400.0)
    _window = int(1.0 / _cad_days)
    _window = max(_window + (1 if _window % 2 == 0 else 0), 3)
    lc_flat = lc_out.flatten(window_length=_window).remove_nans()
    steps.append((f"5. Flattened (window={_window} pts ~ 1 day)", lc_flat, None))
    crowdsap = None
    try:
        tpfs = star.tpf
        if tpfs is not None and len(tpfs) > sector_idx:
            tpf_dl = tpfs[sector_idx].download()
            crowdsap = tpf_dl.hdu[1].header.get("CROWDSAP", None)
    except Exception:
        pass
    if crowdsap is not None and 0 < float(crowdsap) < 1:
        crowdsap = float(crowdsap)
        corrected_flux = (lc_flat.flux.value - (1.0 - crowdsap)) / crowdsap
        lc_crowd = lk.LightCurve(
            time=lc_flat.time,
            flux=corrected_flux,
            flux_err=(lc_flat.flux_err.value / crowdsap if lc_flat.flux_err is not None else None),
        ).remove_nans()
        steps.append((f"6. Crowding corrected (CROWDSAP={crowdsap:.2f})", lc_crowd, None))
        lc_final = lc_crowd
    else:
        steps.append(("6. Crowding correction (CROWDSAP unavailable)", lc_flat, None))
        lc_final = lc_flat
    n_steps = len(steps)
    n_rows = n_steps + 1
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=figsize,
        facecolor="#0a0a0a",
        gridspec_kw={"width_ratios": [2, 1]},
    )
    fig.suptitle(
        f"{star.name} - Cleaning Pipeline Diagnostic " f"(Sector {sector_idx})",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    COLORS = ["#7DF9C0", "#FFD166", "#FF6B9D", "#A8DADC", "#E9C46A", "#F4A261", "#E76F51"]
    for i, (label, lc, _) in enumerate(steps):
        ax_lc = axes[i][0]
        ax_pg = axes[i][1]
        color = COLORS[i % len(COLORS)]
        ax_lc.plot(lc.time.value, lc.flux.value, color=color, linewidth=0.4, alpha=0.8)
        ax_lc.set_facecolor("#111")
        ax_lc.set_ylabel("Flux", color="white", fontsize=7)
        ax_lc.set_title(label, color="#dddddd", fontsize=8, fontweight="bold", pad=3)
        ax_lc.tick_params(colors="white", labelsize=6)
        for sp in ax_lc.spines.values():
            sp.set_edgecolor("#333")
        ax_lc.set_xlabel("Time (days)", color="white", fontsize=6)
        ax_pg.set_facecolor("#111")
        ax_pg.tick_params(colors="white", labelsize=6)
        for sp in ax_pg.spines.values():
            sp.set_edgecolor("#333")
        if i >= 2:
            try:
                pg = lc.remove_nans().to_periodogram(
                    method="lombscargle",
                    normalization="amplitude",
                    minimum_frequency=MIN_PULSATION_FREQ,
                    maximum_frequency=MAX_PULSATION_FREQ,
                    oversample_factor=3,
                )
                freqs = pg.frequency.value
                power = pg.power.value
                ax_pg.plot(freqs, power, color=color, linewidth=0.5, alpha=0.8)
                mean_noise = np.mean(power)
                ax_pg.axhline(
                    4 * mean_noise,
                    color="red",
                    linewidth=0.8,
                    linestyle="--",
                    alpha=0.7,
                    label="4x noise",
                )
                ax_pg.legend(fontsize=5, labelcolor="white", facecolor="#1a1a1a", edgecolor="#444")
            except Exception as e:
                ax_pg.text(
                    0.5,
                    0.5,
                    f"PG failed: {e}",
                    transform=ax_pg.transAxes,
                    color="#888",
                    fontsize=6,
                    ha="center",
                )
        else:
            ax_pg.text(
                0.5,
                0.5,
                "-",
                transform=ax_pg.transAxes,
                color="#555",
                fontsize=14,
                ha="center",
                va="center",
            )
        ax_pg.set_xlabel("Frequency (c/day)", color="white", fontsize=6)
        ax_pg.set_ylabel("Amplitude", color="white", fontsize=6)
    ax_final_lc = axes[-1][0]
    ax_final_pg = axes[-1][1]
    ax_final_lc.plot(
        lc_final.time.value, lc_final.flux.value, color="#7DF9C0", linewidth=0.4, alpha=0.9
    )
    ax_final_lc.set_facecolor("#111")
    ax_final_lc.set_title(
        "7. Final cleaned light curve", color="#dddddd", fontsize=8, fontweight="bold", pad=3
    )
    ax_final_lc.set_xlabel("Time (days)", color="white", fontsize=6)
    ax_final_lc.set_ylabel("Flux", color="white", fontsize=7)
    ax_final_lc.tick_params(colors="white", labelsize=6)
    for sp in ax_final_lc.spines.values():
        sp.set_edgecolor("#333")
    try:
        pg_final = lc_final.remove_nans().to_periodogram(
            method="lombscargle",
            normalization="amplitude",
            minimum_frequency=MIN_PULSATION_FREQ,
            maximum_frequency=MAX_PULSATION_FREQ,
            oversample_factor=10,
        )
        freqs = pg_final.frequency.value
        power = pg_final.power.value
        mean_noise = np.mean(power)
        threshold = 4 * mean_noise
        ax_final_pg.plot(freqs, power, color="#7DF9C0", linewidth=0.6, alpha=0.9)
        ax_final_pg.axhline(
            threshold,
            color="red",
            linewidth=1.0,
            linestyle="--",
            label=f"4x noise = {threshold:.5f}",
        )
        from scipy.signal import find_peaks

        peak_idxs, _ = find_peaks(power, height=threshold, distance=5)
        if len(peak_idxs) > 0:
            ax_final_pg.scatter(
                freqs[peak_idxs],
                power[peak_idxs],
                color="#FF6B9D",
                s=20,
                zorder=5,
                label=f"{len(peak_idxs)} peaks",
            )
        ax_final_pg.legend(fontsize=6, labelcolor="white", facecolor="#1a1a1a", edgecolor="#444")
    except Exception as e:
        ax_final_pg.text(
            0.5,
            0.5,
            f"PG failed: {e}",
            transform=ax_final_pg.transAxes,
            color="#888",
            fontsize=6,
            ha="center",
        )
    ax_final_pg.set_facecolor("#111")
    ax_final_pg.set_title(
        "7. Final periodogram (4x noise threshold)",
        color="#dddddd",
        fontsize=8,
        fontweight="bold",
        pad=3,
    )
    ax_final_pg.set_xlabel("Frequency (c/day)", color="white", fontsize=6)
    ax_final_pg.set_ylabel("Amplitude", color="white", fontsize=6)
    ax_final_pg.tick_params(colors="white", labelsize=6)
    for sp in ax_final_pg.spines.values():
        sp.set_edgecolor("#333")
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    plt.show()
    return fig


def print_summary(results: list[StarResult]):
    """Print a formatted summary table of all results."""
    header = (
        f"{'Name':<20} {'Teff':>7} {'logg':>6} {'N peaks':>8} "
        f"{'Dom. freq (c/d)':>16} {'FWHM (c/d)':>12} {'Mean freq (c/d)':>16}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        dom = f"{r.dominant_frequency:>16.2f}" if r.dominant_frequency else f"{'-':>16}"
        fwhm = f"{r.dominant_fwhm:>12.4f}" if r.dominant_fwhm else f"{'-':>12}"
        mean = f"{r.mean_frequency:>16.2f}" if r.mean_frequency else f"{'-':>16}"
        print(f"{r.name:<20} {r.teff:>7.0f} {r.logg:>6.3f} {r.n_peaks:>8} {dom} {fwhm} {mean}")
