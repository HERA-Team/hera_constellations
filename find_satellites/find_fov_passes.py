"""
find_fov_passes.py

Batch FOV-pass finder: takes many satellites' TLEs, propagates them with
SGP4 across a given observation window, restricted to night-time hours at
HERA (Sun below the local horizon), and finds every UTC timestamp at which
each satellite is inside HERA's field of view, taken to be a circular disk
of angular radius `fov_angular_radius` centred on HERA's zenith.

From a notebook or another module:

    import sys
    sys.path.insert(0, "<path to hera_constellations>/find_satellites")
    from astropy import units
    import find_fov_passes as ffp

    # One night, one TLE per satellite
    t0, t_end = ffp.observation_window(day="2022-11-13")
    passes = ffp.find_fov_passes("starlink_tles.txt", t0, t_end, 5 * units.s)
    p = passes["STARLINK-1234"]
    p.time.iso, p.alt, p.az, p.zensep    # in-beam samples only

    # A whole season, each night propagated with its own daily TLE
    t0, t_end = ffp.observation_window(season=2022)
    tles = ffp.read_daily_tles("tle/daily")
    passes = ffp.find_fov_passes(tles, t0, t_end, 50 * units.s)

    # Or at any times you like, e.g. a UVData file's own timestamps
    passes = ffp.in_beam_samples(tles, Time(jds, format="jd"))

SGP4 runs on every satellite at many timestamps at once, and the
TEME -> ITRS -> AltAz conversion is applied to the whole (Nsat, Ntimes)
array in one astropy call, via satellite_positions.satellite_altaz(). Times
are processed in chunks (and, with daily TLEs, one night at a time), so
memory stays bounded for a season-long run.

From the command line, the same search writes its results to disk:

Outputs (written to --outdir, the current working directory by default):
    - <SATELLITE_NAME>_results.csv: a few '#'-prefixed comment lines
      (satellite name, TLE used, time_delta) followed by a CSV header and
      one data row per night-time sample when the satellite was inside
      HERA's FOV: timestamp,alt_deg,az_deg,zensep_deg (zensep = angular
      distance from HERA's zenith). No rows means the satellite never
      passed through the FOV in this time range. One independent file per
      satellite.
      If a satellite's CSV already exists and was generated with the same
      time_delta this run would use, it's skipped rather than
      re-propagated. Pass --overwrite to force recomputation regardless.

    - Running_details.txt: the run's physical parameters (time range, FOV,
      time step, HERA location), plus wall-clock time,
      peak memory (RSS) and other resource-usage stats for the whole run.

Usage:
    python find_fov_passes.py TLE_FILE --day 2022-11-13 [--outdir OUTDIR]
    python find_fov_passes.py TLE_FILE --season 2022 [--outdir OUTDIR]
    python find_fov_passes.py DAILY_TLE_DIR --season 2022 [--outdir OUTDIR]

    tle (required) is either:
    - a single TLE file, listing satellites in the standard 3-line format
      (name, TLE line 1, TLE line 2), blank lines ignored - see
      utils.read_tle_file(); or
    - a directory of daily TLE files (<date>_<constellation>_tles.txt, as
      written by fetch_constellation_tles.py --season), --season mode
      only. Each satellite is then propagated with its own
      closest-available TLE per night.

    --outdir defaults to the current directory, and is created if missing.

    Two options:
    --day DATE     a single night: e.g. --day 2022-11-13 covers the night that
                   starts at dusk on Nov 13 and ends at dawn on Nov 14.
    --season YEAR  a full observing season: Sept 1 of YEAR to Apr 30 of
                   YEAR+1, e.g. --season 2022 for 2022-09-01 - 2023-04-30.

    --time-delta overrides the sampling cadence in seconds (default: 5 s
    for --day, 50 s for --season).
"""

import argparse
import glob
import os
import re
import resource
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
from astropy import units
from astropy.time import Time
from tqdm import tqdm

from parameters import hera_lat, hera_lon, hera_alt, hera_location, fov_angular_radius
from satellite_positions import satellite_altaz
from utils import read_tle_file, make_time_grid, filter_to_night

# Upper limit on Nsat * Ntimes per satellite_altaz() call. Speed is the
# same anywhere from 250k to 4M samples per call (~0.6 us per sample), and
# each sample needs ~250 bytes while it's propagated, so this adds ~125 MB
# to the ~110 MB of imports. (On macOS, RSS reads several times higher,
# because freed memory stays counted until the OS reclaims it.)
DEFAULT_MAX_CHUNK_SAMPLES = 500_000


# ------------------------ Time window and TLEs ------------------------

def observation_window(day=None, season=None):
    """(t0, t_end) as UTC astropy Times, for one night or one season.

    day: 'YYYY-MM-DD'. Noon-to-noon UTC around it, so the single night
        starting at dusk that day falls entirely inside.
    season: int YEAR, for Sept 1 of YEAR to Apr 30 of YEAR+1.
    Pass exactly one.
    """
    if (day is None) == (season is None):
        raise ValueError("Pass exactly one of day or season.")
    if day is not None:
        day_start = Time(day, scale="utc")
        return day_start + 12 * units.hour, day_start + 36 * units.hour
    return (Time(f"{season}-09-01T00:00:00", format="isot", scale="utc"),
            Time(f"{season + 1}-04-30T23:59:00", format="isot", scale="utc"))


def night_times(t0, t_end, time_delta, location=hera_location):
    """A regular grid of times from t0 to t_end, every time_delta, keeping
    only those with the Sun below `location`'s horizon.

    time_delta: an astropy Quantity, or a number of seconds.
    Returns a 1-D astropy Time.
    """
    time_delta = units.Quantity(time_delta, units.s)
    return filter_to_night(make_time_grid(t0, t_end, time_delta), location)["time"]


def read_daily_tles(directory):
    """Read a directory of daily <YYYY-MM-DD>_<constellation>_tles.txt
    files (as written by fetch_constellation_tles.py --season).

    Returns {satellite_name: {'YYYY-MM-DD': (line1, line2)}}, one inner
    entry per day that satellite appears in a file.
    """
    tle_by_sat = {}
    for path in sorted(glob.glob(os.path.join(directory, "*_tles.txt"))):
        match = re.match(r"^(\d{4}-\d{2}-\d{2})_", os.path.basename(path))
        if not match:
            print(f"Warning: {path} doesn't match <date>_<constellation>_tles.txt; skipping.")
            continue
        date_str = match.group(1)
        for name, tle_line1, tle_line2 in read_tle_file(path):
            tle_by_sat.setdefault(name.strip(), {})[date_str] = (tle_line1, tle_line2)
    return tle_by_sat


def _normalize_tles(tles):
    """{name: (line1, line2)} or {name: {date: (line1, line2)}}, from any
    of the forms find_fov_passes()/in_beam_samples() accept. The second
    form means daily TLEs."""
    if isinstance(tles, (str, os.PathLike)):
        tles = read_daily_tles(tles) if os.path.isdir(tles) else read_tle_file(tles)
    if isinstance(tles, dict):
        return {name.strip(): value for name, value in tles.items()}

    by_name = {}
    for name, line1, line2 in tles:
        name = name.strip()
        if name in by_name:
            warnings.warn(f"{name} appears more than once in the TLEs; using its last entry.")
        by_name[name] = (line1, line2)
    return by_name


def _night_labels(times):
    """utils.night_label() for every element of a Time array at once."""
    return np.array([iso.split()[0] for iso in (times - 12 * units.hour).iso])


def _resolve_daily_dates(tle_by_date, nights):
    """For each night label in `nights`, which key of tle_by_date to use:
    that night's own date if present, otherwise the nearest date there,
    with a tie going to the earlier date."""
    dates = sorted(tle_by_date)
    d = np.array(dates, dtype="datetime64[D]")
    n = np.array(nights, dtype="datetime64[D]")
    above = np.searchsorted(d, n)                 # first date >= night
    lo = np.clip(above - 1, 0, len(d) - 1)
    hi = np.clip(above, 0, len(d) - 1)
    use_hi = (d[hi] - n) < (n - d[lo])            # strictly closer only
    return [dates[i] for i in np.where(use_hi, hi, lo)]


# ---------------------------- Propagation -----------------------------

@dataclass
class InBeamSamples:
    """One satellite's samples inside the FOV, in the order of the times
    searched (chronological, for find_fov_passes()). Empty if it never
    entered the FOV."""
    idx: np.ndarray     # (N,) positions of these samples within the times searched
    time: Time          # (N,) UTC
    alt: np.ndarray     # (N,) deg above the horizon
    az: np.ndarray      # (N,) deg, east of north
    zensep: np.ndarray  # (N,) deg from zenith


def _time_blocks(n_times, nights, max_len):
    """(start, stop) slices covering range(n_times), each at most max_len
    long and, if `nights` is given, never spanning two nights."""
    if nights is None:
        bounds = [0, n_times]
    else:
        bounds = [0, *(np.flatnonzero(nights[1:] != nights[:-1]) + 1), n_times]
    blocks = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        for s in range(start, stop, max_len):
            blocks.append((s, min(s + max_len, stop)))
    return blocks


def in_beam_samples(tles, times, location=hera_location, fov_radius=fov_angular_radius,
                    max_chunk_samples=DEFAULT_MAX_CHUNK_SAMPLES, progress=False):
    """Every sample of `times` at which each satellite is within
    `fov_radius` of `location`'s zenith.

    tles: any of
        - a list of (name, line1, line2), as from utils.read_tle_file() or
          satellite_positions.read_tles(): one TLE per satellite for all
          of `times`;
        - {name: (line1, line2)}: the same, keyed by name;
        - {name: {'YYYY-MM-DD': (line1, line2)}}, as from
          read_daily_tles(): each night (labeled as by utils.night_label())
          uses that night's own TLE, or the nearest date available, with a
          tie going to the earlier date;
        - a path to a TLE file, or to a directory of daily TLE files.
    times: 1-D astropy Time, or UTC Julian Dates.
    location, fov_radius: observing site (EarthLocation) and beam radius
        (Quantity, or deg). Default to HERA's.
    max_chunk_samples: cap on Nsat * Ntimes per propagation call, which
        sets peak memory.
    progress: show a tqdm progress bar over time chunks.

    Returns {name: InBeamSamples}, for every satellite in `tles`. Samples
    where SGP4 fails (e.g. after a satellite decays) are never in-beam.
    """
    if not isinstance(times, Time):
        times = Time(np.asarray(times, dtype=float), format="jd", scale="utc")
    times = times.reshape(-1)
    fov_deg = units.Quantity(fov_radius, units.deg).to_value(units.deg)

    tles = _normalize_tles(tles)
    names = list(tles)
    n_sat = len(names)
    daily = any(isinstance(value, dict) for value in tles.values())
    if daily and not all(isinstance(value, dict) for value in tles.values()):
        raise ValueError("Mix of daily ({date: (line1, line2)}) and single TLEs.")

    nights = None
    if daily:
        nights = _night_labels(times)
        unique_nights = sorted(set(nights))
        # A satellite with no TLEs at all is never propagated.
        propagated = np.array([k for k, name in enumerate(names) if tles[name]], dtype=int)
        # resolved[night][j] = (line1, line2) for satellite names[propagated[j]].
        resolved = {night: [] for night in unique_nights}
        for k in propagated:
            tle_by_date = tles[names[k]]
            for night, d in zip(unique_nights,
                                _resolve_daily_dates(tle_by_date, unique_nights)):
                resolved[night].append(tle_by_date[d])
    else:
        propagated = np.arange(n_sat)

    max_len = max(1, max_chunk_samples // max(len(propagated), 1))
    blocks = _time_blocks(len(times), nights, max_len) if len(propagated) else []

    hit_sat, hit_t, hit_alt, hit_az = [], [], [], []
    for start, stop in tqdm(blocks, desc="Time chunks", disable=not progress):
        if daily:
            block_tles = [(names[k], *lines)
                          for k, lines in zip(propagated, resolved[nights[start]])]
        else:
            block_tles = [(name, *tles[name]) for name in names]

        pos = satellite_altaz(block_tles, times[start:stop], location=location)
        with np.errstate(invalid="ignore"):  # NaN where SGP4 failed
            in_beam = (90.0 - pos.alt) <= fov_deg
        sat_i, t_i = np.nonzero(in_beam)

        hit_sat.append(propagated[sat_i])
        hit_t.append(t_i + start)
        hit_alt.append(pos.alt[sat_i, t_i])
        hit_az.append(pos.az[sat_i, t_i])

    if hit_sat:
        hit_sat = np.concatenate(hit_sat)
        hit_t, hit_alt, hit_az = (np.concatenate(x) for x in (hit_t, hit_alt, hit_az))
    else:
        hit_sat = hit_t = np.zeros(0, dtype=int)
        hit_alt = hit_az = np.zeros(0)

    # Blocks run in time order and np.nonzero is row-major, so a stable sort
    # by satellite leaves each satellite's samples in time order.
    order = np.argsort(hit_sat, kind="stable")
    hit_sat, hit_t, hit_alt, hit_az = (x[order] for x in (hit_sat, hit_t, hit_alt, hit_az))
    splits = np.searchsorted(hit_sat, np.arange(n_sat + 1))

    results = {}
    for k, name in enumerate(names):
        sl = slice(splits[k], splits[k + 1])
        results[name] = InBeamSamples(
            idx=hit_t[sl],
            time=times[hit_t[sl]],
            alt=hit_alt[sl],
            az=hit_az[sl],
            zensep=90.0 - hit_alt[sl],
        )
    return results


def find_fov_passes(tles, t0, t_end, time_delta, location=hera_location,
                    fov_radius=fov_angular_radius,
                    max_chunk_samples=DEFAULT_MAX_CHUNK_SAMPLES, progress=False):
    """Every night-time sample from t0 to t_end, every time_delta, at which
    each satellite in `tles` is within `fov_radius` of `location`'s zenith.

    t0, t_end: astropy Times, e.g. from observation_window().
    time_delta: an astropy Quantity, or a number of seconds. It needs to be
        shorter than a pass through the beam (as brief as ~7 s for a fast
        LEO satellite), or passes get stepped over.
    The other arguments, and the return value, are as for in_beam_samples().
    """
    times = night_times(t0, t_end, time_delta, location)
    return in_beam_samples(tles, times, location=location, fov_radius=fov_radius,
                           max_chunk_samples=max_chunk_samples, progress=progress)


# ---------------------------- Output files ----------------------------

def results_csv_path(outdir, satellite_name):
    """<outdir>/<SATELLITE_NAME>_results.csv, spaces replaced by underscores."""
    return os.path.join(outdir, f"{satellite_name.replace(' ', '_')}_results.csv")


def results_csv_matches(path, time_delta_s, tle_source=None):
    """Whether `path` exists and its header records this time_delta_s and
    tle_source (None for a single-TLE-file run), so it can be skipped."""
    if not os.path.exists(path):
        return False
    existing_delta_s = None
    existing_tle_source = None
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break  # comment header always comes first; nothing more to find
            if line.startswith("# time_delta_s:"):
                try:
                    existing_delta_s = float(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("# tle_source:"):
                existing_tle_source = line.split(":", 1)[1].strip()
    return existing_delta_s == time_delta_s and existing_tle_source == tle_source


def write_results_csv(path, satellite_name, samples, time_delta_s,
                      tle_lines=None, tle_source=None):
    """Write one satellite's InBeamSamples in the format find_busy.py,
    find_busiest.py and phase_data/phase_to_satellites.py read.

    Give tle_lines=(line1, line2) for a single-TLE-file run, or tle_source
    (the daily TLE directory) for a daily-TLE run.
    """
    with open(path, "w") as f:
        f.write(f"# satellite: {satellite_name}\n")
        if tle_source is not None:
            f.write(f"# tle_source: {tle_source}\n")
        else:
            f.write(f"# tle_line1: {tle_lines[0]}\n")
            f.write(f"# tle_line2: {tle_lines[1]}\n")
        f.write(f"# time_delta_s: {time_delta_s}\n")
        f.write("timestamp,alt_deg,az_deg,zensep_deg\n")
        for iso, alt, az, zensep in zip(samples.time.iso, samples.alt, samples.az,
                                        samples.zensep):
            f.write(f"{iso},{alt:.6f},{az:.6f},{zensep:.6f}\n")


def write_running_details(path, times, time_delta, fov_radius, start_wall):
    """Print the run's wall time, memory and CPU use, and write them to
    `path` along with the run's parameters."""
    proc = psutil.Process(os.getpid())
    usage_self = resource.getrusage(resource.RUSAGE_SELF)
    usage_ch = resource.getrusage(resource.RUSAGE_CHILDREN)

    user_total = usage_self.ru_utime + usage_ch.ru_utime
    system_total = usage_self.ru_stime + usage_ch.ru_stime
    minflt_total = usage_self.ru_minflt + usage_ch.ru_minflt    # minor (reclaim) page faults
    majflt_total = usage_self.ru_majflt + usage_ch.ru_majflt    # major (I/O) page faults
    invol_total = usage_self.ru_nivcsw + usage_ch.ru_nivcsw     # involuntary context switches
    vol_total = usage_self.ru_nvcsw + usage_ch.ru_nvcsw         # voluntary context switches
    inb_total = usage_self.ru_inblock + usage_ch.ru_inblock     # block input operations
    outb_total = usage_self.ru_oublock + usage_ch.ru_oublock    # block output operations
    swaps_total = usage_self.ru_nswap + usage_ch.ru_nswap       # number of swaps

    # ru_maxrss is the *peak* RSS already, so take the max (not the sum)
    # across self and children.
    peak_rss_kb = max(usage_self.ru_maxrss, usage_ch.ru_maxrss)
    mem = proc.memory_info().rss / 1024**2   # current RSS of this process, in MB

    wall = time.time() - start_wall
    cpu_pct = 100.0 * (user_total + system_total) / wall

    print("\n")
    print(f"Elapsed wall time (Running time): {wall:.1f} s")
    print(f"Peak memory (RSS), from getrusage: {peak_rss_kb/1024:.1f} MB, psutil RSS: {mem:.1f} MB")
    print(f"CPU used: {user_total + system_total:.5f} s  ({cpu_pct:.3f}% of wall), cores =~ {cpu_pct/100:.2f}")

    with open(path, 'w') as f:
        f.write("Run Parameters \n")
        f.write("=============================================\n\n")
        f.write(f"Time considered (night-time only, Sun below horizon at HERA): "
                f"from {times[0].iso} to {times[-1].iso}\n")
        f.write(f"Effective FOV of HERA: {fov_radius}\n")
        f.write(f"Time delta = {time_delta}, Number of night-time samples = {len(times)}\n")
        f.write(f"HERA location: lat={hera_lat}, lon={hera_lon}, alt={hera_alt}\n\n")

        f.write("Code Running Details \n")
        f.write("=============================================\n\n")
        f.write(f"Elapsed wall time (Running time): {wall:.1f} s\n")
        f.write(f"Peak memory (RSS), from getrusage: {peak_rss_kb/1024:.1f} MB, psutil RSS: {mem:.1f} MB\n")
        f.write(f"CPU used: {user_total + system_total:.5f} s  ({cpu_pct:.3f}% of wall), cores =~ {cpu_pct/100:.2f}\n\n")

        f.write("Some other details\n")
        f.write("-----------------------------------\n")
        f.write(f"Maximum resident set size (kbytes): {peak_rss_kb}\n")
        f.write(f"Major (requiring I/O) page faults:   {majflt_total}\n")
        f.write(f"Minor (reclaiming a frame) page faults: {minflt_total}\n")
        f.write(f"Voluntary context switches:   {vol_total}\n")
        f.write(f"Involuntary context switches: {invol_total}\n")
        f.write(f"File system inputs:  {inb_total}\n")
        f.write(f"File system outputs: {outb_total}\n")
        f.write(f"Swaps: {swaps_total}\n")

    print(f"Code running resource details printed to: {path} \n")


# -------------------------------- CLI ---------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Batch FOV-pass finder: propagate many satellites' TLEs "
                     "with SGP4 and record every night-time timestamp and "
                     "position at which each one is inside HERA's FOV.",
    )
    parser.add_argument(
        "tle",
        help="Either a single TLE file (standard 3-line format: name, TLE "
             "line 1, TLE line 2; blank lines ignored), or a directory of "
             "daily TLE files (one <date>_<constellation>_tles.txt per "
             "day), --season mode only.",
    )
    parser.add_argument(
        "--outdir", default=".",
        help="Directory to write <SATELLITE_NAME>_results.csv and "
             "Running_details.txt to (created if it doesn't exist). "
             "Defaults to the current directory.",
    )
    window = parser.add_mutually_exclusive_group(required=True)
    window.add_argument(
        "--day", metavar="YYYY-MM-DD",
        help="Restrict to the single night starting on this date.",
    )
    window.add_argument(
        "--season", type=int, metavar="YEAR",
        help="Restrict to the full observing season from Sept 1 of YEAR to "
             "Apr 30 of YEAR+1, e.g. --season 2022 for 2022-09-01 - "
             "2023-04-30.",
    )
    parser.add_argument(
        "--time-delta", type=float, default=None,
        help="Sampling cadence, in seconds. Defaults to 5 s for --day, or "
             "50 s for --season.",
    )
    parser.add_argument(
        "--no-progress", action="store_true",
        help="Disable the tqdm progress bar over time chunks.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Recompute every satellite even if its <SAT>_results.csv "
             "already exists with a matching time_delta. By default, a "
             "satellite is skipped (not re-propagated) if its results file "
             "is already there.",
    )
    args = parser.parse_args(argv)

    if not os.path.exists(args.tle):
        parser.error(f"tle: {args.tle} does not exist.")
    if os.path.isdir(args.tle) and args.day:
        parser.error("a directory of daily TLE files requires --season, not --day.")

    return args


def main(argv=None):
    start_wall = time.time()
    print("Start running code")
    args = parse_args(argv)
    # tle is a directory of daily TLE files (--season only) rather than one file.
    daily_tles = os.path.isdir(args.tle)

    t0, t_end = observation_window(day=args.day, season=args.season)
    # --time-delta overrides; otherwise 5 s for --day or 50 s for --season
    # (needs to be finer than the shortest possible pass through the FOV,
    # as brief as ~7 s for a fast LEO satellite, so a pass isn't stepped
    # over between samples).
    default_time_delta = 5.0 if args.day else 50.0
    time_delta = (args.time_delta if args.time_delta is not None
                  else default_time_delta) * units.s
    time_delta_s = time_delta.to_value(units.s)

    times = night_times(t0, t_end, time_delta, hera_location)
    if len(times) == 0:
        raise SystemExit(f"No night-time samples at HERA between {t0.iso} and {t_end.iso}.")

    print(f"\nObservation time considered (night-time only, Sun below horizon on site): "
          f"\nfrom {times[0].iso} \nto {times[-1].iso}")
    print("\nFOV of HERA:", fov_angular_radius*2.)
    print(f"\nTime delta: {time_delta} ")

    if daily_tles:
        tles = read_daily_tles(args.tle)
        # A single TLE pair doesn't mean anything with a daily TLE directory.
        tle_source = str(Path(args.tle).resolve())
        print(f"\nTLE directory {args.tle}: {len(tles)} satellites across "
              f"{len(glob.glob(os.path.join(args.tle, '*_tles.txt')))} daily TLE files.")
    else:
        tles = _normalize_tles(read_tle_file(args.tle))
        tle_source = None

    os.makedirs(args.outdir, exist_ok=True)

    to_run = {}
    for name, value in tles.items():
        path = results_csv_path(args.outdir, name)
        if not args.overwrite and results_csv_matches(path, time_delta_s, tle_source):
            print(f"\nSkipping {name}: {path} already exists with matching "
                  f"time_delta={time_delta_s} s and TLE source (use --overwrite to force).")
        else:
            to_run[name] = value

    print(f'\nComputing satellite positions over {len(times)} timestamps '
          f'for {len(to_run)} satellites ({len(tles) - len(to_run)} skipped).')

    passes = in_beam_samples(to_run, times, location=hera_location,
                             fov_radius=fov_angular_radius,
                             progress=not args.no_progress)
    for name, samples in passes.items():
        write_results_csv(results_csv_path(args.outdir, name), name, samples, time_delta_s,
                          tle_lines=None if daily_tles else to_run[name],
                          tle_source=tle_source)

    write_running_details(os.path.join(args.outdir, "Running_details.txt"),
                          times, time_delta, fov_angular_radius, start_wall)


if __name__ == "__main__":
    main()
