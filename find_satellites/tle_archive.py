"""
tle_archive.py

A local archive of historical TLEs, built once from Space-Track's yearly
bulk TLE files, so that nothing in this repo queries Space-Track for
history.

Why: Space-Track's API use guidelines
(https://www.space-track.org/documentation) allow each object's
gp_history to be downloaded once ("1 per lifetime"), and for many objects
or long date ranges ask you to download their TLE files bundled by year
instead. Earlier versions of fetch_constellation_tles.py queried
gp_history for a whole constellation on every run, which breaks that rule
and gets accounts suspended.

One-time setup, per year of data and per constellation:
  1. Download the yearly bundle(s) by hand, from the link in the
     gp_history row of the API Use Guidelines table on
     https://www.space-track.org/documentation. Keep them on shared group
     storage, so that nobody needs to download them again.
  2. If the bundles hold plain 2-line TLEs, which carry no satellite
     names, you also need a satellite catalog mapping NORAD numbers to
     names: Space-Track's satcat class as JSON or CSV (their guidelines
     allow it once a day, after 17:00 UTC), or CelesTrak's satcat.csv.
  3. Build the archive:
         python tle_archive.py --bundles tle2022.txt.zip tle2023.txt.zip \
             --constellation STARLINK --satcat satcat.csv --archive /path/to/tle_archive

That writes <archive>/<constellation>/<YYYY-MM-DD>.txt: every element set
with an epoch on that UTC date, in 3-line format. Everything else reads
from there:
  - tles_near(): each satellite's TLE closest to a JD. Used by
    fetch_constellation_tles.py --date and satellite_positions.
  - write_daily_snapshots(): one TLE per satellite per day. Used by
    fetch_constellation_tles.py --season.

--archive (and every archive_dir argument below) defaults to the
TLE_ARCHIVE environment variable.

The bundle reader handles 2-line and 3-line TLE text, zipped (every file
in the zip is read), gzipped or plain. It does not read OMM (XML, KVN,
JSON or CSV element sets).
"""

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

J2000 = datetime(2000, 1, 1, 12)   # JD 2451545.0
ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # Alpha-5 catalog-number letters (no I or O)
FLUSH_EVERY = 200_000  # element sets buffered in memory before writing out


# ----------------------------- small helpers -----------------------------

def _archive_dir(archive_dir):
    """`archive_dir`, or the TLE_ARCHIVE environment variable if it's None."""
    archive_dir = archive_dir or os.environ.get("TLE_ARCHIVE")
    if not archive_dir:
        raise ValueError(
            "No TLE archive given: pass one, or set the TLE_ARCHIVE environment "
            "variable. See tle_archive.py for how to build one."
        )
    return Path(archive_dir)


def _constellation_dir(archive_dir, constellation):
    return _archive_dir(archive_dir) / constellation.lower()


def _jd_to_datetime(jd):
    return J2000 + timedelta(days=float(jd) - 2451545.0)


def _datetime_to_jd(dt):
    return 2451545.0 + (dt - J2000).total_seconds() / 86400.0


def _as_jd(jd):
    """A UTC JD from a float or an astropy Time (median, if an array)."""
    if hasattr(jd, "utc"):   # astropy Time, without importing astropy here
        jd = jd.utc.jd
    try:
        return float(jd)
    except TypeError:
        import numpy as np
        return float(np.median(jd))


def tle_satnum(line1):
    """NORAD catalog number from TLE line 1, including Alpha-5 numbers
    (e.g. 'A0001' = 100001)."""
    field = line1[2:7]
    if field[0].isalpha():
        return (10 + ALPHA5.index(field[0].upper())) * 10000 + int(field[1:])
    return int(field)


def tle_epoch(line1):
    """UTC epoch of a TLE, as a naive datetime, from line 1 columns 19-32."""
    yy = int(line1[18:20])
    year = 1900 + yy if yy >= 57 else 2000 + yy
    return datetime(year, 1, 1) + timedelta(days=float(line1[20:32]) - 1)


def is_debris(name):
    """True if an object name marks a debris fragment (ends in ' DEB')."""
    return name.strip().upper().endswith(" DEB")


def read_tle_file(path):
    """[(name, line1, line2)] from a 3-line TLE file."""
    with open(path) as fh:
        lines = [line.rstrip("\r\n") for line in fh if line.strip()]
    return [(lines[i].strip(), lines[i + 1], lines[i + 2]) for i in range(0, len(lines), 3)]


def write_tle_file(tles, path):
    """Write [(name, line1, line2)] as a 3-line TLE file."""
    with open(path, "w") as fh:
        for name, line1, line2 in tles:
            fh.write(f"{name}\n{line1}\n{line2}\n")


# ----------------------------- reading bundles ----------------------------

def _text_lines(path):
    """Every text line of a .zip (all of its files), .gz or plain file.

    In a zip, skips directories and the macOS metadata that some of
    Space-Track's bundles carry (`__MACOSX/` entries and `._*` files).
    """
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            for member in zf.infolist():
                name = member.filename
                if (member.is_dir() or name.startswith("__MACOSX/")
                        or Path(name).name.startswith("._")):
                    continue
                with zf.open(member) as raw:
                    yield from io.TextIOWrapper(raw, encoding="ascii", errors="replace")
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="ascii", errors="replace") as fh:
            yield from fh
    else:
        with open(path, encoding="ascii", errors="replace") as fh:
            yield from fh


def iter_elsets(path):
    """Yield (name, line1, line2) for every element set in a bundle file.

    Handles plain 2-line TLEs, where name is None, and 3-line TLEs, where a
    name line (with or without a leading '0 ') comes before each pair.
    Lines that fit neither are skipped. Trailing backslashes are dropped:
    most of Space-Track's yearly bundles end every line 1 with one.
    """
    name = line1 = None
    for raw in _text_lines(path):
        line = raw.rstrip("\r\n").rstrip("\\ ")
        if line.startswith("1 ") and len(line) >= 64:
            line1 = line
        elif line.startswith("2 ") and line1 is not None and line[2:7] == line1[2:7]:
            yield name, line1, line
            name = line1 = None
        elif line.startswith(("1 ", "2 ")):
            name = line1 = None   # a malformed or unpaired TLE line, not a name
        elif line.strip():
            name = line[2:].strip() if line.startswith("0 ") else line.strip()
            line1 = None


def read_satcat(path):
    """{NORAD number: object name} from a satellite catalog file:
    Space-Track's satcat class as JSON or CSV, or CelesTrak's satcat.csv."""
    text = Path(path).read_text()
    rows = json.loads(text) if text.lstrip().startswith("[") else csv.DictReader(io.StringIO(text))
    names = {}
    for row in rows:
        name = row.get("OBJECT_NAME") or row.get("SATNAME")
        norad = row.get("NORAD_CAT_ID")
        if name and norad:
            names[int(norad)] = name.strip()
    if not names:
        raise ValueError(f"{path}: found no OBJECT_NAME (or SATNAME) and NORAD_CAT_ID columns.")
    return names


# ----------------------------- building the archive -----------------------

def _merge_day(new, dest):
    """Rewrite day file `new` as the element sets already in `dest` (if it
    exists) followed by those of `new` not already present, with exact
    duplicates (same two TLE lines) dropped."""
    merged, seen = [], set()
    for path in (dest, new):
        if path.exists():
            for name, line1, line2 in read_tle_file(path):
                if (line1, line2) not in seen:
                    seen.add((line1, line2))
                    merged.append((name, line1, line2))
    write_tle_file(merged, new)


def build_archive(bundles, constellation, archive_dir=None, satcat=None):
    """Extract one constellation's element sets from bulk TLE files into the archive.

    Reads each bundle once, from start to end. It keeps element sets whose
    satellite name contains `constellation` (case-insensitive, like
    Space-Track's ~~ operator), drops debris (names ending ' DEB'), and
    writes them to <archive_dir>/<constellation>/<YYYY-MM-DD>.txt by UTC
    epoch date. Each day is merged with the file already in the archive for
    it, if any, dropping exact duplicates (same two TLE lines). So
    rebuilding is safe, and years can be added one at a time: a yearly
    bundle can hold TLEs from the last day of the previous year, and those
    are added to that day rather than replacing it.

    bundles: paths to bulk TLE files (see iter_elsets() for formats).
    satcat: {NORAD number: name}, or a path for read_satcat(). Required if
        the bundles hold unnamed 2-line TLEs. When given, its names are
        used even for 3-line TLEs.

    Returns {'elsets', 'satellites', 'first_day', 'last_day'}.
    """
    if isinstance(satcat, (str, os.PathLike)):
        satcat = read_satcat(satcat)
    match = constellation.upper()
    out_dir = _constellation_dir(archive_dir, constellation)
    tmp_dir = out_dir.parent / f".{out_dir.name}.building"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)

    buffers, n_buffered, n_elsets, sats = {}, 0, 0, set()

    def flush():
        for day, lines in buffers.items():
            with open(tmp_dir / f"{day}.txt", "a") as fh:
                fh.writelines(lines)
        buffers.clear()

    for bundle in bundles:
        for name, line1, line2 in iter_elsets(bundle):
            satnum = tle_satnum(line1)
            if satcat is not None:
                name = satcat.get(satnum, name)
            elif name is None:
                raise ValueError(
                    f"{bundle} has unnamed 2-line TLEs (e.g. NORAD {satnum}). Pass a "
                    "satellite catalog (satcat) to map NORAD numbers to names."
                )
            if name is None or match not in name.upper() or is_debris(name):
                continue
            day = tle_epoch(line1).date().isoformat()
            buffers.setdefault(day, []).append(f"{name}\n{line1}\n{line2}\n")
            sats.add(satnum)
            n_elsets += 1
            n_buffered += 1
            if n_buffered >= FLUSH_EVERY:
                flush()
                n_buffered = 0
    flush()

    days = sorted(path.stem for path in tmp_dir.glob("*.txt"))
    if not days:
        shutil.rmtree(tmp_dir)
        raise ValueError(f"No {constellation} element sets found in {list(map(str, bundles))}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for day in days:
        new, dest = tmp_dir / f"{day}.txt", out_dir / f"{day}.txt"
        _merge_day(new, dest)
        os.replace(new, dest)
    shutil.rmtree(tmp_dir)
    with open(out_dir / "SOURCES.txt", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}: {days[0]} to {days[-1]}, "
                 f"{n_elsets} element sets, {len(sats)} satellites, from "
                 f"{', '.join(str(Path(b).resolve()) for b in bundles)}\n")
    return {"elsets": n_elsets, "satellites": len(sats), "first_day": days[0], "last_day": days[-1]}


# ----------------------------- reading the archive -------------------------

def _read_day(const_dir, day):
    """[(satnum, epoch_jd, name, line1, line2)] for one archived UTC day
    (a date), or None if the archive has no file for it."""
    path = const_dir / f"{day.isoformat()}.txt"
    if not path.exists():
        return None
    return [(tle_satnum(l1), _datetime_to_jd(tle_epoch(l1)), name, l1, l2)
            for name, l1, l2 in read_tle_file(path)]


def _closest(rows, target_jd, window_days):
    """[(name, line1, line2)], one per satellite: the row with epoch closest
    to target_jd, within window_days, sorted by NORAD number."""
    best = {}
    for satnum, epoch_jd, name, line1, line2 in rows:
        diff = abs(epoch_jd - target_jd)
        if diff <= window_days and (satnum not in best or diff < best[satnum][0]):
            best[satnum] = (diff, (name, line1, line2))
    return [best[satnum][1] for satnum in sorted(best)]


def _days_around(target_jd, window_days):
    """The UTC dates of every day overlapping target_jd +/- window_days."""
    first = _jd_to_datetime(target_jd - window_days).date()
    last = _jd_to_datetime(target_jd + window_days).date()
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def tles_near(archive_dir, constellation, jd, window_days=3.0):
    """Each satellite's archived TLE with epoch closest to `jd`, within
    +/- window_days.

    Replaces the Space-Track gp_history query that fetch_constellation_tles.py
    --date used to send, but reads only the local archive. Returns
    [(name, line1, line2)] sorted by NORAD number, which read_tles() and
    satellite_altaz() in satellite_positions accept.

    archive_dir: the archive (None means the TLE_ARCHIVE environment variable).
    jd: UTC Julian Date, or an astropy Time (its median, for an array).
    """
    target = _as_jd(jd)
    const_dir = _constellation_dir(archive_dir, constellation)
    days = [_read_day(const_dir, day) for day in _days_around(target, window_days)]
    if all(rows is None for rows in days):
        raise FileNotFoundError(
            f"No archived {constellation} TLEs within {window_days} days of "
            f"{_jd_to_datetime(target):%Y-%m-%d %H:%M} UTC in {const_dir}. Build "
            "the archive from that year's bundle: see tle_archive.py."
        )
    return _closest([row for rows in days if rows for row in rows], target, window_days)


def write_daily_snapshots(archive_dir, constellation, first_day, last_day, outdir,
                          window_days=3.0):
    """Write one TLE file per UTC date from first_day to last_day, inclusive.

    Each file, <outdir>/<date>_<constellation>_tles.txt, holds each
    satellite's archived TLE with epoch closest to noon UTC that day
    (within +/- window_days), the layout find_fov_passes.py reads as a
    daily-TLE directory. Days with no TLE in reach are skipped, so that
    readers fall back to the nearest day that has one. Writes an _SUCCESS
    file at the end.

    Returns the number of daily files written.
    """
    first_day, last_day = date.fromisoformat(str(first_day)), date.fromisoformat(str(last_day))
    const_dir = _constellation_dir(archive_dir, constellation)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cache, n_written, n_skipped = {}, 0, 0
    day = first_day
    while day <= last_day:
        target = _datetime_to_jd(datetime(day.year, day.month, day.day, 12))
        needed = _days_around(target, window_days)
        for d in needed:
            if d not in cache:
                cache[d] = _read_day(const_dir, d)
        for d in [d for d in cache if d < needed[0]]:
            del cache[d]   # never needed again: days only move forward
        tles = _closest([row for d in needed if cache[d] for row in cache[d]], target, window_days)
        if tles:
            write_tle_file(tles, outdir / f"{day}_{constellation.lower()}_tles.txt")
            n_written += 1
        else:
            n_skipped += 1
        day += timedelta(days=1)

    if n_written == 0:
        raise FileNotFoundError(
            f"No archived {constellation} TLEs between {first_day} and {last_day} in "
            f"{const_dir}. Build the archive from those years' bundles: see tle_archive.py."
        )
    with open(outdir / "_SUCCESS", "w") as fh:
        fh.write(f"{n_written} daily TLE files written for {first_day} to {last_day}, from "
                 f"{const_dir} ({n_skipped} days had no TLE within {window_days} days).\n")
    return n_written


# ----------------------------- command line ---------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundles", nargs="+", required=True,
                        help="Space-Track yearly bulk TLE files (.zip, .gz or text).")
    parser.add_argument("--constellation", required=True,
                        help="Name substring to keep, e.g. STARLINK or ORBCOMM.")
    parser.add_argument("--satcat", default=None,
                        help="Satellite catalog (Space-Track satcat JSON/CSV or CelesTrak "
                             "satcat.csv). Required if the bundles hold unnamed 2-line TLEs.")
    parser.add_argument("--archive", default=None,
                        help="Archive directory (default: the TLE_ARCHIVE environment variable).")
    args = parser.parse_args()

    summary = build_archive(args.bundles, args.constellation, args.archive, args.satcat)
    print(f"Archived {summary['elsets']} {args.constellation} element sets for "
          f"{summary['satellites']} satellites, {summary['first_day']} to {summary['last_day']}, "
          f"in {_constellation_dir(args.archive, args.constellation)}")


if __name__ == "__main__":
    main()
