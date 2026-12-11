"""
fetch_constellation_tles.py

Writes TLE files for every satellite in a constellation (matched by name,
e.g. STARLINK or ORBCOMM), in the 3-line (name / line1 / line2) format the
other scripts read, from a local TLE archive built by tle_archive.py. It
never contacts Space-Track.

Earlier versions queried Space-Track's gp_history API for the whole
constellation on every run. Space-Track allows each object's history to be
downloaded only once, and suspends accounts that download it again. Build
the archive once from their yearly bulk TLE files instead: see
tle_archive.py.

Usage:
In day mode:
    python fetch_constellation_tles.py --constellation STARLINK \
        --date 2022-11-13 --out TLE2023_satellite_tle_busiest.txt
In season mode:
    python fetch_constellation_tles.py --constellation ORBCOMM \
        --season 2022 --outdir orbcomm_season_2022/tle/daily

--archive gives the archive directory, and defaults to the TLE_ARCHIVE
environment variable.

Notes:
    - --date mode: only one TLE per satellite is kept, whichever has the
      epoch closest to --date, searched within +/- 3 days of --date.
    - --season YEAR mode: one TLE per satellite PER DAY across the whole
      season (Sept 1 YEAR to Apr 30 YEAR+1), each the closest to noon UTC
      that day within +/- 3 days, written to --outdir as
      <date>_<constellation>_tles.txt, one file per day. Days with no TLE
      that close are skipped.
    - Debris fragments (names ending in " DEB") were dropped when the
      archive was built.
"""

import argparse
import sys
from datetime import date

from astropy.time import Time

from tle_archive import tles_near, write_daily_snapshots, write_tle_file

WINDOW_DAYS = 3.0  # how far from the target time a TLE's epoch may be


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--constellation", required=True,
        help="Constellation name, e.g. STARLINK or ORBCOMM, as the archive was "
             "built with (case-insensitive).",
    )
    window = p.add_mutually_exclusive_group(required=True)
    window.add_argument(
        "--date",
        help="Date of interest, UTC, e.g. 2022-11-13 or 2022-11-13T00:10:00. "
             "One TLE per satellite, closest to this date, written to --out.",
    )
    window.add_argument(
        "--season", type=int, metavar="YEAR",
        help="Full observing season, Sept 1 of YEAR to Apr 30 of YEAR+1, "
             "e.g. --season 2022 for 2022-09-01 - 2023-04-30. One TLE file "
             "PER DAY, each satellite's own closest-to-that-day record, "
             "written to --outdir.",
    )
    p.add_argument(
        "--archive", default=None,
        help="Local TLE archive built by tle_archive.py (default: the "
             "TLE_ARCHIVE environment variable).",
    )
    p.add_argument(
        "--out", default=None,
        help="Output TLE file path, 3-line format, --date mode only "
             "(default: <constellation>_tles.txt).",
    )
    p.add_argument(
        "--outdir", default=None,
        help="Output directory for one <date>_<constellation>_tles.txt "
             "per day, --season mode only (required with --season).",
    )
    args = p.parse_args()

    if args.date and args.outdir:
        p.error("--outdir is only valid with --season; use --out for --date mode.")
    if args.season and args.out:
        p.error("--out is only valid with --date mode; use --outdir for --season.")
    if args.season and not args.outdir:
        p.error("--season requires --outdir.")

    return args


def main():
    args = parse_args()
    try:
        if args.date:
            out_path = args.out or f"{args.constellation.lower()}_tles.txt"
            tles = tles_near(args.archive, args.constellation,
                             Time(args.date, scale="utc").jd, WINDOW_DAYS)
            if not tles:
                sys.exit(f"No {args.constellation} TLE within {WINDOW_DAYS} days of {args.date}.")
            write_tle_file(tles, out_path)
            print(f"Wrote {len(tles)} satellites to {out_path}")
        else:
            n_written = write_daily_snapshots(
                args.archive, args.constellation,
                date(args.season, 9, 1), date(args.season + 1, 4, 30),
                args.outdir, WINDOW_DAYS,
            )
            print(f"Wrote {n_written} daily TLE files to {args.outdir}")
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
