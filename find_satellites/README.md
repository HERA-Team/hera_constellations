# find_satellites

Finds when satellite constellations (Starlink, Orbcomm) pass through HERA's
field of view (approximated to be a 5deg radius disk centred on zenith) on a given night or over a whole season, identifies the moment with the most
satellites simultaneously in the beam, and plots their sky trajectories
during that window.

## Setup

```bash
pip install -r requirements.txt
```

### TLEs come from a local archive, never from Space-Track's API

Every script reads TLEs from a local archive, built once from
[Space-Track](https://www.space-track.org)'s yearly bulk TLE files. Don't
write code that queries Space-Track's `gp_history` class: their
[API use guidelines](https://www.space-track.org/documentation) allow each
object's history to be downloaded only once, and accounts that download it
again get suspended. Earlier versions of `fetch_constellation_tles.py` did
exactly that.

To build the archive (once per year of data and constellation, ideally on
shared group storage so that nobody repeats it):

1. Get the yearly bundle(s). On NRAO, every bundle through 2025 is already
   in `/lustre/aoc/projects/hera/satellite_TLEs`, with checksums and a
   README on where they came from; use those, and add new years there.
   Elsewhere, download them by hand. On
   <https://www.space-track.org/documentation>, under API Use Guidelines >
   API Throttling, the `GP_HISTORY` row of the table links to "our cloud
   storage site", a public Sync.com folder (no login needed). It holds one
   zip per calendar year, `tle2005.txt.zip` ... `tle2025.txt.zip`, with 2004
   split into eight parts. A HERA season spans two calendar years, so take
   both (e.g. `tle2024.txt.zip` and `tle2025.txt.zip` for 2024-25). The
   current year isn't there until after it ends: the 2024 and 2025 files
   appeared in early January of the following year. The files are large
   (`tle2025.txt.zip` is 1.1 GB, 2.9 GB unzipped), but `tle_archive.py`
   reads them without unzipping.
2. The bundles hold plain 2-line TLEs, which carry no names, so also get a
   satellite catalog that maps NORAD numbers to names: Space-Track's
   `satcat` class as JSON or CSV (at most once a day, after 17:00 UTC), or
   [CelesTrak's `satcat.csv`](https://celestrak.org/pub/satcat.csv). Use
   one newer than the bundle, so that it names every satellite in it.
3. Extract the constellation:

   ```bash
   python tle_archive.py --bundles tle2022.txt.zip tle2023.txt.zip \
       --constellation STARLINK --satcat satcat.csv --archive /path/to/tle_archive
   export TLE_ARCHIVE=/path/to/tle_archive   # read by every script below
   ```

   For 2025 this takes about a minute per constellation and bundle. It
   keeps 7.1 million Starlink TLEs (1.1 GB) and 52 thousand Orbcomm TLEs
   (8 MB). Bundles can be added one year at a time. A year's bundle also
   holds TLEs from the year before, mostly its last day; those are merged
   into the days already archived, and exact duplicates are dropped.

## Modules

- **`run_pipeline.py`**: end-to-end pipeline for one constellation on one
  night: reads TLEs from the archive, finds every FOV crossing, locates the busiest moment,
  and plots the trajectories around it. See the usage example below.
- **`tle_archive.py`** builds the local TLE archive from Space-Track's
  yearly bulk TLE files (see Setup), and reads TLEs back out of it.
- **`fetch_constellation_tles.py`** reads archival TLEs of every satellite
  in a named constellation from the TLE archive (`--archive`, or
  `TLE_ARCHIVE`), and writes them out in the 3-line (name / line1 / line2)
  format the other scripts expect. With
  `--date`, it writes one file (`--out`) holding each satellite's TLE
  closest to that date, searched within ±3 days of it. With `--season`, it
  writes one file per day of the season into a directory (`--outdir`).
- **`find_fov_passes.py`** is a batch FOV-pass finder: propagates every
  satellite with SGP4 across a night or a full observing season,
  restricted to night-time hours at the HERA location,
  and writes out every timestamp + position at which each one is
  inside the FOV. Its required `tle` argument is either a single TLE file,
  or (`--season` only) a directory of daily TLE files, in which case each
  night uses that night's own TLEs. Produces one `<SATELLITE_NAME>_results.csv`
  per satellite plus a `Running_details.txt` with run parameters and
  resource usage. The same search can be run from a notebook without
  writing files, as `find_fov_passes.find_fov_passes(tles, t0, t_end,
  time_delta)`, which returns each satellite's in-beam times, alt, az and
  zenith separation (see the module docstring). Propagation is vectorized
  over satellites and times through `satellite_positions.satellite_altaz()`.
- **`find_busy.py`** reads `find_fov_passes.py`'s `*_results.csv` output
  and reports either the busiest/quietest calendar date across the
  observation window (`day` mode) or the busiest/quietest time-of-day across
  all nights (`time` mode).
- **`beam_vs_starlink.py`** propagates satellites over a given time
  window, keeps only the positions inside HERA's beam, and plots their
  RA/Dec trajectories together with the beam's drifting outline. The window
  is set with `--start`/`--end`; without them, it defaults to 23:50-23:59 UTC
  on the date of the TLE file (the median epoch of its TLEs). Can reuse
  `find_fov_passes.py`'s output (`--from-passes-dir`) to skip re-propagating
  satellites that never cross the beam in the window.
- **`parameters.py`** holds shared physical/geometry constants.
- **`utils.py`** holds shared functions such as TLE file
  parsing, building a time grid, filtering to night-time samples, the
  SGP4 -> TEME -> ITRS -> AltAz propagation loop.

## Example: running the full pipeline

`run_pipeline.py` runs in one of two modes: `--day` for a single night, or
`--season` for a whole observing season. You must pass exactly one of them.

### One night (`--day`)

```bash
python run_pipeline.py --day 2022-11-13 --constellation Starlink
```

This runs, for the night starting on 2022-11-13 (dusk that day to dawn the
next):

1. Read TLEs for every Starlink satellite from the TLE archive: one
   snapshot per satellite, the one closest to that date
   (`fetch_constellation_tles.py`).
2. Find every FOV crossing that night (`find_fov_passes.py`).
3. Find the busiest moment, ie the timestamp with the most satellites
   simultaneously in the beam (`find_busy.py`).
4. Plot the RA/Dec trajectories of every satellite in the beam during a
   window centred on that moment (`beam_vs_starlink.py`).

### A full season (`--season`)

```bash
python run_pipeline.py --season 2022 --constellation Orbcomm
```

`--season YEAR` covers HERA's observing season, from 1 September of `YEAR`
to 30 April of `YEAR+1` (here 2022-09-01 to 2023-04-30). The steps are the
same, with three differences:

1. One TLE snapshot per day in the season is read from the archive, so
   that the TLE used to predict each night's trajectories is accurate.
2. Instead of the busiest moment, the pipeline finds the busiest night. \
   A night is labelled by the UTC date it starts on.
3. The trajectory plot covers that whole night, dusk to dawn.

A season run reads and propagates far more data than a single night, so
it takes longer. Finding the FOV crossings (step 2) takes about a minute
and a half per 500 satellites over a whole season. Step 4 propagates the
whole busiest night at 1 s cadence in about a minute for 3000 satellites,
then spends a few minutes drawing the beam outline once per second.

### Optional flags

```bash
python run_pipeline.py --day 2022-11-13 --constellation Orbcomm \
    --window-minutes 15 --outdir my_runs --no-progress
```

- `--window-minutes`: width of the trajectory-plot window (default: 10 minutes).
  Can only be used with the `--day` option.
- `--tle-archive`: the TLE archive to read (default: `TLE_ARCHIVE`).
- `--top-n`: how many of the busiest moments (`--day`) or nights
  (`--season`) to list in `pipeline_summary.txt` (default: 5).
- `--limit` caps the number of satellites propagated in the trajectory plot
  (step 4 only), for a quick test run.
- `--outdir` specifies the base directory for outputs (default: `Pipeline_runs/` next to
  the script).
- `--no-progress` disables the progress bars.

### Outputs

Outputs land under `<outdir>/<constellation>_<label>/`, where `<label>` is
the date for `--day` (e.g. `Pipeline_runs/orbcomm_2022-11-13/`) or
`season_<YEAR>` for `--season` (e.g. `Pipeline_runs/orbcomm_season_2022/`):

| File | Description |
| --- | --- |
| `tle/<date>_<constellation>_tles.txt` | TLEs from the archive (step 1). `--day` only. |
| `tle/daily/<date>_<constellation>_tles.txt` | One TLE file per day of the season (step 1). `--season` only. |
| `fov_passes/<SATNAME>_results.csv` | Per-satellite FOV crossings (step 2). |
| `fov_passes/Running_details.txt` | Run parameters and resource usage (step 2). |
| `beam_busiest_window_<date>.png` | Trajectory plot (step 4). `<date>` is the `--day` date, or the busiest night for `--season`. |
| `beam_busiest_window_<date>_fov_times.txt` | Entry and exit times of each satellite in the trajectory plot (step 4). |
| `pipeline_summary.txt` | Busiest moment or night found and its satellite count, the `--top-n` busiest moments or nights with which satellites were in the beam, and paths to all of the above. |

The `fov_passes/` folder is what [`../phase_data/`](../phase_data/) reads.

For more detailed statistics (busy and quiet dates, which satellites never
passed on a given night, satellite positions at the busiest time), run
`find_busy.py` on a run's `fov_passes/` folder.

To list the busiest moments or nights again from an existing run, without
re-running the pipeline, use `find_busiest.py`:

```bash
python find_busiest.py Pipeline_runs/orbcomm_season_2022_1/fov_passes --season --top 10
python find_busiest.py Pipeline_runs/orbcomm_2022-11-15/fov_passes --day 2022-11-15 --top 5
```

Each script can also be run on its own - see the docstring at the top of
each file for its individual usage.
