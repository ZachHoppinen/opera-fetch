# Changelog

## Unreleased

- The weekly live tests skip when ASF or Earthdata is down (a 5xx, a timeout, no
  connection) instead of reporting a regression. Rejected credentials still fail.

- A stack whose dates switch between VV+VH and HH+HV is no longer reported as empty.
  Coverage and the check for a pass with any data looked only at the first polarization,
  so where T154 over Svalbard alternates modes, the HH dates read as unobserved: with
  more of them than VV dates the median coverage was 0 and validation refused the stack
  with "no acquisition has a single finite pixel". A cell now counts as observed when any
  backscatter layer holds a value there (`validate.observed_anywhere`).

- The weekly live tests draw their area from a random stretch of the RTC archive rather
  than seven fixed sites, a third of weeks over a box wide enough to span several bursts
  and tracks, with Svalbard kept for a quarter of weeks as the HH+HV case.

- A reprocessed RTC granule replaces its original even when the two disagree about the
  acquisition time by milliseconds. Duplicates were matched on the
  `ZERO_DOPPLER_START_TIME` tag, and on T078 over Colorado ASF serves two processings of
  2024-10-30 and 2025-04-22 whose tags differ by 6 ms, so both were kept; joined into a
  pass they shared one timestamp and validation refused the stack ("1 timestamps appear
  more than once"). They are now matched on the whole-second stamp in the filename, as
  the CSLC reader already did.

- A pass that crosses a UTM zone line is one acquisition again. Each zone stamped its
  half from its own first burst, and on T049 at 108 W the 13N half came out six seconds
  before the 12N half; joined with `reproject_to`, every pass became two time steps on
  one day, each covering half the area. Passes are now stamped over every zone of a
  track at once, and once on one grid a track's zones are combined by the mosaic's own
  rules (`mosaic.combine`): real layers weighted by looks with the looks summed, masks
  by worst code, complex layers by one zone per cell for every date, with `burst_id`
  carried through. Two tracks at one timestamp stay two steps. A pass's timestamp is its
  earliest burst reaching the AOI, so it can differ by seconds between AOIs.

- A mosaic whose bursts do not all share every date no longer fails or loses its
  `platform`. The join across bursts padded a burst's `platform` with NaN on a date it
  lacked, which made the text an object array: chunked, as `read_burst` delivers it, dask
  refused to concatenate it (`Can not use auto rechunking with object dtype`), and in
  memory the averaged mosaic dropped `platform` altogether. `platform` and
  `absolute_orbit` describe an acquisition, so they now skip that join and each date
  takes them from whichever burst saw it, with `absolute_orbit` an integer again and
  text as wide as the widest burst gives it. Seen on T005 over Colorado in WY2026, where
  two IW1 bursts lack 2026-03-19 and 2026-06-30.
- Bursts that give one acquisition different platforms or orbits are warned about. They
  should agree, so a difference means two acquisitions were stamped as one pass; the
  first burst's value is kept.

- A first-wins mosaic, the default for CSLC, chooses a cell's burst once rather than once
  per date. It went through `combine_first`, which on a date one burst was missing filled
  the overlap from the neighbour, and two bursts share no phase (coherence 0.19 across
  the overlap of two T056 IW2 neighbours, phase difference uniform noise): a series taken
  from one burst on every date but that one decorrelates on that date across the whole
  overlap. The date now stays missing in that burst's cells.
- The mosaic says which burst each cell came from, in a `burst_id` layer of burst number
  times 10 plus subswath, 0 where none did, so a burst can be cut back out and a window
  kept from straddling the seam. `burst_code` turns a burst ID into that integer. The
  layer moves by nearest on reprojection, like a mask.

- A date pandas reads as no date at all is refused rather than sent to ASF. `""` becomes
  `NaT`, and asf_search takes a `NaT` without complaint: it reaches CMR as the literal
  string `"NaT"` in the temporal parameter. Handed the `""` itself asf_search does raise,
  so it was this conversion that laundered it. `None` is still how an open end is said.
- Every static layer says what it is. Only the incidence angles were described; the others
  kept the GeoTIFF's own tags, all 69 of them, so `number_of_looks` carried OPERA's
  processing software version and the date it ran, and a `_FillValue` a reader turns back
  into a gap. They now get units and a name like every other layer, and the static mask
  gets its `flag_meanings` too.

### Tests

The golden digests now record what each layer holds, not only a hash of it: the observed
and empty counts, the minimum, the first and ninety-ninth percentiles, the median, the
mean, the maximum and the standard deviation, to six significant figures. A hash says a
layer changed and nothing about how. These say what is in it, so the file can be read and
judged: gamma0 a linear power around 0.1, a local incidence angle around 0.77 radians,
a look count in the tens.

Two of the digests are built from real OPERA granules rather than synthetic ones, marked
`data` so they skip where the cache is absent and CI never sees them. They are what would
catch a unit lost at ingest, and they assert the physics before they trust the record:
gamma0 is a power ratio and not decibels, Sentinel-1 IW looks down at 30 to 45 degrees,
the mask holds only the codes OPERA defines.

## 0.2.2

Found by reading the same granules with two packages that share no code with this one.
sarvalanche reprojects every granule onto a reference grid and stacks the files; spicy_snow
does the same and takes an acquisition's instant and its track out of the filename where
this package reads the tags. Put on one grid over a real four-track cache, all three agree
bit for bit on the backscatter, on every mask code, on which cells are clear ground, and
on the mean over a three-burst overlap. Two disagreements came out of it, one a bug here.

- A burst counts its looks towards a mosaicked pixel only where it observed something. A
  burst's static layers span its whole footprint while the acquisition carries nodata over
  layover, shadow and the edge of the swath, and `number_of_looks` was summed over every
  burst that reached a cell. Over a real three-burst T056 pass that came out a median of
  two times too high on 53% of the mosaic, up to three times, which is a noise floor
  computed from those looks reading too low by the square root of that. The backscatter
  was always right: the weighted mean renormalizes over what is finite.
- The README said every value that comes out is a value that went in, without saying that
  a cell reached by one burst still goes through the weighted average, where `(w * x) / w`
  loses a last bit in float32 about a tenth of the time: a relative 2e-7, measured. No
  value moves and nothing is interpolated; it is the arithmetic of averaging one number.
- `align_passes` said times closer than the tolerance become one pass. Each acquisition
  joins the pass before it when it falls within the tolerance of the one *before it*, so
  five acquisitions nine minutes apart are one pass thirty-six minutes long. That is what
  a pass is, since a track is acquired as a continuous sweep whose ends can be further
  apart than any tolerance worth setting, so the docstring is what changed. It now also
  says the cost: a tolerance set too wide chains rather than rounding the edges.

Nothing here changes an interface. A stack's `number_of_looks` will read lower than it did
wherever bursts overlap, which is the correction; anything using backscatter alone is
unaffected.

## 0.2.1

Fixes a crash in 0.2.0 on the path a downstream package takes unconditionally:
`assemble(..., reproject_to=...)` over an AOI spanning two UTM zones, where one of those
zones holds more than one track.

```
ValueError: Dimension time already exists.
```

Two tracks see the ground from different angles, so a zone holding both gives its
incidence angle a time axis while the zone beside it keeps one band. Concatenating them,
that layer was classified per zone rather than once, went down both branches, and the
branch for a once-per-burst layer expanded a time dimension the layer already had. A
layer is now timed if any zone has it timed, and the zones that hold it once are
broadcast along their own acquisitions, which is what it means.

Only reachable with `reproject_to` set, two zones, and two tracks in one of them. A single
zone, or two zones of one track each, was never affected.

The synthetic granules the tests build gave every burst the same incidence angle, so the
layer stayed one band however many tracks a zone held and this shape never turned up.
They vary it per track now, and `tests/golden/mixed_zones.json` is that arrangement.

## 0.2.0

### What a caller has to know

- A multi-zone stack no longer carries `track` or `direction` in its attributes, because
  it had more than one of each and was naming one. Read `tracks` for the set, or the
  per-acquisition `track` and `direction` coordinates on the time axis, which were always
  right. A single-zone stack is unchanged.
- `as_geometry` returns a MultiPolygon where the input has several parts, rather than
  their convex hull. Pass it through `aoi.one_polygon` if you need the single outline
  ASF's search takes; clipping wants the parts.
- `report` raises on three states it used to pass over: a grid that does not meet the AOI,
  a mask code OPERA does not define, and a stack holding nothing but the no-observation
  code. A stack that reported clean before and raises now was already wrong.
- Variables written to netCDF and Zarr no longer carry `_FillValue`. Written down, CF
  decoding read it back as a gap and returned the layover mask as float with NaN where the
  class code was. `flag_meanings` still names the codes, the nodata among them.
- `search._listed` is `search.as_list`, since two modules use it and it was never private.

New, all additive: `assemble(track=..., direction=...)` to pick a pass out of a cache,
`search.file_sizes`, `aoi.one_polygon`, `grid.mask_codes` and `grid.measured_spacing`.

### Known limitation

netCDF cannot hold a one-element list attribute: it reads back as a scalar whatever it was
written as, so a single-track stack saved as `.nc` returns `tracks=49` rather than `[49]`.
Zarr keeps the list. Anything reading `tracks` off a file has to cope with both, which is
what `search.as_list` is for. `tests/test_golden.py` pins this so it cannot spread to
another attribute unnoticed.

### Fixed

Multi-zone stacks kept only one zone's provenance. A stack assembled from T049 in
EPSG:32612 and T056 in EPSG:32613 came back labelled `track: 56`, `direction: DESCENDING`
and listing only the T056 granules, on data that was half ascending and from two tracks.
Anything reading those attributes to work out an overpass time got a confident wrong
answer.

- `assemble(reproject_to=...)` now pools the attributes of every zone instead of copying
  the reference zone's. `tracks`, `bursts`, `burst_id`, `granules` and `footprint` cover
  all of the data; `track` and `direction` are dropped where the zones disagree, the same
  way they are already dropped when passes of one zone are concatenated. Per-acquisition
  track and direction are unchanged, on the time axis, which is where they were always
  correct.
- `assemble` takes `track` and `direction`, matching `fetch_stacks`. A cache holds
  whatever has ever been downloaded into it, and this is the only way to pick one pass out
  of it short of filtering paths by filename. A filter that matches nothing raises and
  names the passes that are there.
- `spacing_of` warns when a `spacing` attribute disagrees with the coordinates it can also
  read. The attribute still wins, because a one-cell grid has nothing else, but a
  re-gridded object that kept a stale attribute puts every footprint out by half the
  difference.
- `xr.concat` in the reprojection path pins `data_vars="all"`, which is what it needs and
  what xarray is about to stop defaulting to.
- `rtc.read_burst` checks the burst ID over the static layers too, not only over the
  acquisitions. A static joins by grid, and the neighbouring burst of the same track is on
  that grid, so the wrong burst's incidence angle was attached under the right name and
  40% NaN. `cslc.read_burst` already had the check.
- `clip(mask=True)` declares the mask's no-observation code before rioxarray blanks the
  corners with it. Undeclared it filled with 0, which is the code for clear, relabelling
  layover, shadow and no-observation pixels as good ground.
- `write` carries only the grid mapping out of a variable's encoding. Everything else a
  reader leaves there is either rejected by the backend, which made a stack from `read`
  unwritable, or silently re-encodes the values. `_FillValue` is stripped from the
  attributes for the same reason: written down, CF decoding reads 255 back as a gap and
  the mask returns as float with NaN where the class code was.
- The mask-code convention is one function, `grid.mask_codes`, rather than a loop repeated
  wherever something fills.
- The `spacing` attribute follows the grid it describes. Reprojecting left it at 30 on a
  degree grid, and `bounds_of` reads it rather than the coordinates, so a stack on
  EPSG:4326 reported a footprint 30 degrees square. `clip`, `grid_like` and the validation
  coverage check all go through `bounds_of`.
- A once-per-burst layer stays `(y, x)` through the reprojection path where the zones
  agree on it, instead of being broadcast along time. A real incidence angle was 42 times
  the bytes and a shape nothing positional expects.
- Concatenating passes takes the variables the passes have rather than the first pass's. A
  cache that grew one track at a time holds static layers for one track and not the other,
  and that raised a bare `KeyError`. What is missing from a pass is named in a warning.
- A pass is empty only when every acquisition of it is. Read from the first acquisition
  alone, a pass whose first date happened to be blank was dropped with all 41 acquisitions
  behind it, and then the AOI was blamed for covering nothing.
- An AOI whose coordinates are not lon/lat is refused rather than sent to ASF, which clamps
  a latitude past 90, degenerates the polygon and returns nothing. A transposed pair and a
  forgotten `aoi_crs` each get told what they look like. A box with south above north is
  refused too, where `shapely.box` quietly swapped them.
- The convex hull of a multipart AOI is what ASF is asked and nothing more. `as_geometry`
  returns the polygons themselves now and `search` takes the hull, so what comes back is
  clipped to the area the caller gave rather than to a hull that can be several times
  larger.
- A stack names the granules that contributed to it. Both readers passed the granule list
  from before the reprocessing dedupe, so a superseded granule was named alongside the one
  that replaced it.
- `report` fires on three things it was computing and ignoring: a grid that does not meet
  the AOI at all, a mask code OPERA does not define, and a stack of nothing but the
  no-observation code, which came back as fully covered because 255 is finite.
- `download` compares a cached file against the length ASF declares, given
  `search.file_sizes`. A transfer killed partway through left a file with the right name
  and the right shape, and it was a cache hit for good.
- `mosaic(how="first")` and a pass short of a layer leave the mask an integer. Both fill,
  and this is the default for complex data, so every CSLC mosaic carried 127.0 and NaN at
  the same time.
- Pooling zone attributes copes with values a round trip has turned into arrays and
  scalars, where it raised on the comparison.

### Tests

`tests/test_golden.py` runs `assemble` over synthetic OPERA granules written to disk and
compares everything that comes out against a digest in `tests/golden/`. It needs no network
and no cache, so it runs in CI, and it is what catches a change to the shape of the output
that no single unit test is looking at. Regenerate with `OPERA_FETCH_GOLDEN=update`.

The synthetic fixtures also fill with a value per cell rather than a constant, and carry a
`(y, x)` layer. A constant fill survives being shifted, transposed, or replaced by another
constant, and the tests that promised nothing had moved were passing on that.

## 0.1.0

First release.
