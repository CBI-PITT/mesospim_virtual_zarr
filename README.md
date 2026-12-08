# MesoSPIM virtual OME-Zarr v3 mosaic (prototype v0.1)

This is a **read-only virtual image** of original **OME-Zarr 0.4 / Zarr v2 or
OME-Zarr 0.5 / Zarr v3 tile stores**, exposed as an **OME-Zarr 0.5 / Zarr v3**
namespace over HTTP or in Python. A mosaic may also mix compatible v2 and v3
tiles. An optional exporter streams the stitched image into an Imaris file.
The source Zarr tile files are never modified; output chunks are assembled in RAM.

It includes:

- `VirtualMosaic` — tile geometry, multiscale transforms and chunk compositing
- `VirtualZarrV3Store` — native read-only Zarr-Python 3 `Store` implementation
- FastAPI server — serves the exact same virtual keys to Neuroglancer via HTTP
- Multi-dataset service — serves many datasets' virtual keys plus a local
  Neuroglancer client from one process for the micro_status web app (section 4a)
- Imaris exporter — writes one IMS from the same virtual compositing engine without a server
- Multi-channel manifests: one virtual mosaic per channel, one colored
  Neuroglancer layer per channel with per-channel display windows
- Col-major tile numbering: `tile_index = col * rows + row`
- Automatic grid offsets from fractional tile overlaps; manual integer positions
- `first`, `last`, or `feather` overlap policy; normalized feather blending
- Existing multiscale levels served on demand; no new downsampling computation
- `uint16` input preserved as `uint16` output, including for feather blending
- Full-size, zero-padded Zarr v3 edge chunks and standard default chunk keys
- Optional per-chunk gzip compression, in-memory LRU and limited HTTP concurrency
- Tests, including real v2 and sharded v3 source → virtual v3 integration tests

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

If using micromamba / conda, activate your environment, and run the same
`pip install -e '.[test]'` command. Tested logic is Python 3.10+ compatible.

**Note:** Python 3.11+ installs Zarr-Python **3.1+** and can read both Zarr v2
and v3 source tiles, including compressed and sharded v3 arrays. Python 3.10
installs Zarr-Python **2.18.x** and supports v2 source tiles only. Serving and
Imaris export work with either installation for supported inputs; the optional
`VirtualZarrV3Store` Python adapter shown in section 5 requires Zarr 3.1+.

## 2. Describe the source tiles

Edit `examples/mosaic.example.json` with your actual paths, which must point to
**individual tile OME-Zarr roots** containing `.zgroup` and `.zattrs` (v2) or
`zarr.json` with `attributes.ome.multiscales` (v3), usually named
`Mag4_TileNN_...ome.zarr`. Do not point to the enclosing directory, which may
also contain a `zarr.json` but is not itself a tile image.

The sample is a **3-row × 2-column** grid:

```text
      col 0     col 1
row 0 tile 0    tile 3
row 1 tile 1    tile 4
row 2 tile 2    tile 5
```

Each tile should contain one OME-Zarr multiscale image with levels, e.g. `0`,
`1`, `2`, etc. The actual source level names are read from OME metadata, and
are mapped to `0`, `1`, ... in the virtual store.

For a large MesoSPIM 4 × 3 grid, provide 12 paths in the order `Tile0` ...
`Tile11`, with `rows: 4, cols: 3`.

### Example: automatically create a manifest

```python
import json
import re
from pathlib import Path

folder = Path('/path/to/your/original/ome_zarr_tiles')
paths = list(folder.glob('Mag4_Tile*_Ch488*.ome.zarr'))
paths.sort(key=lambda p: int(re.search(r'Tile(\d+)', p.name).group(1)))
assert len(paths) == 12, f'Expected 12 tiles, found {len(paths)}'

config = {
    'tiles': [str(path.resolve()) for path in paths],
    'rows': 4,
    'cols': 3,
    'overlap_yx': [0.10, 0.10],
    'chunk_shape_zyx': [32, 256, 256],
    'blend': 'feather',
    'gzip_level': 0,
    'cache_chunks': 8,
    'max_concurrent_chunks': 4,
    'name': 'MesoSPIM Ch488 virtual mosaic',
    'mount_path': 'stitched.ome.zarr',
}
Path('my_mosaic.json').write_text(json.dumps(config, indent=2))
```

**For multi-channel acquisitions:** this version can serve `CZYX` or `TCZYX`
source arrays, preserving an existing channel dimension. If each wavelength is
in a *separate* OME-Zarr tile, use a `channels` list instead of top-level
`tiles`. Each entry has a `name`, its own `tiles` list, and an optional `color`
(`"green"`, `"red"`, `"#RRGGBB"`, ...). The server mounts one virtual mosaic per
channel under the base mount:

```json
{
  "channels": [
    {"name": "Ch488", "color": "green", "tiles": ["path/to/Mag4_Tile0_Ch488.ome.zarr", "..."]},
    {"name": "Ch561", "color": "red", "tiles": ["path/to/Mag4_Tile0_Ch561.ome.zarr", "..."]}
  ],
  "rows": 4,
  "cols": 3,
  "overlap_yx": [0.10, 0.10],
  "chunk_shape_zyx": [32, 256, 256],
  "blend": "feather",
  "gzip_level": 0,
  "cache_chunks": 8,
  "max_concurrent_chunks": 4,
  "mount_path": "stitched.ome.zarr"
}
```

All channels must share rows, cols, grid geometry and per-tile paths except the
channel-discriminating part of the filename. Requests then look like
`GET http://127.0.0.1:8080/stitched.ome.zarr/Ch488/0/zarr.json`, and the printed
Neuroglancer link opens one image layer per channel with the per-channel color
and display window (layers blend at 0.7 opacity so the channels overlay). Each
layer can also be added manually with its per-channel source URL:

```text
http://127.0.0.1:8080/stitched.ome.zarr/Ch488/|zarr3:
```

## 3. Inspect geometry (does not load the tile image pixels)

```bash
mesospim-virtual-zarr my_mosaic.json --inspect
```

This reports axes, dtype, each virtual level's final shape, chunk shape,
physical scale and per-tile normalized voxel origins. Inspect those origins to
ensure `rows`, `cols`, ordering and orientation are correct.

## 4. Run the HTTP server

```bash
mesospim-virtual-zarr my_mosaic.json --host 127.0.0.1 --port 8080
```

Requests look like:

```text
GET http://127.0.0.1:8080/stitched.ome.zarr/zarr.json
GET http://127.0.0.1:8080/stitched.ome.zarr/0/zarr.json
GET http://127.0.0.1:8080/stitched.ome.zarr/0/c/0/0/0/0/0
GET http://127.0.0.1:8080/info
```

The server prints a **ready-to-open Neuroglancer link** with the mosaic layer
already configured, including a data-centered initial position, zoom level and
display window:

```text
Neuroglancer link: https://neuroglancer-demo.appspot.com/#!%7B%22dimensions%22...
```

Open this link in a desktop browser on the same machine as the server. The
first fetch from the hosted viewer to `127.0.0.1` triggers Chrome's
local-network permission prompt; click **Allow**. The virtual server answers
the required Private Network Access preflight automatically.

To add the layer manually instead, create a new image layer with source URL:

```text
http://127.0.0.1:8080/stitched.ome.zarr/|zarr3:
```

If a manually added layer stays empty grey, prefer the printed link: it sets a
position inside the volume, which the default view does not.

For a remote Neuroglancer served over HTTPS, publish the virtual mosaic behind
an HTTPS reverse proxy and configure CORS. See Neuroglancer's HTTP/CORS docs.
A remote Neuroglancer viewer cannot reach `127.0.0.1` on a remote HPC node:
use an SSH tunnel to the **user's local machine** or a properly configured
network-accessible HTTPS gateway.

**Security:** The demo server sends `Access-Control-Allow-Origin: *`. Bind to
`127.0.0.1` unless you have authentication/authorization and HTTPS in place.
Never expose private microscopy data to an unauthenticated public endpoint.

### 4a. Multi-dataset service for the micro_status web app

Instead of one `mesospim-virtual-zarr` process per dataset, a single service
serves read-only virtual mosaics for every dataset managed by the
[micro_status web app](https://github.com/CBI-PITT), plus a local Neuroglancer
client, from one long-running process:

```bash
python -m virtual_mesospim.service --token-secret <web-app-secret-key> --port 1415
```

- The web app signs an expiring per-dataset token with its Flask secret key and
  redirects to `/datasets/<id>/viewer?token=...`; the service verifies the token
  (same `--token-secret`) before reading `mosaic.json`, `gain.json` or any tile
  in the signed dataset directory, and refuses requests for other datasets.
- `/datasets/<id>/viewer` redirects to the bundled Neuroglancer client at
  `/v/viewer/` with one image layer per channel, a zoomed-out single-panel (XY)
  initial view showing the whole dataset at a coarse pyramid level, an initial
  position on the middle z/y/x plane of the volume and per-channel display
  windows. The bundled client is the
  python-integration build, which requires a `/v/<token>/` URL path segment to
  initialize; a cosmetic "Connecting to Python server" status may appear at the
  bottom and is safe to ignore. The client comes from the
  `neuroglancer` package (`pip install neuroglancer`) or `--client-dir`.
- Zarr v3 keys are served at `/datasets/<id>/<mount_path>[/<channel>]/...` and
  require the same token; the token is carried in each layer source URL and is
  propagated by Neuroglancer to every chunk request.
- Datasets stay loaded in a bounded RAM cache (`--max-datasets`) invalidated
  when the manifest or the auto-discovered `gain.json` changes on disk.
- The viewer page and its data share one origin, so no CORS configuration is
  needed; bind the service to the LAN host the web app is reached on.

## 5. Read via Zarr-Python 3

With Python 3.11+ and Zarr-Python 3.1+, you can also read the virtual view
*inside Python*, no HTTP server required:

```python
import zarr
from virtual_mesospim import MosaicConfig, VirtualMosaic
from virtual_mesospim.store import VirtualZarrV3Store

cfg = MosaicConfig.from_json('my_mosaic.json')
mosaic = VirtualMosaic(cfg)
virtual_store = VirtualZarrV3Store(mosaic)

# Open a known array directly; virtual chunk-key enumeration is not supported.
array = zarr.open_array(store=virtual_store, path='0', mode='r', zarr_format=3)
print(array.shape, array.dtype, array.chunks)
small_patch = array[0, 0, 10:12, 100:200, 100:200]  # if input is TCZYX
```

The store is deliberately **non-listable**: enumerating billions of virtual
chunk paths would be expensive. Metadata and exact chunk requests work. Root
`group.keys()` and directory auto-completion are not available.

## Export a stitched Imaris file (no server required)

Run from the Python environment containing this package and **PyImarisWriter**
(including its native libraries, as for `mesospim_utils/omezarr_to_ims.py`):

```bash
mesospim-virtual-zarr-to-ims my_mosaic.json stitched.ims \
  --reader-threads 8 --writer-threads 16 --max-prefetched-blocks 16 \
  --source-cache-gib 4
```

The input is the same JSON manifest used for Neuroglancer. A manifest with a
`channels` list produces **one IMS file with one output channel per manifest
channel**, in manifest order. An existing source `C` axis is exported too;
its channels are flattened into the output channels. For a single-channel
manifest, one IMS channel is written. The default output is full-resolution
level `0`, time point `0`; `--level` and `--time-index` select others.

Stitching and blending use `VirtualMosaic.compose_chunk` directly, including
`positions_zyx`, overlap and `first`/`last`/`feather` behavior. No server, HTTP
requests or intermediate stitched Zarr are needed. Source data must be `uint16`;
all output channels must have the same spatial shape, chunk size and scale.
The writer builds the Imaris resolution pyramid when finishing.

Spatial scale defaults to the selected virtual level's OME-Zarr scale, when
spatial axis units are micrometers. Otherwise specify
`--voxel-size-zyx-um Z Y X`. Channel names and colors come from the manifest
and source OMERO metadata where present; use `--channel-names` and
`--channel-colors` (one `r,g,b` triple in `[0,1]` per channel) to override them:

```bash
mesospim-virtual-zarr-to-ims multichannel.json stitched.ims \
  --channel-names Ch488 Ch561 --channel-colors 0,1,0 1,0,0
```

Blocks are composed in a bounded reader pool and copied to PyImarisWriter;
only the configured number of prefetched blocks are held in memory. Output is
written to `stitched.ims.part` and renamed to `stitched.ims` after successful
completion. The exporter refuses to replace an existing `.ims`, but removes
an incomplete `.ims.part` from a previous attempt before retrying and cleans
up partial output if a run fails.

For local Zarr v2 tiles with Blosc-compressed, C-ordered `uint16` ZYX arrays,
export partially decompresses Z slabs from source chunks and shares them across
nearby output blocks. This avoids repeatedly decoding a source chunk of, for
example, `256×1500×1500 uint16` (1.07 GiB) to produce `32×256×256` output
blocks. `--source-cache-gib` bounds retained decoded slabs (default 4 GiB);
with Zarr-Python 3, the same limit also applies to cached Z slabs within
**logical** chunks of Zarr v3 (including sharded tiles) and v2 tiles in
mixed-format mosaics. The sharded reader requests logical-chunk slabs, not
whole shards.
Parallel reads and PyImarisWriter use additional memory. Export logs cache
hits, read/compositing time, `CopyBlock` time and `Finish` time. Unsupported
source layouts use the normal Zarr reader; for large source chunks, start with
`--reader-threads 1 --max-prefetched-blocks 2` to limit memory use. To export
v3 tiles, use a Zarr-3-capable Python interpreter and make the native
PyImarisWriter library available before NumPy/Zarr is imported.

## 6. Positioning rules

The automatic grid computes the highest-resolution (level 0) tile origins as:

```python
index = col * rows + row
z0 = 0
y0 = row * round(tile_height * (1 - overlap_y)) * row_direction
x0 = col * round(tile_width * (1 - overlap_x)) * col_direction
```

The implementation uses consistent half-away-from-zero rounding. `row_direction`
and `col_direction` can be `+1` or `-1`; negative positions are internally
normalized to non-negative voxel positions. Positioning is **not**
inferred from MesoSPIM stage metadata.
These direction fields apply **only when `positions_zyx` is absent**. In a
manifest with explicit positions, changing them has no effect; neither field
flips the pixels within a tile.

Physical stage translations from the tile metadata are intentionally **not**
serialized into the virtual OME metadata: the Neuroglancer zarr driver stops
requesting chunks when a dataset transform contains a translation. Tile
placement remains exact in voxel space (see `--inspect`).

For registered but integer-aligned source tiles, override the grid with a
`positions_zyx` list containing one `[z, y, x]` **voxel** origin for each tile
(at the original highest-resolution scale). See `examples/manual_positions.example.json`.
Entries may be negative. At coarser levels the code converts the origins from
level 0 physical units to each level's pixel coordinates and rounds to the
nearest voxel. This means coarser-level mosaics may differ by ±1 voxel along
seams. Actual pixel resampling/subpixel registration is outside this version.

For per-tile pixel orientation, set `"flip_y": true` to flip every tile
vertically and/or `"flip_x": true` to flip every tile horizontally. Both
default to `false` for older manifests. This mirrors the pixels at each
resolution level before blending without changing tile origins or source data;
it works with explicit positions and the automatic grid. The Flask alignment
viewer offers buttons for these flags. Tile rotation, estimated transforms
and image registration are not implemented.

## 7. Blending

- `first`: the lowest tile number wins in all overlaps (no extra floating-point
  image buffer, fastest).
- `last`: the highest tile number wins in overlaps (fastest).
- `feather`: weighted interpolation across y/x overlap strips; edge-normalized
  so single-tile borders do not darken. It uses floating-point arithmetic only
  while composing a chunk and rounds/clamps back into the input dtype.

Feather width is estimated from `overlap_yx` and each level's tile shape. If you
provide explicit positions whose overlaps vary significantly, this fixed
feather width may not be optimal. First try `blend: first` to verify geometry.

## 8. Chunking, memory and performance

Recommended starting point for `uint16`, `TCZYX` images:

```json
{
  "chunk_shape_zyx": [32, 256, 256],
  "gzip_level": 0,
  "cache_chunks": 8,
  "max_concurrent_chunks": 4
}
```

For `uint16`, one such chunk contains 4 MiB of uncompressed pixels. Feather
blending allocates two `float64` accumulator arrays, adding about 32 MiB for
these arrays (plus transient patches). At 4 concurrent requests, peaks can be
hundreds of MiB plus the original Zarr chunk read cache and tile data.
Adjust `max_concurrent_chunks` according to SLURM memory limits.

`gzip_level: 1-9` uses the standard Zarr v3 `gzip` codec. `0` means raw `bytes`
codec; raw is fast but uses greater network bandwidth. Zarr-Python decodes
source v2 compressors and v3 codecs (including sharded Blosc) when reading input.

No chunks are persisted. `cache_chunks` is a bounded RAM-only LRU; restart the
server to clear it. Zero disables this cache. If you change a source tile while
server is running (not recommended), restart to avoid stale cached data.

**Important:** Each requested output chunk may cause one or more existing
compressed source chunks to be read and decoded. First visits to large
regions can therefore be slower than a fully materialized stitched Zarr.

## 9. Current limitations

1. Source OME-Zarr roots must have one `multiscales` entry and compatible
   level counts, source array shapes, axes, dtype and per-level pixel scales.
2. Accepted axes are `ZYX`, `CZYX`, `TZYX`, `TCZYX`, in that order.
3. Only integer axis-aligned tile translations are composited; no rotation,
   nonrigid warping or subpixel interpolation.
4. Every tile is expected to contain all listed multiscale levels; lower
   resolution levels are *not* generated on demand from level 0.
5. The virtual Zarr is accessible via the Python adapter or HTTP, not as an
   offline, directly openable Zarr directory on disk. Imaris export is available
   separately using PyImarisWriter.
6. No cross-process cache sharing. Run one `uvicorn` worker with the provided
   CLI; use a reverse proxy for network security if needed.
7. This version does not parse nonstandard input axes or source metadata
   containing group-level `coordinateTransformations`.

## 10. Testing

```bash
python -m pip install -e '.[test]'
pytest -q
```

The tests construct real Zarr v2 and sharded, Blosc-compressed Zarr v3 tile
arrays (including a mixed-format mosaic), then read the result through the v3
Store interface. They also cover geometry and blending, multiscale metadata,
edge padding, gzip and HTTP range support.

This is an initial implementation: verify on a *small* real MesoSPIM dataset
and inspect the seams/orientation before serving large whole-brain volumes.

## References

- https://ngff.openmicroscopy.org/0.5/
- https://zarr-specs.readthedocs.io/en/latest/v3/core/
- https://neuroglancer-docs.web.app/datasource/zarr/index.html
- https://neuroglancer-docs.web.app/datasource/http/index.html
- https://zarr.readthedocs.io/en/stable/user-guide/storage/
