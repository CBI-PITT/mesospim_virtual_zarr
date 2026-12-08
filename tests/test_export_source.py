"""Check partial Blosc reads against Zarr, including chunk and slab boundaries."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from virtual_mesospim.export_source import BloscSlabReader


@pytest.mark.parametrize("shape,chunks", [((7, 9, 11), (4, 5, 6)), ((8, 10, 12), (4, 5, 6))])
def test_local_blosc_slab_reads_match_zarr(tmp_path, shape, chunks):
    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".")[0]) != 2:
        pytest.skip("The partial reader is specific to Zarr-Python 2 DirectoryStore")
    from numcodecs import Blosc

    data = np.arange(np.prod(shape), dtype="uint16").reshape(shape)
    root = zarr.open_group(str(tmp_path / "tile.ome.zarr"), mode="w")
    source = root.create_dataset("0", data=data, chunks=chunks,
                                 compressor=Blosc(cname="zstd", shuffle=Blosc.BITSHUFFLE))
    reader = BloscSlabReader(slab_depth=2, cache_bytes=1024 * 1024)
    assert reader.supports(source)
    for selection in ((slice(0, 7), slice(0, 9), slice(0, 11)),
                      (slice(3, 6), slice(4, 8), slice(4, 9)),
                      (slice(6, shape[0]), slice(8, shape[1]), slice(10, shape[2]))):
        np.testing.assert_array_equal(reader.read(source, selection), source[selection])
    # Adjacent output blocks must reuse the same decoded slabs, including under concurrency.
    reader = BloscSlabReader(slab_depth=2, cache_bytes=1024 * 1024)
    selections = [(slice(0, 2), slice(0, 2), slice(x, x + 2)) for x in (0, 2, 0, 2)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = list(pool.map(lambda s: reader.read(source, s), selections))
    for selection, block in zip(selections, blocks):
        np.testing.assert_array_equal(block, data[selection])
    assert reader.stats()[0] == 1
    bounded = BloscSlabReader(slab_depth=2, cache_bytes=32)
    np.testing.assert_array_equal(bounded.read(source, (slice(0, 3), slice(0, 6), slice(0, 7))),
                                  data[:3, :6, :7])
    assert bounded.stats()[2] * 1024**3 <= 32


def test_missing_local_blosc_chunk_reads_as_fill_value(tmp_path):
    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".")[0]) != 2:
        pytest.skip("The partial reader is specific to Zarr-Python 2 DirectoryStore")
    from numcodecs import Blosc

    source = zarr.open(str(tmp_path / "empty.zarr"), mode="w", shape=(5, 5, 5),
                       chunks=(4, 4, 4), dtype="uint16", compressor=Blosc())
    reader = BloscSlabReader(slab_depth=2, cache_bytes=1024 * 1024)
    np.testing.assert_array_equal(reader.read(source, (slice(3, 5),) * 3),
                                  np.zeros((2, 2, 2), dtype="uint16"))


@pytest.mark.parametrize("zarr_format,sharded", [(3, True), (3, False), (2, False)])
def test_zarr3_logical_chunk_cache_matches_source(tmp_path, zarr_format, sharded):
    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".")[0]) < 3:
        pytest.skip("Zarr-Python 3 is required for the logical-chunk reader")
    from zarr.codecs import BloscCodec

    data = np.arange(9 * 10 * 11, dtype="uint16").reshape((9, 10, 11))
    group = zarr.open_group(str(tmp_path / "tile.ome.zarr"), mode="w", zarr_format=zarr_format)
    options = {"shards": (8, 8, 8), "compressors": BloscCodec(shuffle="bitshuffle")}
    if zarr_format == 2:
        options = {}
    elif not sharded:
        options.pop("shards")
    source = group.create_array("0", data=data, chunks=(4, 4, 4), **options)
    reader = BloscSlabReader(slab_depth=2, cache_bytes=1024 * 1024)
    assert not reader.supports(source)
    assert reader.supports_chunks(source)

    first = (slice(0, 2), slice(0, 2), slice(0, 2))
    again = (slice(0, 2), slice(0, 2), slice(2, 4))
    adjacent = (slice(0, 2), slice(0, 2), slice(4, 6))
    for selection in (first, again, adjacent):
        np.testing.assert_array_equal(reader.read(source, selection), data[selection])
    assert reader.loads == 2
    selection = (slice(3, 9), slice(3, 10), slice(3, 11))
    np.testing.assert_array_equal(reader.read(source, selection), data[selection])
    assert reader.hits >= 1
    bounded = BloscSlabReader(slab_depth=2, cache_bytes=32)
    np.testing.assert_array_equal(bounded.read(source, (slice(1, 7),) * 3), data[1:7, 1:7, 1:7])
    assert bounded.stats()[2] * 1024**3 <= 32
