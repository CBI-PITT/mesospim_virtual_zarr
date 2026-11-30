"""Read real OME-Zarr 0.4/v2 and 0.5/v3 tiles through the virtual v3 Store."""
import json

import numpy as np
import pytest

zarr = pytest.importorskip('zarr')
zarr_store = pytest.importorskip('zarr.abc.store')
if not hasattr(zarr_store, 'ByteRequest'):
    pytest.skip('The virtual Python Store adapter needs Zarr 3.1 or newer', allow_module_level=True)
from virtual_mesospim import MosaicConfig, VirtualMosaic
from virtual_mesospim.store import VirtualZarrV3Store


def test_real_zarr_v2_to_virtual_v3(tmp_path):
    paths = []
    for i, val in enumerate((10,20,30,40)):
        path = tmp_path / f'Tile{i}.ome.zarr'
        root = zarr.group(store=str(path), overwrite=True, zarr_format=2)
        root.create_array('0', data=np.full((1,1,2,4,4), val, dtype='uint16'), chunks=(1,1,2,2,2))
        root.attrs['multiscales'] = [{
            'version': '0.4',
            'axes': [{'name':'t','type':'time'}, {'name':'c','type':'channel'},
                     {'name':'z','type':'space','unit':'micrometer'},
                     {'name':'y','type':'space','unit':'micrometer'},
                     {'name':'x','type':'space','unit':'micrometer'}],
            'datasets': [{'path':'0','coordinateTransformations':[{'type':'scale','scale':[1,1,1,1,1]}]}]
        }]
        paths.append(path)

    mosaic = VirtualMosaic(MosaicConfig(tuple(paths), rows=2, cols=2,
                                      overlap_yx=(0.25,0.25),
                                      chunk_shape_zyx=(2,4,4), blend='first'))
    store = VirtualZarrV3Store(mosaic)
    virtual = zarr.open_array(store=store, path='0', mode='r', zarr_format=3)
    assert virtual.shape == (1,1,2,7,7)
    values = virtual[0,0,0]
    assert values[0,0] == 10
    assert values[6,0] == 20
    assert values[0,6] == 30
    assert values[6,6] == 40
    with pytest.raises((PermissionError, ValueError)):
        virtual[0,0,0,0,0] = 100


def make_tile(tmp_path, index, value, zarr_format, *, wrong_dimension_names=False):
    """Two-level source; v3 uses the sharded Blosc codec of MesoSPIM tiles."""
    path = tmp_path / f'Tile{index}.ome.zarr'
    root = zarr.open_group(str(path), mode='w', zarr_format=zarr_format)
    axes = ([{'name': 't', 'type': 'time'}, {'name': 'c', 'type': 'channel'}]
            + [{'name': name, 'type': 'space', 'unit': 'micrometer'} for name in 'zyx'])
    datasets = []
    for level, (name, shape, scale) in enumerate((
        ('full', (1, 1, 2, 4, 4), [1, 1, 2, 1, 1]),
        ('small', (1, 1, 1, 2, 2), [1, 1, 4, 2, 2]),
    )):
        data = np.full(shape, value, dtype=np.uint16)
        if zarr_format == 3:
            from zarr.codecs import BloscCodec
            dimension_names = [axis['name'] for axis in axes]
            if wrong_dimension_names and level == 0:
                dimension_names[-1] = 'other'
            root.create_array(name, data=data, chunks=(1, 1, 1, 2, 2),
                              shards=shape, compressors=BloscCodec(shuffle='bitshuffle'),
                              dimension_names=dimension_names)
        else:
            root.create_array(name, data=data, chunks=(1, 1, 1, 2, 2))
        datasets.append({'path': name, 'coordinateTransformations': [
            {'type': 'scale', 'scale': scale},
            {'type': 'translation', 'translation': [0, 0, index, 0, 0]},
        ]})
    if zarr_format == 3:
        ome = {'version': '0.5', 'multiscales': [{'axes': axes, 'datasets': datasets}]}
        if index == 0:
            ome['omero'] = {'channels': [{'color': '00FF00', 'window': {
                'min': 0, 'max': 100, 'start': 0, 'end': 100}}]}
        root.attrs['ome'] = ome
    else:
        root.attrs['multiscales'] = [{
            'version': '0.4', 'axes': axes, 'datasets': datasets}]
    return path


@pytest.mark.parametrize('formats', [(3, 3, 3, 3), (2, 3, 2, 3)])
def test_v3_sharded_and_mixed_source_tiles(tmp_path, formats):
    paths = tuple(make_tile(tmp_path, i, value, fmt)
                  for i, (value, fmt) in enumerate(zip((10, 20, 30, 40), formats)))
    mosaic = VirtualMosaic(MosaicConfig(paths, rows=2, cols=2,
                                      overlap_yx=(0.25, 0.25),
                                      chunk_shape_zyx=(2, 4, 4), blend='first'))
    store = VirtualZarrV3Store(mosaic)
    full = zarr.open_array(store=store, path='0', mode='r', zarr_format=3)
    assert full.shape == (1, 1, 2, 7, 7)
    image = full[0, 0, 0]
    assert (image[0, 0], image[6, 0], image[0, 6], image[6, 6]) == (10, 20, 30, 40)
    assert image[3, 3] == 10
    small = zarr.open_array(store=store, path='1', mode='r', zarr_format=3)
    assert small.shape == (1, 1, 1, 4, 4)
    assert small[0, 0, 0, 3, 3] == 40
    assert json.loads(mosaic.get_bytes('zarr.json'))['attributes']['ome']['multiscales'][0][
        'datasets'][0]['coordinateTransformations'] == [{'type': 'scale', 'scale': [1, 1, 2, 1, 1]}]
    if formats[0] == 3:
        assert json.loads(mosaic.get_bytes('zarr.json'))['attributes']['ome']['omero'][
            'channels'][0]['color'] == '00FF00'
    # Reading source arrays through Zarr must never modify their data.
    assert zarr.open_group(str(paths[1]), mode='r')['full'][0, 0, 0, 0, 0] == 20


@pytest.mark.parametrize('invalid, message', [
    ('missing_ome', 'needs OME-Zarr 0.5 metadata'),
    ('wrong_version', 'needs OME-Zarr 0.5 metadata'),
    ('wrong_axes', 'dimension_names differ from OME axes'),
])
def test_invalid_v3_source_metadata(tmp_path, invalid, message):
    path = make_tile(tmp_path, 0, 10, 3, wrong_dimension_names=invalid == 'wrong_axes')
    root = zarr.open_group(str(path), mode='a')
    if invalid == 'missing_ome':
        del root.attrs['ome']
    elif invalid == 'wrong_version':
        ome = dict(root.attrs['ome'])
        ome['version'] = '0.4'
        root.attrs['ome'] = ome
    with pytest.raises(ValueError, match=message):
        VirtualMosaic(MosaicConfig((path,), rows=1, cols=1))
