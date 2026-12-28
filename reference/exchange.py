"""Read TypeScript output and generate fresh NumPy files in the opposite direction."""
import base64
import io
import json
import sys
import numpy as np

payload = json.load(sys.stdin)
source = np.arange(24, dtype=float).reshape(4, 6)[::-1, 1::2]
expected = {
    'view': source,
    'complex': source + 1j * (source - 1),
    'scalar': np.array(7.25),
    'empty': np.empty((0, 3)),
    'mask': source > 7,
}
for dtype in ['float32', 'float64', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32']:
    expected[dtype] = source.astype(dtype)
for key, item in expected.items():
    result = np.load(io.BytesIO(base64.b64decode(payload[key])), allow_pickle=False)
    np.testing.assert_array_equal(result, item, strict=True)
for key in ['archive', 'compressed']:
    with np.load(io.BytesIO(base64.b64decode(payload[key])), allow_pickle=False) as data:
        assert set(data) == set(expected)
        for name, item in expected.items():
            np.testing.assert_array_equal(data[name], item, strict=True)
extra = dict(expected)
extra.update({
    'f': np.asfortranarray(source),
    'half': source.astype('>f2'),
    'be': source.astype('>f8'),
    'complex64': np.asfortranarray(expected['complex'].astype('>c8')),
    'i64': source.astype('>i8'),
    'u64': source.astype('<u8'),
    'i32': source.astype('>i4'),
    'u16': source.astype('>u2'),
})
result = {}
for dtype, values in [
    ('int64', [-(2**63), -(2**53 + 1), 0, 2**63 - 1]),
    ('uint64', [0, 2**53 + 1, 2**63, 2**64 - 1]),
]:
    matrix = np.array(values, dtype=dtype).reshape(2, 2)
    actual = np.load(io.BytesIO(base64.b64decode(payload[dtype])), allow_pickle=False)
    np.testing.assert_array_equal(actual, matrix, strict=True)
    for order in ['C', 'F']:
        buf = io.BytesIO()
        np.save(buf, matrix.astype(matrix.dtype.newbyteorder('>'), order=order))
        result[dtype + order] = base64.b64encode(buf.getvalue()).decode()
for name, fn in [('archive', np.savez), ('compressed', np.savez_compressed)]:
    buf = io.BytesIO()
    fn(buf, **extra)
    result[name] = base64.b64encode(buf.getvalue()).decode()
for major in [1, 2, 3]:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, extra['f'], version=(major, 0))
    result[str(major)] = base64.b64encode(buf.getvalue()).decode()
for name, x in [('large', np.array([2**60], dtype='int64')), ('objects', np.array([{}], dtype='object'))]:
    buf = io.BytesIO()
    np.save(buf, x)
    result[name] = base64.b64encode(buf.getvalue()).decode()
json.dump(result, sys.stdout)
