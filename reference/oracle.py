"""Evaluate the numerical cases from compare.mjs in a single Python process."""
import json
import math
import sys
import warnings

import numpy as np


def read(x):
    if isinstance(x, dict) and 'shape' in x:
        return np.array(x['data'], dtype=x['dtype']).reshape(x['shape'])
    if isinstance(x, list):
        return [read(i) for i in x]
    return x


def number(x):
    if math.isfinite(x):
        return x
    return 'NaN' if math.isnan(x) else ('Infinity' if x > 0 else '-Infinity')


def record(value):
    a = np.asarray(value)
    if a.dtype.kind == 'c':
        return [record(a.real), record(a.imag)]
    return dict(shape=list(a.shape), dtype=str(a.dtype),
                data=[number(x) for x in a.ravel().tolist()])


def evaluate(case):
    name = case['name']
    args = read(case['args'])
    if name == 'views':
        a, b, c = args
        return a[::-1, b:c:2, ::-2].transpose(2, 0, 1)
    if name == 'groups':
        a, i, j = args
        return a[i.astype(int), :, j.astype(int)]
    if name == 'scatter':
        a, i, j, x = args
        a[i.astype(int), :, j.astype(int)] = x
        return a
    if name == 'masked':
        a, = args
        return a[a.sum(axis=-1) > 0]
    if name == 'strided':
        a, b = args
        return a[::-1, :, ::-1] * b[:, ::-1]
    if name == 'trailing_mask':
        a, mask = args
        return a[..., mask]
    if name == 'trailing_scatter':
        a, mask = args
        a[..., mask] = -5
        return a
    if name == 'mixed_mask':
        a, mask = args
        return a[None, ..., mask, -1]
    if name.startswith('random.'):
        seed, *params = args
        return getattr(np.random.default_rng(seed), name.split('.')[1])(*params)
    mod = np
    if name.startswith('linalg.') or name.startswith('fft.'):
        module, name = name.split('.')
        mod = getattr(np, module)
    if name in ('sum', 'mean', 'var', 'std', 'prod', 'max', 'min', 'all', 'any', 'ptp') and isinstance(args[1], list):
        args[1] = tuple(args[1])
    if name == 'norm' and len(args) > 2 and isinstance(args[2], list):
        args[2] = tuple(args[2])
    if name == 'svdvals':
        return np.linalg.svd(args[0], compute_uv=False)
    if name == 'lstsq':
        return np.linalg.lstsq(*args, rcond=None)[0]
    if name == 'histogram':
        return np.histogram(*args)[0]
    if name == 'take_along_axis':
        args[1] = args[1].astype(int)
    return getattr(mod, name)(*args)


def main():
    warnings.simplefilter('ignore', RuntimeWarning)
    results = []
    for index, case in enumerate(json.load(sys.stdin)):
        try:
            results.append(record(evaluate(case)))
        except Exception as error:
            raise RuntimeError(f"Case {index} {case['name']}") from error
    json.dump({'version': np.__version__, 'results': results}, sys.stdout, allow_nan=False)


if __name__ == '__main__':
    main()
