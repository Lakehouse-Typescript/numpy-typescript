# NumPy array operations and Python interchange

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Features](FEATURES.md)

[Install a local build](#install-a-local-build) · [Find the median of each feature](#find-the-median-of-each-feature) · [Measure each row of a view](#measure-each-row-of-a-view) · [Keep Arrow nulls](#keep-arrow-nulls) · [Fit a fare model](#fit-a-fare-model) · [Align readings to a regular grid](#align-readings-to-a-regular-grid) · [Exchange arrays with Python](#exchange-arrays-with-python)

## Install a local build

Run `npm pack` from the checkout and install the resulting archive with npm in your project.

Use `import np from "numpy-typescript"` for the same namespace, or import individual functions such as `array`, `mean`, and `matmul`. Numeric operations return arrays, including zero-dimensional results. Use `.item()` for a number and `.tolist()` for nested data.

## Find the median of each feature

Use axis `0` to reduce the observations in each column. `nanmedian` uses the measured values, including zeros, and returns `NaN` for an entirely missing column. It works on reversed views too.

```js
import np from "numpy-typescript";

const trips = np.array([[10, 1], [20, 2], [30, NaN], [40, 4]]);
console.log(np.nanmedian(trips.slice("::-1", ":"), 0).tolist()); // [25, 2]
```

## Measure each row of a view

Each row below stores two coordinates and a timestamp. Slice out the coordinates and pass axis `1` to compute one distance per row. The norm reads directly from the original storage.

```js
import np from "numpy-typescript";

const readings = np.array([[3, 4, 100], [5, 12, 101]]);
const points = readings.slice(":", ":2");
console.log(np.linalg.norm(points, 2, 1).tolist()); // [5, 13]
```

To share the view with `scipy-typescript`, pass `points` to its `asMatrix` helper. The result is a fresh array of rows in the selected order.

## Keep Arrow nulls

`np.ma.fromArrow` opens a numeric vector as a masked array. A fixed-size list becomes a matrix. Each missing list masks its entire row, and missing child elements mask individual cells. Valid NaNs remain distinct from nulls.

```js
import np from "numpy-typescript";
import { fixedSizeList, vectorFromArray, vectorFromBuffers } from "arrow-typescript";

const locations = vectorFromArray(
  [[0, 4], null, [2, null], [4, 8]],
  fixedSizeList("float32", 2),
);
const xy = np.ma.fromArrow(locations);
console.log(xy.count(0).tolist()); // [3, 2]
console.log(xy.mean(0).filled(NaN).tolist()); // [2, 6]
const y = np.ma.toArrowBuffers(xy.slice(":", 1));
console.log(vectorFromBuffers(y.type, y).toArray()); // [4, null, null, 8]
```

Aligned numeric data uses a read-only view of the Arrow storage. Pass `{ copy: true }` for independent values. Boolean and float16 vectors expand to byte booleans and float32 respectively. Integer support covers signed and unsigned 8-, 16- and 32-bit values. Keep 64-bit identifiers in their original Arrow column or a pandas index.

For a DataFrame, use `np.ma.fromView(frame.toMaskedMatrix())`. The row-major values and mask share the supplied buffers. One mask byte marks each missing cell with `1` and each observation with `0`. The array supports `get`, `slice`, `.T`, `count`, `sum` and `mean`. Fully masked groups yield masked results. Use `filled(value)` to create an independent dense array.

## Fit a fare model

The [complete example](examples/fit.mjs) estimates a fixed fee and a price per kilometre. The first column represents the fixed fee. The second contains trip distances.

```ts
import { np } from "numpy-typescript";

const km = np.array([2, 4, 6, 8, 10]);
const fares = np.array([7.1, 11, 14.8, 19, 23.1]);
const design = np.column_stack([np.ones_like(km), km]);
const [coefficients, residuals, rank] = np.linalg.lstsq(design, fares);

console.log(coefficients.round(2).tolist()); // [3, 2]
console.log(np.dot([1, 12], coefficients).item().toFixed(2)); // 27.00
console.log(rank, residuals.item().toFixed(2)); // 2, 0.06
```

## Align readings to a regular grid

Use `linspace` to choose the sample times and `interp` to estimate values between observations. Supply the observed times in increasing order.

```js
import np from "numpy-typescript";

const times = np.linspace(0, 4, 5);
const readings = np.interp(times, [0, 1, 4], [20, 23, 29]);
console.log(readings.tolist()); // [20, 23, 25, 27, 29]
```

`interp` extends the first and last readings beyond the observed interval. Pass custom values as the fourth and fifth arguments to mark those samples.

## Exchange arrays with Python

Use bytes for file, network, and browser storage. This Node.js example writes a real signal and its complex spectrum to a compressed archive.

```js
import { writeFile } from "node:fs/promises";
import np from "numpy-typescript";

const signal = np.array([1, 0, -1, 0]);
const spectrum = np.fft.rfft(signal);
const data = await np.savez_compressed({ signal, spectrum });
await writeFile("signal.npz", data);
```

In Python, open the same file with NumPy.

```python
import numpy as np

with np.load("signal.npz", allow_pickle=False) as data:
    restored = np.fft.irfft(data["spectrum"], n=data["signal"].size)
    np.testing.assert_allclose(restored, data["signal"], atol=1e-12)
```

The [spectrum example](examples/spectrum.mjs) finds a 37 Hz tone in a one-second signal and verifies the inverse transform.

## Numerical model

- Real arrays use typed storage for `float64`, `float32`, signed and unsigned 8-, 16-, and 32-bit integers, and booleans. JavaScript numeric literals default to `float64`.
- Basic slices and transposes share storage. Integer-array and mask selections return copies. `setAt` writes through a selection.
- Reductions accept negative axes, axis lists, and `keepdims`. Sums use compensated accumulation. Integer sums and products return `float64`.
- Dense linear algebra works on real matrices. Complex arrays carry two real components for Fourier analysis, complex arithmetic, and binary exchange.
- This independent implementation covers the numerical workflows in the [API guide](FEATURES.md). The guide describes scalar results, dtype choices, precision, and file formats.

## Local checks

| Command                | What it runs                                                                    |
| ---------------------- | ------------------------------------------------------------------------------- |
| `npm run build`        | ES modules and declaration files in `dist`                                      |
| `npm run typecheck`    | Strict source and consumer type checks                                          |
| `npm test`             | Deterministic unit, numerical, and file tests                                   |
| `npm run coverage`     | Local line, branch, and function coverage                                       |
| `npm run test:parity`  | Seeded comparisons and two-way file exchange with Python NumPy                  |
| `npm run test:package` | Offline install in a clean project, declaration checks, and both examples       |
| `npm run test:browser` | ES modules, examples, linear algebra, FFT, sampling, and NPZ in headless Chrome |
| `npm run bench`        | Local timing medians after three warmups                                        |

The Python comparison uses an interpreter with NumPy 2.x. The runner finds the local `.venv` automatically. Use `PYTHON` to select another interpreter. Set `CASES` for the number of generated batches and `CHROME` for a custom browser executable.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'numpy>=2'
PYTHON=.venv/bin/python CASES=128 npm run test:parity
```

The comparison runner sends deterministic arrays to Python, checks shapes and values, and verifies selected dtypes. The exchange checks exercise NPY and NPZ in both directions.
