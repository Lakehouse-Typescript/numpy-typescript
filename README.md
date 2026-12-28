# NumPy TypeScript — Multidimensional arrays and linear algebra

Slice typed arrays, broadcast operations across a matrix and fit a least-squares model in Node.js or a browser. Exchange arrays and Fourier spectra with Python using NumPy files.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/numpy-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/numpy-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notice](NOTICE)

## Quick start

Run the [fare model](examples/fit.mjs) and [spectrum analysis](examples/spectrum.mjs) from the checkout.

```sh
npm ci
npm run demo
```

The first example estimates a fare of `27.00` for 12 kilometres. The second finds a 37 Hz tone in a one-second signal.

## Center a set of measurements

Save this as `center.mjs` in the built checkout and run `node center.mjs`. Each row is one observation. Subtracting the column means broadcasts a two-element vector across all three rows.

```ts
import { np } from "numpy-typescript";

const samples = np.array([
  [10, 100],
  [12, 120],
  [14, 110],
]);

const centered = samples.sub(samples.mean(0));
console.log(centered.tolist()); // [[-2, -10], [0, 10], [2, 0]]
console.log(centered.T.matmul(centered).div(2).tolist()); // [[4, 10], [10, 100]]
```

Use `.item()` for a scalar and `.tolist()` for nested data.

[Array examples](GUIDE.md) · [Exchange arrays with Python](GUIDE.md#exchange-arrays-with-python) · [Numerical model](GUIDE.md#numerical-model)
