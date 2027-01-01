# NumPy TypeScript

Fit a least-squares model, analyze a signal or apply the same calculation to every row of a matrix. NumPy TypeScript works with multidimensional arrays in Node.js and browsers. Use NumPy files to exchange arrays and Fourier spectra with Python.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Check a reversed view](#check-a-reversed-view) · [Features](https://github.com/Lakehouse-Typescript/numpy-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/numpy-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notice](NOTICE)

## Quick start

Try the [fare model](examples/fit.mjs) and [spectrum analysis](examples/spectrum.mjs) from the repository root.

```sh
npm ci
npm run demo
```

- The fare model estimates a base fee of `3.00` plus `2.00` per kilometre, or `27.00` for a 12 km trip.
- The spectrum analysis picks out a `37 Hz` tone in a one-second signal.

## Center a set of measurements

Save this as `center.mjs` in the same directory and run `node center.mjs`. Each row holds two measurements. `samples.mean(0)` gives the column means, `[12, 110]`. Broadcasting lets you subtract that pair from every row.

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

The output shows the centered observations and their sample covariance matrix. Use `.item()` for a scalar and `.tolist()` for nested data.

## Check a reversed view

The [unit price example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#calculate-unit-prices) reverses the rows of a matrix and reorders the matching totals. The prices stay at `3` for tea and `5` for coffee.

[Array examples](GUIDE.md) · [Exchange arrays with Python](GUIDE.md#exchange-arrays-with-python) · [Numerical model](GUIDE.md#numerical-model)

## Install from source

From the repository root, build the package and try it in a temporary project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { np } from 'numpy-typescript'; console.log(np.array([2, 3]).sum().item())")
```

The array contains `2` and `3`. Their sum is `5`.
