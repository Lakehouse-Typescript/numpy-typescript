# Numerical array guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Storage](#storage-and-ownership) · [Indexing](#selecting-and-writing-values) · [Shapes](#shapes-and-broadcasting) · [Statistics](#statistics-and-ordering) · [Linear algebra](#linear-algebra) · [Spectra](#complex-arrays-and-spectra) · [Sampling](#random-sampling) · [Exchange](#file-exchange)

Follow the examples with `import np from "numpy-typescript"`, or import individual functions by name.

For TypeScript annotations, the package exports `Input`, `Shape`, `Axis`, `Index`, `DType`, `TypedArray`, `NDArray`, and `ComplexArray`.

## Storage and ownership

`np.array(value, dtype?)` copies the input. `np.asarray(value, dtype?)` reuses an existing array or a compatible typed buffer. Both accept numbers, booleans, rectangular nested arrays, and supported typed arrays. Pass the dtype as a name, a constant such as `np.float32`, or an options object such as `{ dtype: "float32" }`.

| Input or operation                                     | Representation                                                                               |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| JavaScript numbers, numeric lists, ranges, empty lists | `float64`                                                                                    |
| Boolean lists and comparison results                   | `bool` with one byte per value                                                               |
| Typed arrays                                           | Corresponding `float32`, `float64`, `int8`, `uint8`, `int16`, `uint16`, `int32`, or `uint32` |
| Mixed numeric arrays                                   | A shared type selected by `promote_types` and `result_type`                                  |
| Signed and unsigned 32-bit mixture                     | `float64`                                                                                    |
| Integer sums, products, means, and variances           | `float64`                                                                                    |
| Indices returned by sorting                            | `int32`                                                                                      |
| `searchsorted` and `digitize` positions                | `int32` for vectors shorter than 2³¹ entries, otherwise `float64`                            |
| Complex spectra                                        | `ComplexArray` with two `float64` components                                                 |

The real array engine uses JavaScript number arithmetic. Exact integer calculations stay within the safe integer range. Integer constructors and scalar writes check the representable range. Arithmetic and explicit `.astype()` casts use fixed-width conversion, including wraparound. A JavaScript integer combined with a typed integer array uses that dtype for arithmetic and checks the scalar range. Use `.astype("float64")` to widen the array first. `iinfo` and `finfo` describe each type.

- Inspect `shape`, `size`, `ndim`, `dtype`, `itemsize`, `nbytes`, `isContiguous`, and `writable`. Strides and offsets count **elements**. The size fields `itemsize` and `nbytes` count bytes.
- `data` is the underlying typed storage, including any elements outside the view. Use `toTypedArray()` for an independent buffer in logical row-major order. Mutating raw storage directly affects every view.
- `get(...indices)` reads one numeric value. `item()` reads a one-element array. `item(i)` uses a flat index. Iteration, `values()`, and `flat` visit numbers in logical order, including 0 and 1 for booleans. `tolist()` and `toArray()` preserve the nested shape and return true and false for boolean values.
- Use `array2string(a, { precision: 4, threshold: 100, edgeitems: 2 })` to preview large arrays. Node.js inspection includes the shape and dtype.
- A reduction over all dimensions gives a zero-dimensional array. For example, `np.sum([1, 2, 3]).item()` returns `6`. A scalar array has shape `[]`, size 1. An empty vector has shape `[0]`, size 0.

### Creation

Use `zeros`, `ones`, `empty`, `full` and their `_like` forms for initialized storage. JavaScript initializes fresh buffers to zero. Use `arange`, `linspace`, `geomspace`, and `logspace` for sampling. `linspace(start, stop, num, endpoint, dtype, axis)` accepts array endpoints and inserts the sample axis.

Use `eye`, `identity`, `diag`, `diagflat`, `diagonal`, `tri`, `tril`, `triu`, and `trace` for matrix structure. `meshgrid([x, y], { indexing: "ij", sparse: true })` builds coordinate grids. `indices`, `fromfunction`, `fromiter`, and `frombuffer` support generated and packed data. `frombuffer(buffer, dtype, count, offset)` uses a byte offset and native byte order.

### Share and transfer feature matrices

`np.fromView({ data, shape, strides?, offset?, dtype?, writable? })` borrows a numeric typed array. Pass a tensor, a frame's typed matrix, or a plain descriptor. The typed array determines the dtype. Set `dtype: "bool"` for boolean bytes. Strides and the offset count elements from the start of `data`, including when `data` is a subarray. The default layout is row-major.

```ts
const features = np.fromView({
  data: Float32Array.of(10, 20, 99, 30, 40, 99),
  shape: [2, 2],
  strides: [3, 1],
});
const shared = np.toView(features.T);
shared.strides; // [1, 3]
shared.data === features.data; // true
const packet = np.packView(shared);
const received = structuredClone(packet, { transfer: [packet.data.buffer] });
np.fromView(received).tolist(); // [[10, 30], [20, 40]]
features.get(0, 1); // 20
```

Use `np.toView(source)` to pass a plain descriptor to a library that reads strided buffers. It shares the original typed array and supplies `shape`, `strides`, `offset`, `dtype` and `writable`. A consumer can read element `[i, j]` at `offset + i * strides[0] + j * strides[1]`. The descriptor keeps the full storage alive, including values outside a slice. Consumers writing to `data` directly should honor `writable`.

Use `writable: false` to read shared data through a read-only view. For independent edits use `np.fromView(source, { copy: true })`. For worker messages use `np.packView(source)` to copy just the logical elements into a fresh contiguous buffer with `shape` and `dtype`. Transposed, reversed and broadcast views keep their logical order. Each helper reads the supplied `data` property once, so a tensor that returns a snapshot shares only that snapshot.

## Selecting and writing values

```ts
const a = np.arange(12).reshape(3, 4);
const view = a.slice("::-1", "1::2");
view.set(0, 0, 90); // a.get(2, 1) is now 90
const rows = a.index([2, 0]); // independent copy
const selected = a.index(a.gt(8)); // [90, 10, 11]
a.setAt([a.gt(8)], -1);
a.slice(":", 0).assign([10, 20, 30]);
```

Pass one selector per axis. Integers select and drop an axis. Negative indices count from the end. `":"` retains an axis. Strings such as `"1:8:2"` and `np.slice(1, 8, 2)` use an exclusive stop. `np.slice(3)` selects the first three positions. Use `"..."` or `np.ellipsis` to fill the remaining axes. Use `null` or `np.newaxis` for a length-one dimension.

`index` also accepts integer arrays and boolean masks. Integer indices broadcast together. Use `a.index(...np.ix_([0, 2], [1, 3]))` for a Cartesian selection. A boolean mask selects entries or matching leading blocks. Advanced selections copy values. `setAt([selectors], value)` updates the source in logical order. The last write to a repeated index wins. Assignments stage overlapping source values before writing.

Integer destinations check all values in a JavaScript list before assignment. `put` and `place` also check typed sources before updating shared storage. To use fixed-width wraparound, convert the source explicitly with `.astype(destination.dtype)` first. When `where` selects an integer dtype, both scalar choices must fit that dtype.

| Task                | Functions                                                                                        |
| ------------------- | ------------------------------------------------------------------------------------------------ |
| Select and scatter  | `getitem`, `setitem`, `take`, `take_along_axis`, `put`, `place`, `copyto`, `compress`, `extract` |
| Find entries        | `nonzero`, `flatnonzero`, `argwhere`, `where`, `select`, `count_nonzero`                         |
| Convert coordinates | `ravel_multi_index`, `unravel_index`, `ix_`, `ndindex`, `ndenumerate`                            |

## Shapes and broadcasting

`reshape([rows, cols])` and `.reshape(rows, cols)` infer one dimension marked `-1`. Reshaping shares compatible stride runs and copies when the new layout requires it. `ravel` shares a contiguous row-major layout. `flatten()` always copies. `T`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, and `flip` give views.

Dimensions align from the right. Equal lengths pair directly and length one expands to match its partner. `broadcast_shapes` calculates the common shape. `broadcast_to` and `broadcast_arrays` expose read-only views. Use `.copy()` for writable storage. `sliding_window_view(a, width, axis)` provides overlapping read-only windows.

| Task           | Functions                                                                                                                             |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Join and split | `concatenate`, `stack`, `unstack`, `hstack`, `vstack`, `dstack`, `column_stack`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit` |
| Rearrange      | `flip`, `flipud`, `fliplr`, `roll`, `rot90`, `repeat`, `tile`, `resize`, `append`, `delete`, `apply_along_axis`                       |
| Pad edges      | `pad(a, width, mode, constant)` with `constant`, `edge`, `wrap`, `reflect`, or `symmetric`                                            |
| Normalize rank | `atleast_1d`, `atleast_2d`, `atleast_3d`, `ascontiguousarray`                                                                         |

## Arithmetic and comparisons

Array methods include `add`, `sub`, `mul`, `div`, `pow`, `mod`, `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `clip`, `round`, `dot`, and `matmul`. Top-level functions accept the same array inputs in both operand positions.

- Arithmetic includes `add`, `subtract`, `multiply`, `divide`, `floor_divide`, `remainder`, `divmod`, `power`, `sqrt`, `cbrt`, `abs`, `sign`, `minimum`, `maximum`, `fmin`, and `fmax`.
- Transforms include trigonometric and hyperbolic functions, their inverses, `hypot`, `sinc`, logarithms, exponentials, `expm1`, `log1p`, `logaddexp`, and `logaddexp2`. Rounding uses ties to even.
- Comparisons include `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `array_equal`, `array_equiv`, `isclose`, and `allclose`. Use `allclose(a, b, rtol, atol, equal_nan)` for numerical tolerances.
- Logic includes `logical_and`, `logical_or`, `logical_xor`, `logical_not`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert`, `isnan`, `isfinite`, `isinf`, and `nan_to_num`.

## Statistics and ordering

```ts
const a = np.array([
  [2, 4],
  [4, 8],
  [6, 12],
]);
const center = a.mean({ axis: 0, keepdims: true });
const scale = a.std({ axis: 0, ddof: 1, keepdims: true });
console.log(a.sub(center).div(scale).tolist()); // [[-1, -1], [0, 0], [1, 1]]
```

Use `axis: null` for all dimensions and `axis: -1` for the last. Multiple axes fit in an array. `keepdims` preserves length-one dimensions. Variance and standard deviation use a divisor of `count - ddof` with `ddof` defaulting to zero. Use `std(a, axis, ddof, keepdims)` or a single options object.

For floating-point inputs, `nanvar` and `nanstd` count non-NaN values in each slice. A slice with `count <= ddof` returns `NaN`. Integer and boolean inputs follow `var` and `std`.

| Task            | Functions                                                                                                                                                                |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Reduce and scan | `sum`, `prod`, `min`, `max`, `ptp`, `all`, `any`, `argmin`, `argmax`, `cumsum`, `cumprod`, `diff`                                                                        |
| Summarize       | `mean`, `average`, `var`, `std`, `median`, `quantile`, `percentile`, `cov`, `corrcoef`                                                                                   |
| Skip NaNs       | `nansum`, `nanprod`, `nanmean`, `nanmin`, `nanmax`, `nanvar`, `nanstd`, `nanmedian`, `nanquantile`, `nanpercentile`, `nanargmin`, `nanargmax`, `nancumsum`, `nancumprod` |
| Order and group | `sort`, `argsort`, `lexsort`, `searchsorted`, `bincount`, `digitize`, `histogram`, `histogram_bin_edges`                                                                 |
| Sets            | `unique`, `unique_all`, `isin`, `union1d`, `intersect1d`, `setdiff1d`, `setxor1d`                                                                                        |

`searchsorted` and `digitize` can return the length of the key or bin vector. For example, `np.searchsorted(np.broadcast_to([7], [2 ** 32]), 8).item()` returns `4294967296`. A broadcast vector shares one stored key, so memory use stays constant for this lookup.

Sorts return new arrays and preserve ties. `unique_all` returns `values`, `indices`, `inverse_indices`, and `counts`. Quantiles use linear interpolation.

Request several percentiles together with `np.percentile(a, [50, 95, 99], 1)`. For a matrix with `m` rows, the result has shape `[3, m]` in the requested order. Percentiles, quantiles and medians reuse a temporary buffer sized for one slice and leave the input unchanged.

`histogram(a, bins, limits, density, weights)` returns `[counts, edges]`. Each bin includes its left edge. The final bin also includes its right edge. Weights must have the same shape as the samples. Both can be strided views.

Pass a bin count for equal-width bins or supply a nondecreasing list of edges. If floating-point rounding would give two generated edges the same value, `histogram` and `histogram_bin_edges` throw a `RangeError`. Choose fewer bins or a wider range. Explicit edges may repeat and must be free of `NaN`.

## Linear algebra

Use `matmul` for broadcast matrix batches, `dot` for NumPy-style axis contraction, and `einsum` for named indices and ellipses. Related functions include `inner`, `outer`, `vdot`, `kron`, `tensordot`, and `cross`.

| Under `np.linalg`                     | Result and method                                                                                                                       |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `solve(A, b)`, `inv(A)`               | Partial-pivot elimination on square matrices. A rank-one right-hand side is a vector. Higher ranks contain columns of right-hand sides. |
| `det`, `slogdet`, `matrix_power`      | Determinant, sign and log magnitude, or an integer matrix power                                                                         |
| `cholesky(A, upper)`                  | Triangular factor of a positive definite matrix                                                                                         |
| `qr(A, mode)`                         | Householder factors `[Q, R]` in reduced or complete form                                                                                |
| `eigh(A, UPLO)`, `eigvalsh(A)`        | Symmetric eigensystem with ascending eigenvalues and column eigenvectors                                                                |
| `svd(A, full_matrices)`, `svdvals(A)` | One-sided Jacobi SVD with descending singular values. Reduced factors reconstruct with `U.mul(s).matmul(Vt)` for a matrix.              |
| `lstsq(A, b, rcond)`                  | Minimum-norm solution, residual sums of squares, numerical rank, and singular values for a 2-D design                                   |
| `pinv`, `matrix_rank`, `norm`, `cond` | Pseudoinverse, rank, vector and matrix norms, and condition number                                                                      |

The factorizations use double precision and target dense CPU workloads. Choose `solve` for square systems with a unique solution and `lstsq` or `pinv` for rank-deficient models. Catch `linalg.LinAlgError` for details about singular systems, matrix dimensions, and convergence.

`norm(A, 2, 1)` measures each row and `norm(A, 2, 0)` measures each column. Both read the selected axis directly, including reversed slices and broadcast values. Pass `true` as the fourth argument to keep that axis at length one.

`polyfit` solves a scaled Vandermonde system with SVD. Coefficients run from highest power to constant. Use `polyval`, `polyder`, `polyint`, `polyadd`, `polysub`, `polymul`, `polydiv`, `poly`, and `vander` to work with polynomials.

## Complex arrays and spectra

`np.complex(real, imag)` broadcasts two real components. Access `.real` and `.imag`, or use `.get()` and `.item()` for a pair with `re` and `im` fields. Complex methods include `add`, `sub`, `mul`, `div`, `matmul`, `conj`, `abs`, `angle`, `reshape`, and `slice`.

Complex division scales extreme values before combining products. For example, `z.div(z).item()` gives `{ re: 1, im: 0 }` for `z = np.complex(Number.MAX_VALUE, Number.MAX_VALUE)`, even though its magnitude overflows. Dividing by `np.complex(0, 0)` divides each component by zero, producing signed infinity for a nonzero component and `NaN` for zero.

- Under `np.fft`, use `fft`, `ifft`, `rfft`, and `irfft` for a single axis. The `2` and `n` suffixes select two or more dimensions. Pass the original length to `irfft` for odd-length signals.
- Normalization options are `"backward"` (default), `"forward"`, and `"ortho"`. Powers of two use radix-2 transforms. Other lengths use Bluestein convolution.
- `fftfreq`, `rfftfreq`, `fftshift`, and `ifftshift` manage frequency bins.
- Signal and calculus tools include `convolve`, `correlate`, `hanning`, `hamming`, `blackman`, `bartlett`, `interp`, `trapezoid`, and `gradient`. Gradients support a constant spacing per selected axis.

## Random sampling

```ts
const rng = np.random.default_rng(42);
const draws = rng.integers(0, 100, 5);
console.log(draws.tolist()); // [8, 77, 65, 43, 43]
const checkpoint = rng.bit_generator.snapshot();
const first = rng.normal(0, 1, [2, 3]);
rng.bit_generator.restore(checkpoint);
console.log(np.array_equal(first, rng.normal(0, 1, [2, 3]))); // true
```

The generator uses SeedSequence and PCG64. Seeds can be nonnegative safe integers, bigints, or lists of either. Raw draws use 64-bit bigints. A checkpoint includes the cached half-word used by integer sampling.

Use `random`, `uniform`, `integers`, `choice`, `permutation`, and `shuffle` for basic sampling. Distribution methods include `normal`, `standard_normal`, `lognormal`, `exponential`, `standard_exponential`, `gamma`, `beta`, `chisquare`, `standard_t`, `binomial`, `poisson`, and `multivariate_normal`. Distribution parameters are scalars. Multivariate normal uses a Cholesky factor. Specify the size as a number or a shape. An omitted size produces a scalar array for univariate draws. `shuffle` updates its argument in place.

The comparison suite checks seeded samples against NumPy with numerical tolerances. Use `bit_generator.random_raw()` for exact PCG64 stream comparisons. Transcendental functions and distribution algorithms can vary in the last few bits across runtimes.

## File exchange

| Function                                        | Data                                                                                               |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `save(a)`, `load(bytes)`                        | One NPY array. `saveNpy` and `loadNpy` are aliases.                                                |
| `savez({ x, y })`                               | A stored ZIP32 archive of NPY members                                                              |
| `await savez_compressed({ x, y })`              | A DEFLATE-compressed NPZ archive                                                                   |
| `await loadz(bytes, maxBytes)`                  | Named arrays from stored and compressed members. The default total inflated size limit is 256 MiB. |
| `loadtxt(text, options)`, `savetxt(a, options)` | Numeric rows, custom delimiters, comment markers, and optional headers                             |

NPY reading accepts versions 1–3, either byte order, and C or Fortran layout. The numerical header parser accepts primitive real, boolean, and complex types. Half-precision floats widen to `float64`. The default 64-bit integer reader checks JavaScript’s safe number range. Use `load(bytes, { integers: "bigint" })` to preserve the full signed and unsigned ranges. Complex inputs widen to `complex128`. Writing creates little-endian, row-major NPY v1 data.

Browser compression uses raw DEFLATE streams. Earlier Node.js 20 runtimes use their built-in zlib codec. Use typed bytes with `fetch`, `Blob`, or Node.js filesystem APIs.

### Exchange exact 64-bit integers

```js
import np from "numpy-typescript";

const ids = new np.NpyIntegerArray(
  BigUint64Array.of(1n, 9007199254740993n),
  [1, 2],
);
const restored = np.load(np.save(ids), { integers: "bigint" });
if (restored instanceof np.NpyIntegerArray) console.log(restored.data[1]); // 9007199254740993n
```

Pass a `BigInt64Array` or `BigUint64Array` directly to `save` for a vector. For matrices and scalars, `NpyIntegerArray` pairs row-major bigint storage with a shape. The exact mode applies to NPY `int64` and `uint64` values. Other numerical types keep their usual array representation.
