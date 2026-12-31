import { python } from "./python.mjs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import np from "numpy-typescript";
const count = Number(process.env.CASES ?? 48);
assert.ok(
  Number.isSafeInteger(count) && count > 0,
  "CASES must be a positive integer",
);
let state = 0x5eed53;
function rand() {
  state = (Math.imul(1664525, state) + 1013904223) >>> 0;
  return state / 2 ** 32;
}
const dim = (n = 6) => 1 + Math.floor(n * rand());
const sample = (shape) => np.zeros(shape).map(() => rand() * 6 - 3);
const serialize = (a) =>
  a instanceof np.NDArray
    ? {
        shape: a.shape,
        dtype: a.dtype,
        data: Array.from(a, (x) => (Number.isFinite(x) ? x : String(x))),
      }
    : Array.isArray(a)
      ? a.map(serialize)
      : a;
const cases = [],
  actual = [];
function check(name, args, value, typed = false) {
  const fn = name.split(".").reduce((obj, k) => obj?.[k], np);
  actual.push({ value: value ?? fn(...args), typed });
  cases.push({ name, args: args.map(serialize) });
}
for (let trial = 0; trial < count; trial++) {
  const [m, n, k] = [dim(), dim(), dim()],
    a = sample([m, n, k]),
    b = sample([n, k]),
    v = sample(k),
    u = sample([1, n, 1]);
  const shifted = b.slice("::-1", "::-1");
  const missing = shifted.map((x, i) => ((trial + i) % 4 === 0 ? NaN : x));
  for (const op of [
    "nanmin",
    "nanmax",
    "nanmean",
    "nanstd",
    "nanvar",
    "nanprod",
    "nansum",
    "nanmedian",
    "nancumsum",
    "nancumprod",
  ])
    check(op, [missing, -1]);
  // NumPy places dtype and out before ddof.
  for (const op of ["nanvar", "nanstd"]) {
    check(op, [missing, 0, null, null, 2], np[op](missing, 0, 2), true);
  }
  check("nanquantile", [missing, [0.2, 0.8], 0]);
  check("nanpercentile", [missing, 95, 1]);
  for (const op of [
    "isnan",
    "isinf",
    "isposinf",
    "isneginf",
    "logical_not",
    "nan_to_num",
    "negative",
    "positive",
    "square",
    "cbrt",
    "trunc",
    "floor",
    "ceil",
    "sign",
    "signbit",
    "sqrt",
    "absolute",
    "sinc",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arccosh",
    "arctanh",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "degrees",
    "radians",
  ])
    check(op, [missing], undefined, true);
  for (const op of [
    "fmin",
    "fmax",
    "divide",
    "floor_divide",
    "remainder",
    "fmod",
    "equal",
    "not_equal",
    "greater_equal",
    "less_equal",
    "logical_and",
    "logical_or",
    "logical_xor",
    "logaddexp2",
    "isclose",
  ])
    check(op, [missing, v], undefined, true);
  for (const op of [
    "union1d",
    "intersect1d",
    "setdiff1d",
    "setxor1d",
    "isin",
    "outer",
  ])
    check(op, [np.round(v), np.round(b)]);
  check("inner", [a, b]);
  check("vdot", [b, shifted]);
  check("unique", [np.round(a)]);
  check("searchsorted", [v.sort(), b]);
  check("digitize", [b, v.sort()]);
  check("flatnonzero", [b.gt(0)]);
  check("argwhere", [b.gt(0)]);
  check("count_nonzero", [b.gt(0), 1]);
  check("power", [b, 3]);
  check("clip", [b, -1, 1]);
  check("round", [b, 2]);
  check("tri", [m, n, -1]);
  check("tril", [a, -1]);
  check("triu", [a, 1]);
  check("diagflat", [v, 1]);
  check("transpose", [a, [1, 2, 0]]);
  check("swapaxes", [a, 0, 2]);
  check("expand_dims", [b, 1]);
  check("squeeze", [u]);
  check("ravel", [shifted]);
  check("resize", [b, [m, n + 1]]);
  check("append", [a, v]);
  check("linspace", [-3.25, 5.5, k]);
  check("arange", [-n, k, 0.4]);
  check("logspace", [-1, 2, m]);
  check("geomspace", [0.01, 60, k]);
  check("linalg.norm", [b, 1]);
  check("linalg.norm", [b, "nuc"]);
  check("fft.fftn", [a]);
  check("fft.rfftn", [a]);
  check("fft.ifftn", [a]);
  check("fft.ifft2", [b]);
  const small = np.zeros([m, 0, k]);
  check("mean", [small, 1]);
  check("prod", [small, [0, 1]]);
  check("sum", [small, 0]);
  check("multiply", [small, v]);
  const mode = ["same", "valid", "full"][trial % 3],
    w = sample(dim(8));
  check("correlate", [v, w, mode]);
  check("convolve", [v, w, mode]);
  check("hanning", [n]);
  check("hamming", [k]);
  check("blackman", [m]);
  check("bartlett", [n]);
  check("pad", [
    b,
    [
      [trial % 4, 3],
      [2, 1],
    ],
    ["edge", "reflect", "wrap", "symmetric"][trial % 4],
  ]);
  check("repeat", [a, trial % 3, 1]);
  check("tile", [b, [2, 1, 2]]);
  check("roll", [a, [2, -4], [0, 2]]);
  check("stack", [[a, a], -1]);
  check("concatenate", [[a, a], 1]);
  check("flip", [a, [0, 1]]);
  check("moveaxis", [a, [0, 2], [2, 1]]);
  check("rot90", [a, (trial % 7) - 3, [1, 2]]);
  check("average", [b, 1, np.abs(v).add(0.1)]);
  if (k > 1) {
    check("cov", [b]);
    check("corrcoef", [b]);
    check("gradient", [v]);
  }
  check("trapezoid", [a]);
  check("interp", [a, np.arange(k), v]);
  check("histogram", [b, 5], np.histogram(b, 5)[0]);
  const weights = np.abs(b).add(0.5);
  for (const args of [
    [missing, 7, [-2, 2], false, weights],
    [shifted, [-3, -1, 0, 0.5, 3], null, true, weights],
  ]) {
    check("histogram", args, np.histogram(...args)[0]);
  }
  const spd = b.matmul(b.T).add(np.eye(n).mul(0.25)),
    rhs = sample(n);
  for (const op of ["inv", "cholesky", "det", "eigvalsh"])
    check("linalg." + op, [spd]);
  check("linalg.solve", [spd, rhs]);
  check("linalg.matrix_power", [spd, -2]);
  check("linalg.solve", [np.stack([spd, spd.mul(2)]), sample([1, n, m])]);
  for (const op of ["svdvals", "pinv", "matrix_rank", "norm", "cond"])
    check("linalg." + op, [b]);
  check("linalg.svdvals", [np.stack([b, shifted, np.zeros(b.shape)])]);
  for (const order of [1, -1, "fro", "nuc"]) {
    check("linalg.cond", [spd.mul(1e-100), order]);
  }
  check("linalg.lstsq", [b, rhs], np.linalg.lstsq(b, rhs)[0]);
  check("linalg.norm", [a, 2, -1]);
  for (const p of [0, 1, 3, -2, 0.5]) {
    check("linalg.norm", [shifted, p, 0, true]);
  }
  check("linalg.norm", [a, "fro", [1, 2]]);
  const len = dim(83),
    norm = ["backward", "ortho", "forward"][trial % 3];
  check("fft.fft", [v, len, 0, norm]);
  check("fft.ifft", [v, len, 0, norm]);
  check("fft.rfft", [b, len, -1, norm]);
  check("fft.irfft", [b, len, -1, norm]);
  check("fft.fft2", [b]);
  check("fft.rfft2", [b]);
  check("fft.irfft2", [b, [m, k]]);
  check("fft.fftfreq", [len, 0.125]);
  check("fft.rfftfreq", [len, 0.125]);
  check("fft.fftshift", [v]);
  check("fft.ifftshift", [a]);
  const seed = trial * 999983;
  const rngChecks = {
    random: [[8, 5]],
    integers: [-17, 302, [7, 9]],
    uniform: [-5, 7, 64],
    normal: [2, 3, 512],
    exponential: [0.3, 512],
    gamma: [trial % 2 ? 0.7 : 2.5, 1, 40],
    standard_t: [7, 30],
    permutation: [20],
    choice: [15, 12, trial % 2 === 0],
    poisson: [trial % 2 ? 4.25 : 230, 128],
    binomial: [trial % 2 ? 37 : 500, trial % 3 ? 0.64 : 0.28, 128],
    beta: [trial % 2 ? 0.5 : 2.5, 0.7, 32],
  };
  for (const [op, args] of Object.entries(rngChecks))
    check(
      "random." + op,
      [seed, ...args],
      np.random.default_rng(seed)[op](...args),
    );
  const points = np.arange(8).sub(3),
    polynomial = sample(4);
  check("polyfit", [points, sample([8, 2]), 3]);
  check("polyval", [polynomial, b]);
  check("polyder", [polynomial, 2]);
  check("polyint", [polynomial, 2]);
  check("polyadd", [polynomial, v]);
  check("polymul", [polynomial, v]);
  check("vander", [v, 4]);
  const probs = [0.25, 0.05, 0.2, 0.1, 0.4];
  check(
    "random.choice",
    [seed, 5, 4, false, probs],
    np.random.default_rng(seed).choice(5, 4, false, probs),
  );
  const axis = trial % 4 === 3 ? null : (trial % 3) - 3;
  for (const op of [
    "sum",
    "prod",
    "mean",
    "std",
    "var",
    "max",
    "min",
    "ptp",
    "any",
    "all",
  ]) {
    check(op, [a, trial % 2 ? [0, 2] : axis]);
  }
  for (const op of [
    "cumsum",
    "cumprod",
    "argmax",
    "argmin",
    "sort",
    "argsort",
    "median",
  ])
    check(op, [a, axis]);
  for (const op of [
    "add",
    "multiply",
    "subtract",
    "maximum",
    "minimum",
    "less",
    "greater",
    "hypot",
    "arctan2",
    "logaddexp",
  ])
    check(op, [a, u], undefined, true);
  for (const op of [
    "exp",
    "sin",
    "log1p",
    "sqrt",
    "rint",
    "arcsinh",
    "isfinite",
  ])
    check(op, [b], undefined, true);
  check("quantile", [a, [0.1, 0.2, 0.5, 0.9], axis]);
  // Exercise partial selection, repeated ranks and varying NaN counts.
  const series = np.random.default_rng(seed).normal(0, 1, [3, 4, 97]);
  const gaps = series.map((x, i) => (i % 7 < i % 3 ? NaN : x));
  check("quantile", [
    series.slice("::-1", ":", "::-1"),
    [0.9, 0, 0.5, 0.9, 1],
    [2, 0],
  ]);
  check("nanpercentile", [gaps.T, [97, 10, 25, 50], 0]);
  check("nanmedian", [gaps, -1]);
  check("diff", [a, 2, -1]);
  const i = np.array([[dim(m) - 1], [dim(m) - m]]),
    j = np.array([0, -1, dim(k) - 1]);
  check("groups", [a, i, j], a.index(i, ":", j));
  check("masked", [a], a.index(a.sum(-1).gt(0)));
  const columns = v.gt(0),
    rows = b.sum(-1).lt(2);
  check("trailing_mask", [a, columns], a.index("...", columns));
  check("trailing_scatter", [a, columns], a.copy().setAt(["...", columns], -5));
  check("mixed_mask", [a, rows], a.index(null, "...", rows, -1));
  const values = sample([2, 3, n]);
  check("scatter", [a, i, j, values], a.copy().setAt([i, ":", j], values));
  const lo = dim(n) - n,
    hi = dim(n);
  check(
    "views",
    [a, lo, hi],
    a.slice("::-1", np.slice(lo, hi, 2), "::-2").transpose([2, 0, 1]),
  );
  check(
    "strided",
    [a, b],
    a.slice("::-1", ":", "::-1").mul(b.slice(":", "::-1")),
  );
  check("take_along_axis", [a, a.argsort(-1), -1]);
  check("matmul", [a, b.T]);
  check("matmul", [v, a.swapaxes(1, 2)]);
  check("dot", [a, a.swapaxes(1, 2)]);
  check("einsum", ["...ij,kj->...ik", a, b]);
  check("tensordot", [
    a,
    b,
    [
      [1, 2],
      [0, 1],
    ],
  ]);
  check("cross", [sample([n, 3]), sample(3)]);
  check("kron", [v, b]);
  check("diagonal", [a, (trial % 5) - 2, 1, 2]);
  check("trace", [a, (trial % 5) - 2, 0, 2]);
  check("where", [a.gt(0), v, u]);
  for (const dt of ["int8", "uint16", "int32", "float32", "float64"]) {
    const x = b.mul(12).astype(dt),
      y = v.mul(5).astype(dt);
    for (const op of ["add", "multiply", "maximum"])
      check(op, [x, y], undefined, true);
  }
}
const proc = spawnSync(
  python,
  [fileURLToPath(new URL("oracle.py", import.meta.url))],
  {
    encoding: "utf8",
    input: JSON.stringify(cases),
    maxBuffer: 256 * 1024 * 1024,
  },
);
if (proc.error) throw proc.error;
if (proc.status !== 0) throw Error(proc.stderr);
const { version, results } = JSON.parse(proc.stdout);
assert.equal(results.length, cases.length);
let elements = 0;
function compare(a, b, typed) {
  if (Array.isArray(b)) {
    compare(a.real, b[0], typed);
    compare(a.imag, b[1], typed);
    return;
  }
  a = np.asarray(a);
  assert.deepEqual(a.shape, b.shape);
  if (typed) assert.equal(a.dtype, b.dtype);
  assert.equal(a.size, b.data.length);
  for (let i = 0; i < a.size; i++) {
    const x = a.item(i),
      y = Number(b.data[i]);
    elements++;
    if (x === y || (Number.isNaN(x) && Number.isNaN(y))) continue;
    if (/^(u?int|bool)/.test(b.dtype))
      throw Error("Integer mismatch at " + i + ": " + x + " vs " + y);
    const eps = b.dtype === "float32" ? 3e-6 : 2e-10;
    if (
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      Math.abs(x - y) <= eps * (1 + Math.abs(y))
    )
      continue;
    throw Error("Index " + i + " returned " + x + ", expected " + y);
  }
}
const failures = new Map();
actual.forEach(({ value, typed }, i) => {
  try {
    compare(value, results[i], typed);
  } catch (err) {
    const key = cases[i].name;
    if (!failures.has(key))
      failures.set(key, {
        i,
        message: err.message,
        shape: cases[i].args[0]?.shape,
      });
  }
});
if (failures.size) {
  console.error(failures);
  process.exitCode = 1;
} else
  console.log(
    "NumPy " +
      version +
      " matched " +
      cases.length +
      " cases (" +
      elements +
      " values, " +
      new Set(cases.map((c) => c.name)).size +
      " operations and scenarios).",
  );
