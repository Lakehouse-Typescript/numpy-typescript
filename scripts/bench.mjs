import np from "numpy-typescript";
import { performance } from "node:perf_hooks";
import { cpus } from "node:os";
const rng = np.random.default_rng(42);
const a = rng.normal(0, 1, [1024, 1024]),
  b = rng.normal(0, 1, 1024),
  m = a.slice(":256", ":256").copy(),
  s = rng.normal(0, 1, 16384);
function measure(name, fn) {
  const times = [];
  let checksum = 0;
  for (let i = 0; i < 12; i++) {
    const start = performance.now();
    const output = fn();
    const elapsed = performance.now() - start;
    if (i >= 3) times.push(elapsed);
    checksum += output.item(0);
  }
  if (!Number.isFinite(checksum))
    throw Error(name + " produced an invalid result");
  times.sort((a, b) => a - b);
  console.log(name.padEnd(36), times[4].toFixed(3).padStart(9), "ms");
}
console.log(
  process.version,
  cpus()[0]?.model,
  "— median of 9 runs after 3 warmups",
);
measure("add scalar to 1024 × 1024", () => a.add(2));
measure("broadcast 1024 × 1024 + 1024", () => a.add(b));
measure("sum 1024 × 1024", () => a.sum());
measure("column means 1024 × 1024", () => a.mean(0));
measure("95th percentile 1024 × 1024", () => np.quantile(a, 0.95));
const ordered = np.arange(a.size),
  reversed = ordered.slice("::-1");
measure("95th percentile, sorted", () => np.quantile(ordered, 0.95));
measure("95th percentile, reversed", () => np.quantile(reversed, 0.95));
measure("row quartiles 1024 × 1024", () =>
  np.quantile(a, [0.25, 0.5, 0.75], 1),
);
const repeated = np.broadcast_to(b, a.shape);
measure("95th percentile, repeated rows", () => np.quantile(repeated, 0.95, 0));
measure("column medians 1024 × 1024", () => np.median(a, 0));
const keys = np.arange(65536),
  samples = np.linspace(0, keys.size - 1, a.size),
  queries = a.map((x) => (x + 4) * 8192);
measure("searchsorted, ordered queries", () => np.searchsorted(keys, samples));
measure("searchsorted, random queries", () => np.searchsorted(keys, queries));
measure("interp, ordered queries", () => np.interp(samples, keys, keys));
measure("histogram 1024 × 1024, 256 bins", () => np.histogram(a, 256)[0]);
const edges = np.linspace(-1, 1, 257).map((x) => 4 * x ** 3);
measure("histogram, 256 uneven bins", () => np.histogram(a, edges)[0]);
measure(
  "weighted histogram, transposed",
  () => np.histogram(a.T, 256, [-4, 4], false, a)[0],
);
measure("multiply two 256 × 256 matrices", () => m.matmul(m));
measure("real FFT, 16384 samples", () => np.fft.rfft(s).real);
const numerator = np.complex(a, rng.normal(0, 1, a.shape)),
  divisor = np.complex(rng.normal(0, 1, a.shape), rng.normal(0, 1, a.shape));
measure("complex division, 1024 × 1024", () => numerator.div(divisor).real);
measure("inverse, 64 × 64", () => np.linalg.inv(m.slice(":64", ":64")));
const dense = m.slice(":64", ":64").copy();
const padded = np.zeros([96, 96]);
padded.slice(":", ":8").assign(m.slice(":96", ":8"));
measure("singular values, 64 × 64", () => np.linalg.svdvals(dense));
measure("rank, 96 × 8 padded to 96 × 96", () => np.linalg.matrix_rank(padded));
