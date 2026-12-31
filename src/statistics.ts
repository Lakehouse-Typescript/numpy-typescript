import {
  type Input,
  type NDArray,
  asarray,
  broadcast_to,
  zeros,
} from "./array.js";
import {
  type Axis,
  type TypedArray,
  axisIndex,
  axesOf,
  dim,
  integer,
  range,
  same,
  walk,
} from "./layout.js";
import { multiply, divide } from "./math.js";
import { linspace } from "./create.js";
import { atleast_2d, concatenate } from "./manipulation.js";
import { insertionIndex } from "./selection.js";
import { diff } from "./reduce.js";
export function average(
  value: Input,
  axis: Axis = null,
  weights: Input | null = null,
  keepdims = false,
) {
  const a = asarray(value);
  if (weights === null) return a.mean(axis, keepdims);
  let w = asarray(weights);
  if (!same(w.shape, a.shape)) {
    const axes = axesOf(axis, a.ndim);
    if (
      axis === null ||
      !same(
        w.shape,
        axes.map((k) => a.shape[k]),
      )
    )
      throw new RangeError("Weights must match the array or the selected axes");
    const order = range(axes.length).sort((i, j) => axes[i] - axes[j]);
    w = broadcast_to(
      w
        .transpose(order)
        .reshape(a.shape.map((n, k) => (axes.includes(k) ? n : 1))),
      a.shape,
    );
  }
  w = w.astype("float64", false);
  const total = w.sum(axis, keepdims);
  if (total.data.includes(0)) throw new RangeError("Weights sum to zero");
  return divide(multiply(a, w).sum(axis, keepdims), total);
}
function centeredProducts(x: Input, y: Input | null, rowvar: boolean) {
  function rows(value: Input) {
    const input = asarray(value);
    const a = atleast_2d(input).astype("float64", false);
    if (a.ndim !== 2) throw new RangeError("Expected a vector or matrix");
    return !rowvar && input.ndim === 2 ? a.T : a;
  }
  const a = y === null ? rows(x).copy() : concatenate([rows(x), rows(y)]);
  const [m, n] = a.shape, scales = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const start = i * n, end = start + n;
    let low = Infinity, high = -Infinity;
    for (let k = start; k < end; k++) {
      low = Math.min(low, a.data[k]);
      high = Math.max(high, a.data[k]);
    }
    // Scale by an exact power of two before forming products. Shift same-sign
    // samples toward zero so their mean retains differences smaller than one ulp.
    const max = Math.max(-low, high);
    const scale = max > 0 && Number.isFinite(max)
      ? 2 ** Math.min(1023, Math.floor(Math.log2(max))) : 1;
    scales[i] = scale;
    const origin = (low > 0 ? low : high < 0 ? high : 0) / scale;
    for (let k = start; k < end; k++) a.data[k] = a.data[k] / scale - origin;
  }
  const means = a.mean(1).data;
  for (let i = 0; i < m; i++)
    for (let k = i * n; k < (i + 1) * n; k++) a.data[k] -= means[i];
  return { products: a.matmul(a.T), scales, n };
}
export function cov(x: Input, y: Input | null = null, rowvar = true, ddof = 1) {
  const { products, scales, n } = centeredProducts(x, y, rowvar);
  const divisor = Math.max(n - integer(ddof, "ddof"), 0), m = scales.length;
  for (let i = 0; i < m; i++)
    for (let j = i; j < m; j++) {
      const value = products.data[i * m + j] / divisor;
      const lo = Math.min(scales[i], scales[j]), hi = Math.max(scales[i], scales[j]);
      // Pair opposite exponents first to keep a representable covariance finite.
      products.data[i * m + j] = products.data[j * m + i] =
        lo < 1 && hi > 1 ? value * (lo * hi) : value * hi * lo;
    }
  return products.squeeze();
}
export function corrcoef(x: Input, y: Input | null = null, rowvar = true) {
  const { products } = centeredProducts(x, y, rowvar);
  const m = products.shape[0], data = products.data;
  // The units and sample divisor cancel. Keep products in their scaled range.
  const diagonal = Float64Array.from({ length: m }, (_, i) => data[i * m + i]);
  for (let i = 0; i < m; i++)
    for (let j = i; j < m; j++) {
      const r = data[i * m + j] / Math.sqrt(diagonal[i] * diagonal[j]);
      data[i * m + j] = data[j * m + i] = Math.max(-1, Math.min(1, r));
    }
  return products.squeeze();
}

// Contiguous arrays form one run. For views, advance the two last-axis
// strides independently and let walk handle the outer dimensions.
function histogramLines(
  a: NDArray,
  w: NDArray | null,
  visit: (
    length: number,
    p: number,
    step: number,
    q: number,
    weightStep: number,
  ) => void,
) {
  if (a.isContiguous && (!w || w.isContiguous)) {
    visit(a.size, a.offset, 1, w?.offset ?? 0, 1);
    return;
  }
  const k = a.ndim - 1,
    length = a.shape[k],
    step = a.strides[k];
  const strides = w ? [a.strides, w.strides] : [a.strides];
  const offsets = w ? [a.offset, w.offset] : [a.offset];
  walk(a.shape.slice(0, k), strides, offsets, (_, [p, q]) =>
    visit(length, p, step, q ?? 0, w?.strides[k] ?? 0),
  );
}

function histogramRange(a: NDArray) {
  if (!a.size) {
    return [0, 1];
  }
  const { data } = a;
  let lo = Infinity,
    hi = -Infinity;
  histogramLines(a, null, (length, p, step) => {
    let min = lo,
      max = hi;
    for (let i = 0; i < length; i++, p += step) {
      min = Math.min(min, data[p]);
      max = Math.max(max, data[p]);
    }
    lo = min;
    hi = max;
  });
  return [lo, hi];
}

export function histogram_bin_edges(
  value: Input,
  bins: Input = 10,
  limits?: readonly [number, number],
) {
  if (typeof bins !== "number") {
    const edges = asarray(bins);
    if (edges.ndim !== 1 || edges.size < 2) {
      throw new RangeError("Expected increasing bin edges");
    }
    const copy = edges.copy();
    for (let i = 1; i < copy.size; i++) {
      if (!(copy.data[i] >= copy.data[i - 1])) {
        throw new RangeError("Expected increasing bin edges");
      }
    }
    return copy;
  }
  if (!dim(bins)) {
    throw new RangeError("Expected at least one bin");
  }
  const a = asarray(value);
  let [lo, hi] = limits ?? histogramRange(a);
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) {
    throw new RangeError("Expected a finite ordered range");
  }
  if (lo === hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  const edges = linspace(lo, hi, bins + 1);
  for (let i = 1; i < edges.size; i++) {
    if (!(edges.data[i] > edges.data[i - 1])) {
      throw new RangeError("Too many bins for data range");
    }
  }
  return edges;
}

// Group explicit edges by the same estimate used for samples. Since the
// estimate is monotone, only edges in the sample's group need comparisons.
function histogramOffsets(edges: TypedArray, scale: number, samples: number) {
  const n = edges.length - 1;
  // Only build the index when at least four samples share each bin on average.
  if (
    samples < 4 * n ||
    n > 0xffffffff ||
    !Number.isFinite(scale) ||
    scale <= 0
  ) {
    return;
  }
  const offsets = new Uint32Array(n + 1);
  let j = 1;
  for (let i = 0; i <= n; i++) {
    while (j < n && (edges[j] - edges[0]) * scale < i) {
      j++;
    }
    offsets[i] = j;
  }
  return offsets;
}

// Search only the interior boundaries. The last bin includes the right endpoint.
function searchBin(
  edges: TypedArray,
  x: number,
  guess: number,
  offsets?: Uint32Array,
) {
  let left = 1,
    right = edges.length - 1;
  if (offsets && guess < right) {
    left = offsets[guess];
    right = offsets[guess + 1];
  }
  while (left < right) {
    const mid = Math.floor((left + right) / 2);
    if (edges[mid] <= x) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  return left - 1;
}

function normalizeHistogram(counts: NDArray, edges: TypedArray) {
  const total = counts.sum().item();
  for (let i = 0; i < counts.size; i++) {
    const count = counts.data[i],
      width = edges[i + 1] - edges[i];
    if (width === Infinity) {
      // Halve both endpoints before subtracting opposite finite extremes.
      counts.data[i] = count / total / 2 / (edges[i + 1] / 2 - edges[i] / 2);
    } else {
      const height = count / width;
      // Normalize first if division by the width overflows or underflows.
      counts.data[i] =
        Number.isFinite(height) && height !== 0
          ? height / total
          : count / total / width;
    }
  }
}

export function histogram(
  value: Input,
  bins: Input = 10,
  limits?: readonly [number, number],
  density = false,
  weights: Input | null = null,
) {
  const a = asarray(value),
    edges = histogram_bin_edges(a, bins, limits),
    w = weights === null ? null : asarray(weights);
  if (w && !same(a.shape, w.shape)) {
    throw new RangeError("Weights must match input shape");
  }
  const counts = zeros(edges.size - 1),
    boundaries = edges.data;
  const n = counts.size,
    lo = boundaries[0],
    hi = boundaries[n];
  const scale = n / (hi - lo);
  const offsets =
    typeof bins === "number"
      ? undefined
      : histogramOffsets(boundaries, scale, a.size);
  histogramLines(a, w, (length, p, step, q, weightStep) => {
    for (let i = 0; i < length; i++, p += step, q += weightStep) {
      const x = a.data[p];
      if (!(x >= lo && x <= hi)) {
        continue;
      }
      // Check the actual edges for roundoff, uneven bins and extreme spans.
      const guess = Math.floor((x - lo) * scale);
      const j =
        guess < n && x >= boundaries[guess] && x < boundaries[guess + 1]
          ? guess
          : searchBin(boundaries, x, guess, offsets);
      counts.data[j] += w ? w.data[q] : 1;
    }
  });
  if (density) {
    normalizeHistogram(counts, boundaries);
  }
  return [counts, edges] as const;
}

function fraction(t: number, start: number, end: number) {
  const span = end - start;
  // Halve before subtracting opposite finite extremes.
  return Number.isFinite(span)
    ? (t - start) / span
    : (t / 2 - start / 2) / (end / 2 - start / 2);
}

export function interp(
  value: Input,
  xp: Input,
  fp: Input,
  left?: number,
  right?: number,
) {
  const x = asarray(value),
    u = asarray(xp),
    v = asarray(fp);
  if (!u.size || u.ndim !== 1 || v.ndim !== 1 || u.size !== v.size) {
    throw new RangeError("Expected nonempty vectors of equal length");
  }
  const find = insertionIndex(u, true),
    du = u.strides[0],
    dv = v.strides[0];
  // Consume each position directly, without allocating an index array.
  return x.map((t) => {
    if (Number.isNaN(t)) {
      return NaN;
    }
    const k = find(t);
    if (!k) {
      return left ?? v.data[v.offset];
    }
    const p = u.offset + (k - 1) * du,
      q = v.offset + (k - 1) * dv,
      a = u.data[p];
    if (t === a) {
      return v.data[q];
    }
    if (k === u.size) {
      return right ?? v.data[q];
    }
    const b = u.data[p + du];
    // Compute the smaller weight directly. Subtracting a rounded weight
    // from one can erase the entire distance to the right endpoint.
    const nearRight = b - t < t - a;
    const w = nearRight ? fraction(t, b, a) : fraction(t, a, b);
    return nearRight
      ? v.data[q] * w + v.data[q + dv] * (1 - w)
      : v.data[q] * (1 - w) + v.data[q + dv] * w;
  });
}
export function trapezoid(
  value: Input,
  x: Input | null = null,
  dx = 1,
  axis = -1,
) {
  const a = asarray(value),
    k = axisIndex(axis, a.ndim),
    before = range(k).map(() => ":");
  let delta: Input = dx;
  if (x !== null) {
    const b = asarray(x);
    if (b.ndim === 1) {
      if (b.size !== a.shape[k])
        throw new RangeError("Coordinates must match axis length");
      delta = diff(b).reshape(
        a.shape.map((n, i) => (i === k ? Math.max(0, n - 1) : 1)),
      );
    } else delta = diff(b, 1, k);
  }
  return a
    .slice(...before, ":-1")
    .add(a.slice(...before, "1:"))
    .mul(delta)
    .div(2)
    .sum(k);
}
export function gradient(
  value: Input,
  spacing: number | readonly number[] = 1,
  axis: Axis = null,
  edge_order: 1 | 2 = 1,
) {
  const a = asarray(value),
    axes = axesOf(axis, a.ndim);
  const steps = typeof spacing === "number" ? axes.map(() => spacing) : spacing;
  if (steps.length !== axes.length || ![1, 2].includes(edge_order))
    throw new RangeError("Invalid spacing or edge order");
  const result = axes.map((k, j) => {
    const out = zeros(a.shape),
      t = a.strides[k],
      n = a.shape[k],
      dx = steps[j];
    if (n <= edge_order)
      throw new RangeError("Axis is too short for this edge order");
    walk(a.shape, [a.strides], [a.offset], (i, [p], idx) => {
      if (idx[k] > 0 && idx[k] < n - 1)
        out.data[i] = (a.data[p + t] - a.data[p - t]) / (2 * dx);
      else {
        const sign = idx[k] === 0 ? 1 : -1;
        out.data[i] =
          (sign *
            (edge_order === 1
              ? a.data[p + sign * t] - a.data[p]
              : (-3 * a.data[p] +
                  4 * a.data[p + sign * t] -
                  a.data[p + 2 * sign * t]) /
                2)) /
          dx;
      }
    });
    return out;
  });
  return result.length === 1 ? result[0] : result;
}
