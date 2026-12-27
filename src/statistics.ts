import { type Input, asarray, broadcast_to, zeros } from "./array.js";
import {
  type Axis,
  axisIndex,
  axesOf,
  dim,
  integer,
  range,
  same,
  walk,
} from "./layout.js";
import { multiply, divide, sqrt, clip } from "./math.js";
import { linspace } from "./create.js";
import { atleast_2d, concatenate } from "./manipulation.js";
import { searchsorted } from "./order.js";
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
export function cov(x: Input, y: Input | null = null, rowvar = true, ddof = 1) {
  function rows(value: Input) {
    const a = atleast_2d(value).astype("float64", false);
    if (a.ndim !== 2) throw new RangeError("Expected a vector or matrix");
    return !rowvar && asarray(value).ndim === 2 ? a.T : a;
  }
  const a = y === null ? rows(x) : concatenate([rows(x), rows(y)]);
  const centered = a.sub(a.mean(1, true));
  return centered
    .matmul(centered.T)
    .div(Math.max(a.shape[1] - integer(ddof, "ddof"), 0))
    .squeeze();
}
export function corrcoef(x: Input, y: Input | null = null, rowvar = true) {
  const c = cov(x, y, rowvar);
  if (!c.ndim) return c.div(c);
  const sigma = sqrt(
    c.shape[0] ? range(c.shape[0]).map((i) => c.get(i, i)) : [],
  );
  return clip(c.div(sigma).div(sigma.reshape(-1, 1)), -1, 1);
}
export function histogram_bin_edges(
  value: Input,
  bins: Input = 10,
  limits?: readonly [number, number],
) {
  if (typeof bins !== "number") {
    const edges = asarray(bins);
    if (
      edges.ndim !== 1 ||
      edges.size < 2 ||
      diff(edges.astype("float64", false)).lt(0).any().item()
    )
      throw new RangeError("Expected increasing bin edges");
    return edges.copy();
  }
  if (!dim(bins)) throw new RangeError("Expected at least one bin");
  const a = asarray(value);
  let [lo, hi] = limits ?? (a.size ? [a.min().item(), a.max().item()] : [0, 1]);
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi)
    throw new RangeError("Expected a finite ordered range");
  if (lo === hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  return linspace(lo, hi, bins + 1);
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
  if (w && !same(a.shape, w.shape))
    throw new RangeError("Weights must match input shape");
  const counts = zeros(edges.size - 1),
    ix = searchsorted(edges, a, "right");
  for (let i = 0; i < a.size; i++) {
    const j = a.item(i) === edges.item(-1) ? counts.size - 1 : ix.data[i] - 1;
    if (j >= 0 && j < counts.size) counts.data[j] += w ? w.item(i) : 1;
  }
  return [
    density
      ? counts.div(diff(edges.astype("float64", false))).div(counts.sum())
      : counts,
    edges,
  ] as const;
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
  if (!u.size || u.ndim !== 1 || v.ndim !== 1 || u.size !== v.size)
    throw new RangeError("Expected nonempty vectors of equal length");
  const idx = searchsorted(u, x, "right");
  return x.map((t, i) => {
    if (Number.isNaN(t)) return NaN;
    const k = idx.data[i];
    if (!k) return left ?? v.item(0);
    if (k === u.size)
      return t === u.item(-1) ? v.item(-1) : (right ?? v.item(-1));
    const a = u.item(k - 1),
      b = u.item(k);
    if (t === a) return v.item(k - 1);
    // Halving both differences keeps spans between opposite finite extremes representable.
    const w = Number.isFinite(b - a)
      ? (t - a) / (b - a)
      : (t / 2 - a / 2) / (b / 2 - a / 2);
    return v.item(k - 1) * (1 - w) + v.item(k) * w;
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
