import {
  type Axis,
  type DType,
  axesOf,
  axisIndex,
  cStrides,
  integer,
  product,
  range,
  walk,
} from "./layout.js";
import { asarray, zeros, type Input, type NDArray } from "./array.js";
import { subtract } from "./math.js";
import { middle, rankSelector } from "./selection.js";
export interface ReductionOptions {
  axis?: Axis;
  keepdims?: boolean;
  ddof?: number;
}
export type Reduction = Axis | ReductionOptions;
export function settings(arg: Reduction, keepdims = false, ddof = 0) {
  if (arg !== null && typeof arg === "object" && !Array.isArray(arg)) {
    const o = arg as ReductionOptions;
    return {
      axis: o.axis ?? null,
      keepdims: o.keepdims ?? keepdims,
      ddof: o.ddof ?? ddof,
    };
  }
  return { axis: arg as Axis, keepdims, ddof };
}
type Kind =
  | "sum"
  | "prod"
  | "min"
  | "max"
  | "mean"
  | "var"
  | "std"
  | "any"
  | "all"
  | "count"
  | "argmax"
  | "argmin";
function outputType(dt: DType, kind: Kind): DType {
  if (kind === "all" || kind === "any") return "bool";
  if (kind === "argmax" || kind === "argmin")
    return "int32";
  if (kind === "min" || kind === "max") return dt;
  return dt === "float32" ? "float32" : "float64";
}
function reductionPlan(a: NDArray, axes: readonly number[], keep: boolean) {
  const reduced = a.shape.map((_, k) => axes.includes(k));
  const s = a.shape.map((n, k) => (reduced[k] ? 1 : n)),
    strides = cStrides(s).map((step, k) => (reduced[k] ? 0 : step));
  const shape = keep ? s : s.filter((_, k) => !reduced[k]);
  return {
    shape,
    strides,
    outer: s,
    length: product(axes.map((k) => a.shape[k])),
  };
}
// Neumaier compensation keeps small terms when a large partial sum cancels.
function roundoff(s: number, x: number, t: number) {
  return Math.abs(s) >= Math.abs(x) ? s - t + x : x - t + s;
}
function reduce(
  value: Input,
  kind: Kind,
  arg: Reduction,
  keep: boolean,
  skip = false,
  delta = 0,
): NDArray {
  const a = asarray(value),
    { axis, keepdims, ddof } = settings(arg, keep, delta);
  const argOp = kind === "argmin" || kind === "argmax",
    low = kind === "min" || kind === "argmin",
    extreme = low || argOp || kind === "max";
  const axes =
    !a.ndim &&
    (axis === 0 || axis === -1) &&
    !["mean", "var", "std"].includes(kind)
      ? []
      : axesOf(axis, a.ndim);
  const { shape, strides, length } = reductionPlan(a, axes, keepdims);
  if (extreme && !length)
    throw new RangeError("Cannot reduce an empty axis with " + kind);
  if (kind === "count") {
    const out = zeros(shape, length > 0x7fffffff ? "float64" : "int32");
    if (!a.size) return out;
    if (a.isContiguous && out.size === 1) {
      let count = 0;
      for (let i = 0; i < a.size; i++)
        count += Number(a.data[a.offset + i] !== 0);
      out.data[0] = count;
      return out;
    }
    if (a.isContiguous && axes.length === 1) {
      const width = product(a.shape.slice(axes[0] + 1));
      let p = a.offset;
      for (let base = 0; base < out.size; base += width)
        for (let i = 0; i < length; i++)
          for (let j = base; j < base + width; j++)
            out.data[j] += Number(a.data[p++] !== 0);
      return out;
    }
    // A broadcast axis contributes identical copies to the same output
    // only when it is reduced.
    const scan = a.shape.slice();
    let copies = 1;
    for (const k of axes) {
      if (a.strides[k] === 0) {
        copies *= scan[k];
        scan[k] = 1;
      }
    }
    walk(scan, [a.strides, strides], [a.offset, 0], (_, [p, j]) => {
      if (a.data[p] !== 0) out.data[j] += copies;
    });
    return out;
  }
  const out = zeros(shape, outputType(a.dtype, kind));
  const n = out.size,
    counts = new Float64Array(n),
    values = new Float64Array(n);
  if (kind === "prod" || kind === "all") values.fill(1);
  const dispersion = kind === "var" || kind === "std";
  const sumLike = kind === "sum" || kind === "mean" || dispersion;
  const correction = sumLike ? new Float64Array(n) : null;
  function accumulate(j: number, x: number) {
    const s = values[j],
      t = s + x;
    if (Number.isFinite(t)) correction![j] += roundoff(s, x, t);
    values[j] = t;
  }
  function each(fn: (x: number, j: number, i: number, ix: number) => void) {
    if (!a.size) return;
    if (a.isContiguous && n === 1) {
      for (let i = 0; i < a.size; i++) fn(a.data[a.offset + i], 0, i, i);
      return;
    }
    if (a.isContiguous && axes.length === 1) {
      const inner = product(a.shape.slice(axes[0] + 1)),
        outer = product(a.shape.slice(0, axes[0]));
      let i = 0;
      for (let block = 0; block < outer; block++)
        for (let k = 0; k < length; k++) {
          for (let j = 0; j < inner; j++, i++)
            fn(a.data[a.offset + i], block * inner + j, i, k);
        }
      return;
    }
    walk(a.shape, [a.strides, strides], [a.offset, 0], (i, [p, j], idx) =>
      fn(a.data[p], j, i, idx[axes[0]] ?? 0),
    );
  }
  // Keep the partial sum and correction local while reducing a strided line.
  // Short contiguous lines are cheaper to stream through the existing flat loop.
  if (
    sumLike && a.size && axes.length === 1 &&
    (!a.isContiguous || (n > 1 && length >= 8))
  ) {
    const lines = a.shape.slice(),
      step = a.strides[axes[0]],
      data = a.data,
      trackMax = kind !== "sum";
    lines[axes[0]] = 1;
    walk(lines, [a.strides], [a.offset], (j, [p]) => {
      let sum = 0,
        error = 0,
        max = 0,
        count = length;
      for (let k = 0; k < length; k++, p += step) {
        const x = data[p];
        if (skip && Number.isNaN(x)) {
          count--;
          continue;
        }
        const t = sum + x;
        if (Number.isFinite(t)) error += roundoff(sum, x, t);
        sum = t;
        if (trackMax) max = Math.max(max, Math.abs(x));
      }
      counts[j] = count;
      values[j] = sum;
      correction![j] = error;
      out.data[j] = max;
    });
  } else {
    each((x, j, i, ix) => {
      if (skip && Number.isNaN(x)) return;
      const count = counts[j]++;
      if (sumLike) {
        if (kind !== "sum") out.data[j] = Math.max(out.data[j], Math.abs(x));
        accumulate(j, x);
        return;
      }
      if (extreme) {
        if (
          !count ||
          (!Number.isNaN(values[j]) &&
            (Number.isNaN(x) || (low ? x < values[j] : x > values[j])))
        ) {
          values[j] = x;
          if (argOp) out.data[j] = axis === null ? i : ix;
        }
      } else if (kind === "prod") values[j] *= x;
      else if (kind === "all") {
        if (x === 0) values[j] = 0;
      } else if (x !== 0) values[j] = 1;
    });
  }
  if (argOp) {
    if (skip && counts.includes(0)) throw new RangeError("All-NaN slice");
    return out;
  }
  if (correction) for (let j = 0; j < n; j++) values[j] += correction[j];
  if (dispersion || kind === "mean") {
    // Reuse the output buffer for per-slice scales. Retry only the slices
    // whose sum or squared deviations can exceed floating-point range.
    let retry = false;
    for (let j = 0; j < n; j++) {
      const max = out.data[j];
      let scale = 1;
      if (
        max > 0 && Number.isFinite(max) &&
        (!Number.isFinite(values[j]) ||
          (dispersion && (max > 1e140 || max < 1e-140)))
      ) {
        // Powers of two retain the gap between adjacent floating-point values.
        scale = dispersion ? 2 ** Math.min(1023, Math.floor(Math.log2(max))) : max;
      }
      out.data[j] = scale;
      if (scale !== 1) {
        values[j] = correction![j] = 0;
        retry = true;
      }
    }
    if (retry) {
      each((x, j) => {
        if (out.data[j] !== 1 && (!skip || !Number.isNaN(x)))
          accumulate(j, x / out.data[j]);
      });
      for (let j = 0; j < n; j++)
        if (out.data[j] !== 1) values[j] += correction![j];
    }
  }
  if (dispersion) {
    if (!Number.isFinite(ddof)) throw new RangeError("Expected a finite ddof");
    const means = values.map((x, i) => x / counts[i]),
      residual = new Float64Array(n);
    values.fill(0);
    correction!.fill(0);
    each((x, j) => {
      if (skip && Number.isNaN(x)) return;
      const d = x / out.data[j] - means[j];
      residual[j] += d;
      accumulate(j, d * d);
    });
    // NumPy uses ordinary variance for integer and boolean inputs.
    const nanAware = skip && (a.dtype === "float32" || a.dtype === "float64");
    for (let j = 0; j < n; j++) {
      if (!counts[j] || (nanAware && counts[j] <= ddof)) {
        // An empty sum of squares is zero when the divisor is positive.
        out.data[j] = ddof < 0 ? 0 : NaN;
        continue;
      }
      // Correct for the gap between the exact mean and its rounded value.
      const sum = values[j] + correction![j] - (residual[j] / counts[j]) * residual[j];
      const v = Math.max(0, sum) / Math.max(0, counts[j] - ddof);
      const scale = out.data[j];
      out.data[j] = kind === "var" ? v * scale * scale : Math.sqrt(v) * scale;
    }
  } else
    for (let j = 0; j < n; j++)
      out.data[j] =
        kind === "mean"
          ? (values[j] / counts[j]) * out.data[j]
          : extreme && !counts[j]
            ? NaN
            : values[j];
  return out;
}
function reducer(kind: Kind, skip = false) {
  return (a: Input, axis: Reduction = null, keepdims = false) =>
    reduce(a, kind, axis, keepdims, skip);
}
function spread(kind: "var" | "std", skip = false) {
  return (a: Input, axis: Reduction = null, ddof = 0, keepdims = false) =>
    reduce(a, kind, axis, keepdims, skip, ddof);
}
function argExtreme(kind: "argmin" | "argmax", skip = false) {
  return (a: Input, axis: number | null = null, keepdims = false) =>
    reduce(a, kind, axis, keepdims, skip);
}
export const sum = reducer("sum"),
  prod = reducer("prod"),
  min = reducer("min"),
  max = reducer("max"),
  amin = min,
  amax = max,
  mean = reducer("mean"),
  all = reducer("all"),
  any = reducer("any"),
  count_nonzero = reducer("count");
export const nansum = reducer("sum", true),
  nanprod = reducer("prod", true),
  nanmin = reducer("min", true),
  nanmax = reducer("max", true),
  nanmean = reducer("mean", true);
export const variance = spread("var"),
  std = spread("std"),
  nanvar = spread("var", true),
  nanstd = spread("std", true);
export { variance as var };
export const argmax = argExtreme("argmax"),
  argmin = argExtreme("argmin"),
  nanargmax = argExtreme("argmax", true),
  nanargmin = argExtreme("argmin", true);
export function ptp(a: Input, axis: Reduction = null, keepdims = false) {
  return subtract(max(a, axis, keepdims), min(a, axis, keepdims));
}
function cumulative(mul: boolean, skip: boolean) {
  return (value: Input, axis: number | null = null) => {
    const a = axis === null ? asarray(value).ravel() : asarray(value),
      k = axisIndex(axis ?? 0, a.ndim),
      out = zeros(a.shape, outputType(a.dtype, "sum")),
      step = out.strides[k];
    walk(a.shape, [a.strides], [a.offset], (i, [p], ix) => {
      const x = a.data[p],
        prev = ix[k] ? out.data[i - step] : Number(mul);
      out.data[i] = skip && Number.isNaN(x) ? prev : mul ? prev * x : prev + x;
    });
    return out;
  };
}
export const cumsum = cumulative(false, false),
  cumprod = cumulative(true, false),
  nancumsum = cumulative(false, true),
  nancumprod = cumulative(true, true);

function interpolate(left: number, right: number, w: number) {
  if (!w) {
    return left;
  }
  const span = right - left;
  if (
    !Number.isFinite(span) &&
    Number.isFinite(left) &&
    Number.isFinite(right)
  ) {
    return left * (1 - w) + right * w;
  }
  return w < 0.5 ? left + span * w : right - span * (1 - w);
}

function quantiles(
  value: Input,
  q: Input,
  axis: Reduction,
  keep: boolean,
  skip: boolean,
  medianOnly = false,
) {
  const a = asarray(value),
    qs = asarray(q),
    { axis: ax, keepdims } = settings(axis, keep),
    axes = axesOf(ax, a.ndim).sort((x, y) => x - y);
  const levels = qs.toTypedArray();
  for (const v of levels) {
    if (!(v >= 0 && v <= 1)) {
      throw new RangeError("Quantiles must be between 0 and 1");
    }
  }
  const { shape, outer, length } = reductionPlan(a, axes, keepdims);
  if (!skip && !length) {
    throw new RangeError("Quantile of empty data");
  }
  const out = zeros([...qs.shape, ...shape]);
  if (!out.size || !length) {
    return out.fill(NaN);
  }

  const groups = product(shape);
  // A broadcast slice can be larger than any typed array. Read its one
  // physical value once, retaining the rank fraction for infinities and -0.
  if (axes.every((k) => a.shape[k] === 1 || a.strides[k] === 0)) {
    walk(outer, [a.strides], [a.offset], (i, [p]) => {
      const x = a.data[p];
      for (let j = 0; j < levels.length; j++) {
        const t = (length - 1) * levels[j];
        out.data[j * groups + i] = medianOnly
          ? x
          : interpolate(x, x, t - Math.floor(t));
      }
    });
    return out;
  }

  // Visit one output position at a time. Only its reduced dimensions need
  // scratch storage, even when the input is a reversed or broadcast view.
  const group = new Float64Array(length),
    select = medianOnly ? null : rankSelector(levels, length);
  const inner = axes.map((k) => a.shape[k]),
    strides = axes.map((k) => a.strides[k]),
    width = inner.pop() ?? 1,
    step = strides.pop() ?? 0;
  let count = 0,
    negativeZero = false;
  function collect(p: number, n: number, stride: number) {
    for (let i = 0; i < n; i++, p += stride) {
      const x = a.data[p];
      if (Number.isNaN(x)) {
        if (!skip) {
          count = -1;
          return;
        }
        continue;
      }
      if (Object.is(x, -0)) {
        negativeZero = true;
      }
      group[count++] = x;
    }
  }
  walk(outer, [a.strides], [a.offset], (i, [p]) => {
    count = 0;
    negativeZero = false;
    if (a.isContiguous && groups === 1) {
      collect(p, length, 1);
    } else if (!inner.length) {
      collect(p, width, step);
    } else {
      walk(inner, [strides], [p], (_, [start]) => {
        if (count >= 0) {
          collect(start, width, step);
        }
      });
    }
    if (!select) {
      out.data[i] = count > 0 ? middle(group, count) : NaN;
      return;
    }
    if (count > 0) {
      if (negativeZero) {
        // Preserve the original order of +0 and -0 for exact ranks.
        group.subarray(0, count).sort((x, y) => x - y);
      } else {
        select(group, count);
      }
    }
    for (let j = 0; j < levels.length; j++) {
      const t = (count - 1) * levels[j],
        lo = Math.floor(t);
      out.data[j * groups + i] =
        count > 0
          ? interpolate(group[lo], group[Math.ceil(t)], t - lo)
          : NaN;
    }
  });
  return out;
}
export const quantile = (
  a: Input,
  q: Input,
  axis: Reduction = null,
  keepdims = false,
) => quantiles(a, q, axis, keepdims, false);
export const nanquantile = (
  a: Input,
  q: Input,
  axis: Reduction = null,
  keepdims = false,
) => quantiles(a, q, axis, keepdims, true);
export const percentile = (
  a: Input,
  q: Input,
  axis: Reduction = null,
  keepdims = false,
) => quantile(a, asarray(q).div(100), axis, keepdims);
export const nanpercentile = (
  a: Input,
  q: Input,
  axis: Reduction = null,
  keepdims = false,
) => nanquantile(a, asarray(q).div(100), axis, keepdims);
export function median(value: Input, axis: Reduction = null, keepdims = false) {
  const a = asarray(value);
  return a.size
    ? quantiles(a, 0.5, axis, keepdims, false, true)
    : mean(a, axis, keepdims);
}
export const nanmedian = (a: Input, axis: Reduction = null, keepdims = false) =>
  quantiles(a, 0.5, axis, keepdims, true, true);
export function diff(value: Input, n = 1, axis = -1) {
  let a = asarray(value);
  if (integer(n) < 0) throw new RangeError("Order must be nonnegative");
  if (n === 0) return a;
  const k = axisIndex(axis, a.ndim);
  if (n >= a.shape[k] || a.size === 0) {
    const shape = a.shape.slice();
    shape[k] = Math.max(0, shape[k] - n);
    return zeros(shape, a.dtype);
  }
  const before = range(k).map(() => ":");
  for (let i = 0; i < n; i++) {
    const l = a.slice(...before, ":-1"),
      r = a.slice(...before, "1:");
    a = a.dtype === "bool" ? r.ne(l) : subtract(r, l);
  }
  return a;
}
