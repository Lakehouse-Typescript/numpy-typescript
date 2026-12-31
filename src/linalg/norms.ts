import { type NDArray, zeros } from "../array.js";
import { walk } from "../layout.js";

export function norm2(
  x: ArrayLike<number>,
  start = 0,
  step = 1,
  count = Math.ceil((x.length - start) / step),
) {
  let scale = 0,
    ssq = 1;
  for (let i = start; count > 0; i += step, count--) {
    const v = Math.abs(x[i]);
    if (Number.isNaN(v)) {
      return NaN;
    }
    if (v === Infinity) {
      scale = Infinity;
      continue;
    }
    if (v > scale) {
      ssq = 1 + ssq * (scale / v) ** 2;
      scale = v;
    } else if (v > 0) {
      ssq += (v / scale) ** 2;
    }
  }
  return scale * Math.sqrt(ssq);
}

export function frobenius(x: NDArray) {
  return x.isContiguous
    ? norm2(x.data, x.offset, 1, x.size)
    : norm2(x.toTypedArray());
}

function normP(
  data: ArrayLike<number>,
  start: number,
  step: number,
  n: number,
  p: number,
) {
  if (p === 0 || p === 1) {
    let total = 0;
    for (let j = 0, i = start; j < n; j++, i += step) {
      total += p === 0 ? Number(data[i] !== 0) : Math.abs(data[i]);
    }
    return total;
  }
  if (Number.isNaN(p)) {
    return NaN;
  }
  if (!n && !Number.isFinite(p)) {
    throw new RangeError("Cannot reduce an empty axis with an infinite norm");
  }

  // Factor out the largest magnitude for positive orders and the smallest
  // for negative orders. Every term raised to |p| is then in [0, 1].
  let scale = p > 0 ? 0 : Infinity;
  for (let j = 0, i = start; j < n; j++, i += step) {
    const v = Math.abs(data[i]);
    scale = p > 0 ? Math.max(scale, v) : Math.min(scale, v);
  }
  if (!Number.isFinite(p) || !Number.isFinite(scale) || scale === 0) {
    return scale;
  }

  let sum = 0;
  const order = Math.abs(p);
  for (let j = 0, i = start; j < n; j++, i += step) {
    const v = Math.abs(data[i]);
    const ratio = p > 0 ? v / scale : scale / v;
    // A fractional power can bring an underflowing ratio back into range.
    sum +=
      order < 1 && ratio < 2 ** -1022
        ? Math.exp(p * (Math.log(v) - Math.log(scale)))
        : ratio ** order;
  }
  const factor = sum ** (1 / p);
  if (!Number.isFinite(factor) || factor < 2 ** -1022) {
    return Math.exp(Math.log(scale) + Math.log(sum) / p);
  }
  return scale * factor;
}

// The caller moves the selected axis to the end without copying its values.
export function vectorNorm(x: NDArray, p: number) {
  const n = x.shape.at(-1)!,
    step = x.strides.at(-1)!,
    out = zeros(x.shape.slice(0, -1));
  walk(out.shape, [x.strides], [x.offset], (i, [start]) => {
    out.data[i] =
      p === 2
        ? norm2(x.data, start, step, n)
        : normP(x.data, start, step, n, p);
  });
  return out;
}

// A common power of two cancels from both the singular value ratio and
// the product of matrix and inverse norms. Scale each batch member separately.
export function conditionInput(x: NDArray) {
  let max = 0,
    min = Infinity;
  for (const value of x) {
    const magnitude = Math.abs(value);
    max = Math.max(max, magnitude);
    if (magnitude > 0) {
      min = Math.min(min, magnitude);
    }
  }
  if (!max || !Number.isFinite(max) || (min >= 2 ** -512 && max <= 2 ** 512)) {
    return x.astype("float64", false);
  }
  // Center the exponent range so both large entries and reciprocals of
  // small pivots have room. Never shift the largest entry past float64.
  const hi = Math.min(1023, Math.floor(Math.log2(max)));
  const lo = Math.min(1023, Math.floor(Math.log2(min)));
  const scale = 2 ** Math.max(hi - 1023, Math.floor((hi + lo) / 2));
  return x.map((v) => v / scale);
}
