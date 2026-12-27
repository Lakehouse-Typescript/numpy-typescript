import { type Input, asarray, zeros } from "./array.js";
import { ComplexArray, ascomplex, type ComplexInput } from "./complex.js";
import { type Axis, axesOf, axisIndex, dim, range, walk } from "./layout.js";
import { roll } from "./manipulation.js";
import { arange } from "./create.js";
export type FFTNorm = "backward" | "forward" | "ortho";
function radix2(re: Float64Array, im: Float64Array, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n / 2;
    while (j >= bit) {
      j -= bit;
      bit /= 2;
    }
    j += bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let step = 2; step <= n; step *= 2) {
    const half = step / 2,
      angle = ((inverse ? 2 : -2) * Math.PI) / step;
    for (let k = 0; k < half; k++) {
      const c = Math.cos(k * angle),
        s = Math.sin(k * angle);
      for (let i = k; i < n; i += step) {
        const j = i + half,
          r = re[j] * c - im[j] * s,
          t = re[j] * s + im[j] * c;
        re[j] = re[i] - r;
        im[j] = im[i] - t;
        re[i] += r;
        im[i] += t;
      }
    }
  }
}
// Bluestein turns arbitrary lengths into a convolution. Reuse the chirp across rows.
function transformPlan(n: number) {
  if (Number.isInteger(Math.log2(n)))
    return (re: Float64Array, im: Float64Array) => radix2(re, im);
  const m = 2 ** Math.ceil(Math.log2(2 * n - 1));
  const cr = new Float64Array(n),
    ci = new Float64Array(n),
    br = new Float64Array(m),
    bi = new Float64Array(m);
  for (let j = 0; j < n; j++) {
    const theta = (Math.PI * ((j * j) % (2 * n))) / n;
    cr[j] = br[j] = Math.cos(theta);
    ci[j] = bi[j] = Math.sin(theta);
    if (j) {
      br[m - j] = cr[j];
      bi[m - j] = ci[j];
    }
  }
  radix2(br, bi);
  const ar = new Float64Array(m),
    ai = new Float64Array(m);
  return (re: Float64Array, im: Float64Array) => {
    ar.fill(0);
    ai.fill(0);
    for (let i = 0; i < n; i++) {
      ar[i] = re[i] * cr[i] + im[i] * ci[i];
      ai[i] = im[i] * cr[i] - re[i] * ci[i];
    }
    radix2(ar, ai);
    for (let i = 0; i < m; i++) {
      const r = ar[i] * br[i] - ai[i] * bi[i];
      ai[i] = ar[i] * bi[i] + ai[i] * br[i];
      ar[i] = r;
    }
    radix2(ar, ai, true);
    for (let i = 0; i < n; i++) {
      re[i] = (ar[i] * cr[i] + ai[i] * ci[i]) / m;
      im[i] = (ai[i] * cr[i] - ar[i] * ci[i]) / m;
    }
  };
}
function transform(
  value: ComplexInput,
  length: number | undefined,
  axis: number,
  norm: FFTNorm,
  inverse: boolean,
  real: boolean,
) {
  const a = ascomplex(value),
    k = axisIndex(axis, a.ndim),
    width = a.shape[k];
  const n = dim(length ?? (real && inverse ? 2 * (width - 1) : width));
  if (!n) throw new RangeError("FFT length must be positive");
  if (!["backward", "forward", "ortho"].includes(norm))
    throw new RangeError("Unknown FFT normalization");
  const scale =
    norm === "ortho"
      ? 1 / Math.sqrt(n)
      : inverse === (norm === "backward")
        ? 1 / n
        : 1;
  const shape = a.shape.slice(),
    half = Math.floor(n / 2) + 1;
  shape[k] = real && !inverse ? half : n;
  const out = new ComplexArray(zeros(shape));
  if (!out.size) return out;
  const plan = transformPlan(n),
    re = new Float64Array(n),
    im = new Float64Array(n);
  const lines = shape.slice();
  lines[k] = 1;
  const x = a.real,
    y = a.imag,
    z = out.real;
  walk(
    lines,
    [x.strides, y.strides, z.strides],
    [x.offset, y.offset, 0],
    (_, [p, q, r]) => {
      for (let i = 0; i < n; i++) {
        const reflect = real && inverse && i >= half,
          j = reflect ? n - i : i;
        re[i] = j < width ? x.data[p + j * x.strides[k]] : 0;
        im[i] =
          j < width
            ? (inverse ? -1 : 1) *
              (reflect ? -1 : 1) *
              y.data[q + j * y.strides[k]]
            : 0;
      }
      if (real && inverse) {
        im[0] = 0;
        if (n % 2 === 0) im[n / 2] = 0;
      }
      plan(re, im);
      for (let j = 0; j < shape[k]; j++) {
        const pos = r + j * z.strides[k];
        z.data[pos] = re[j] * scale;
        out.imag.data[pos] = im[j] * scale * (inverse ? -1 : 1);
      }
    },
  );
  return out;
}
export const fft = (
  a: ComplexInput,
  n?: number,
  axis = -1,
  norm: FFTNorm = "backward",
) => transform(a, n, axis, norm, false, false);
export const ifft = (
  a: ComplexInput,
  n?: number,
  axis = -1,
  norm: FFTNorm = "backward",
) => transform(a, n, axis, norm, true, false);
export const rfft = (
  a: Input,
  n?: number,
  axis = -1,
  norm: FFTNorm = "backward",
) => transform(asarray(a), n, axis, norm, false, true);
export const irfft = (
  a: ComplexInput,
  n?: number,
  axis = -1,
  norm: FFTNorm = "backward",
) => transform(a, n, axis, norm, true, true).real;
function multi(
  a: ComplexInput,
  s: readonly number[] | undefined,
  axes: readonly number[] | undefined,
  norm: FFTNorm,
  inverse: boolean,
  real: boolean,
) {
  let result = ascomplex(a);
  const order =
    axes?.map((k) => axisIndex(k, result.ndim)) ??
    range(s?.length ?? result.ndim).map((i) =>
      axisIndex(i - (s?.length ?? result.ndim), result.ndim),
    );
  if (s && s.length !== order.length)
    throw new RangeError("Expected one FFT size per axis");
  if (real && !order.length) throw new RangeError("Real FFT requires an axis");
  const indices = range(order.length);
  if (!inverse) indices.reverse();
  for (const i of indices) {
    const n = s?.[i] === -1 ? undefined : s?.[i];
    result = transform(
      result,
      n,
      order[i],
      norm,
      inverse,
      real && i === order.length - 1,
    );
  }
  return result;
}
export const fftn = (
  a: ComplexInput,
  s?: readonly number[],
  axes?: readonly number[],
  norm: FFTNorm = "backward",
) => multi(a, s, axes, norm, false, false);
export const ifftn = (
  a: ComplexInput,
  s?: readonly number[],
  axes?: readonly number[],
  norm: FFTNorm = "backward",
) => multi(a, s, axes, norm, true, false);
export const rfftn = (
  a: Input,
  s?: readonly number[],
  axes?: readonly number[],
  norm: FFTNorm = "backward",
) => multi(a, s, axes, norm, false, true);
export const irfftn = (
  a: ComplexInput,
  s?: readonly number[],
  axes?: readonly number[],
  norm: FFTNorm = "backward",
) => multi(a, s, axes, norm, true, true).real;
export const fft2 = (
  a: ComplexInput,
  s?: readonly number[],
  axes: readonly number[] = [-2, -1],
  norm: FFTNorm = "backward",
) => fftn(a, s, axes, norm);
export const ifft2 = (
  a: ComplexInput,
  s?: readonly number[],
  axes: readonly number[] = [-2, -1],
  norm: FFTNorm = "backward",
) => ifftn(a, s, axes, norm);
export const rfft2 = (
  a: Input,
  s?: readonly number[],
  axes: readonly number[] = [-2, -1],
  norm: FFTNorm = "backward",
) => rfftn(a, s, axes, norm);
export const irfft2 = (
  a: ComplexInput,
  s?: readonly number[],
  axes: readonly number[] = [-2, -1],
  norm: FFTNorm = "backward",
) => irfftn(a, s, axes, norm);
function frequency(n: number, d: number, real: boolean) {
  if (!dim(n) || d === 0)
    throw new RangeError("Expected positive length and nonzero sample spacing");
  return arange(real ? Math.floor(n / 2) + 1 : n).map(
    (i) => (real || i < Math.ceil(n / 2) ? i : i - n) / (n * d),
  );
}
export const fftfreq = (n: number, d = 1) => frequency(n, d, false);
export const rfftfreq = (n: number, d = 1) => frequency(n, d, true);
function shift(value: ComplexInput, axes: Axis, sign: number) {
  const a = value instanceof ComplexArray ? value : asarray(value),
    order = axesOf(axes, a.ndim);
  const apply = (x: Input) =>
    roll(
      x,
      order.map((i) => sign * Math.floor(a.shape[i] / 2)),
      order,
    );
  return a instanceof ComplexArray
    ? new ComplexArray(apply(a.real), apply(a.imag))
    : apply(a);
}
export function fftshift<T extends ComplexInput>(a: T, axes: Axis = null) {
  return shift(a, axes, 1) as T extends ComplexArray
    ? ComplexArray
    : ReturnType<typeof asarray>;
}
export function ifftshift<T extends ComplexInput>(a: T, axes: Axis = null) {
  return shift(a, axes, -1) as T extends ComplexArray
    ? ComplexArray
    : ReturnType<typeof asarray>;
}
