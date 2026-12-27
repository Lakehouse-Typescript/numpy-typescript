import {
  NDArray,
  type Input,
  type Scalar,
  asarray,
  zeros,
  broadcast_to,
} from "./array.js";
import {
  type Shape,
  type DTypeLike,
  dims,
  dtypeName,
  dim,
  integer,
  product,
  range,
  axisIndex,
  broadcast_shapes,
  walk,
} from "./layout.js";
export const empty = zeros;
export const full = (shape: Shape, value: Scalar, dtype?: DTypeLike) =>
  zeros(
    shape,
    dtypeName(dtype, typeof value === "boolean" ? "bool" : "float64"),
  ).fill(value);
export const ones = (shape: Shape, dtype?: DTypeLike) => full(shape, 1, dtype);
export function zeros_like(value: Input, dtype?: DTypeLike) {
  const a = asarray(value);
  return zeros(a.shape, dtypeName(dtype, a.dtype));
}
export const empty_like = zeros_like;
export const ones_like = (value: Input, dtype?: DTypeLike) =>
  zeros_like(value, dtype).fill(1);
export const full_like = (value: Input, x: Scalar, dtype?: DTypeLike) =>
  zeros_like(value, dtype).fill(x);
export function arange(
  start: number,
  stop?: number,
  step = 1,
  dtype?: DTypeLike,
) {
  if (stop === undefined) {
    stop = start;
    start = 0;
  }
  if (![start, stop, step].every(Number.isFinite) || !step)
    throw new RangeError("Expected finite bounds and a nonzero step");
  const n = Math.max(0, Math.ceil((stop - start) / step)),
    out = zeros(n, dtype);
  if (out.dtype === "bool" && n > 2)
    throw new RangeError("Boolean ranges have at most two elements");
  if (n) {
    out.set(0, start);
    if (n > 1) out.set(1, start + step);
  }
  const delta = out.data[1] - out.data[0];
  for (let i = 2; i < n; i++) out.data[i] = out.data[0] + i * delta;
  return out;
}
export function linspace(
  start: Input,
  stop: Input,
  num = 50,
  endpoint = true,
  dtype?: DTypeLike,
  axis = 0,
) {
  dim(num);
  const lo = asarray(start),
    hi = asarray(stop),
    s = broadcast_shapes(lo.shape, hi.shape);
  const a = broadcast_to(lo, s),
    b = broadcast_to(hi, s),
    k = axisIndex(axis, s.length + 1),
    shape = s.slice();
  shape.splice(k, 0, num);
  const out = zeros(shape, dtype),
    steps = endpoint ? num - 1 : num;
  const extended = (x: NDArray) => {
    const t = x.strides.slice();
    t.splice(k, 0, 0);
    return t;
  };
  walk(
    shape,
    [extended(a), extended(b)],
    [a.offset, b.offset],
    (i, [p, q], idx) => {
      const x = a.data[p],
        y = b.data[q],
        j = idx[k];
      const step = (y - x) / steps;
      const v =
        j === 0
          ? x
          : j === steps
            ? y
            : !Number.isFinite(step) && Number.isFinite(x) && Number.isFinite(y)
              ? x * (1 - j / steps) + y * (j / steps)
              : x + (step === 0 ? (j / steps) * (y - x) : j * step);
      out.data[i] =
        out.dtype === "bool"
          ? Number(v !== 0)
          : out.dtype.includes("int")
            ? Math.floor(v)
            : v;
    },
  );
  return out;
}
export function logspace(
  start: number,
  stop: number,
  num = 50,
  endpoint = true,
  base = 10,
  dtype?: DTypeLike,
) {
  return linspace(start, stop, num, endpoint).map(
    (x) => base ** x,
    dtypeName(dtype),
  );
}
export function geomspace(
  start: number,
  stop: number,
  num = 50,
  endpoint = true,
  dtype?: DTypeLike,
) {
  if (!start || !stop || Math.sign(start) !== Math.sign(stop))
    throw new RangeError("Real endpoints must have the same nonzero sign");
  const s = Math.sign(start);
  return linspace(
    Math.log(Math.abs(start)),
    Math.log(Math.abs(stop)),
    num,
    endpoint,
  ).map(
    (x, i) =>
      i === 0 ? start : endpoint && i === num - 1 ? stop : s * Math.exp(x),
    dtypeName(dtype),
  );
}
export function eye(n: number, m = n, k = 0, dtype?: DTypeLike) {
  const a = zeros([n, m], dtype);
  integer(k);
  for (let i = Math.max(0, -k); i < Math.min(n, m - k); i++)
    a.data[i * m + i + k] = 1;
  return a;
}
export const identity = (n: number, dtype?: DTypeLike) => eye(n, n, 0, dtype);
export function diagonal(value: Input, offset = 0, axis1 = 0, axis2 = 1) {
  const a = asarray(value),
    i = axisIndex(axis1, a.ndim),
    j = axisIndex(axis2, a.ndim);
  if (i === j) throw new RangeError("Expected two distinct axes");
  integer(offset);
  const u = Math.max(-offset, 0),
    v = Math.max(offset, 0),
    length = Math.max(0, Math.min(a.shape[i] - u, a.shape[j] - v));
  const keep = (_: number, k: number) => k !== i && k !== j;
  const s = [...a.shape.filter(keep), length],
    t = [...a.strides.filter(keep), a.strides[i] + a.strides[j]];
  return new NDArray(
    a.data,
    s,
    a.dtype,
    t,
    product(s) ? a.offset + u * a.strides[i] + v * a.strides[j] : a.offset,
    false,
  );
}
export function diag(value: Input, k = 0) {
  const a = asarray(value);
  integer(k);
  if (a.ndim === 2) return diagonal(a, k);
  if (a.ndim !== 1) throw new RangeError("diag expects a vector or matrix");
  const n = a.size + Math.abs(k),
    out = zeros([n, n], a.dtype);
  for (let i = 0; i < a.size; i++)
    out.data[(i + Math.max(0, -k)) * n + i + Math.max(0, k)] = a.item(i);
  return out;
}
export const diagflat = (value: Input, k = 0) =>
  diag(asarray(value).ravel(), k);
export const trace = (value: Input, offset = 0, axis1 = 0, axis2 = 1) =>
  diagonal(value, offset, axis1, axis2).sum(-1);
function triangle(value: Input, k: number, lower: boolean) {
  const a = asarray(value);
  integer(k);
  if (a.ndim < 1) throw new RangeError("Expected at least a vector");
  const b = a.ndim === 1 ? broadcast_to(a, [a.size, a.size]) : a;
  const m = b.shape.at(-1)!,
    n = b.shape.at(-2)!;
  return b.map((x, i) => {
    const d = (i % m) - (Math.floor(i / m) % n);
    return (lower ? d <= k : d >= k) ? x : 0;
  }, a.dtype);
}
export const tril = (a: Input, k = 0) => triangle(a, k, true),
  triu = (a: Input, k = 0) => triangle(a, k, false);
export const tri = (n: number, m = n, k = 0, dtype?: DTypeLike) =>
  tril(ones([n, m], dtype), k);
export function meshgrid(
  inputs: readonly Input[],
  {
    indexing = "xy",
    sparse = false,
    copy = true,
  }: { indexing?: "xy" | "ij"; sparse?: boolean; copy?: boolean } = {},
) {
  if (indexing !== "xy" && indexing !== "ij")
    throw new RangeError("Expected xy or ij indexing");
  const arrays = inputs.map((v) => asarray(v).ravel()),
    shape = arrays.map((a) => a.size);
  const swap = shape.length > 1 && indexing === "xy";
  if (swap) [shape[0], shape[1]] = [shape[1], shape[0]];
  return arrays.map((a, i) => {
    const s = shape.map(() => 1);
    s[swap && i < 2 ? 1 - i : i] = a.size;
    const view = sparse ? a.reshape(s) : broadcast_to(a.reshape(s), shape);
    return copy ? view.copy() : view;
  });
}
export function indices(shape: Shape, dtype: DTypeLike = "int32") {
  const s = dims(shape),
    out = zeros([s.length, ...s], dtype);
  for (const i of range(s.length)) {
    const v = s.map(() => 1);
    v[i] = s[i];
    out.slice(i).assign(arange(s[i]).reshape(v));
  }
  return out;
}
export function fromiter(values: Iterable<Scalar>, dtype?: DTypeLike) {
  return asarray(Array.from(values), dtype);
}
export function fromfunction(
  fn: (...ix: number[]) => Scalar,
  shape: Shape,
  dtype?: DTypeLike,
) {
  const out = zeros(shape, dtype);
  walk(out.shape, [], [], (_i, _, ix) => out.set(ix, fn(...ix)));
  return out;
}
export function frombuffer(
  buffer: ArrayBuffer,
  dtype: DTypeLike = "float64",
  count = -1,
  offset = 0,
) {
  const dt = dtypeName(dtype),
    sample = zeros(0, dt).data,
    ctor = sample.constructor as new (
      buffer: ArrayBuffer,
      offset: number,
      n: number,
    ) => typeof sample;
  const width = sample.BYTES_PER_ELEMENT;
  dim(offset);
  integer(count);
  if (count < -1 || offset > buffer.byteLength || offset % width)
    throw new RangeError("Invalid buffer bounds or alignment");
  const n = count === -1 ? (buffer.byteLength - offset) / width : count;
  return new NDArray(new ctor(buffer, offset, dim(n)), n, dt);
}
