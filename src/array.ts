import { array2string } from "./format.js";
import {
  type DType,
  type DTypeLike,
  type TypedArray,
  type Shape,
  type Axis,
  allocate,
  axesOf,
  axisIndex,
  broadcast_shapes,
  cStrides,
  dims,
  dtypeName,
  dtypeOf,
  indexAt,
  iinfo,
  integer,
  product,
  range,
  same,
  walk,
} from "./layout.js";
import {
  type Index,
  type BasicIndex,
  getitem,
  setitem,
  basicView,
  take,
} from "./indexing.js";
import * as ops from "./math.js";
import * as stats from "./reduce.js";
import { dot, matmul } from "./products.js";
import { sort, argsort } from "./order.js";
export type Scalar = number | boolean;
export type Nested = Scalar | TypedArray | readonly Nested[];
export type Input = NDArray | Nested;
export type List = Scalar | List[];

export class NDArray implements Iterable<number> {
  readonly shape: readonly number[];
  /** Strides and offset are measured in elements of data. */
  readonly strides: readonly number[];
  readonly size: number;
  readonly ndim: number;
  readonly isContiguous: boolean;
  constructor(
    readonly data: TypedArray,
    shape: Shape = [data.length],
    readonly dtype: DType = dtypeOf(data),
    strides?: readonly number[],
    readonly offset = 0,
    readonly writable = true,
  ) {
    const actual = dtypeOf(data);
    if (actual !== dtype && !(actual === "uint8" && dtype === "bool"))
      throw new TypeError("Storage does not match dtype " + dtype);
    const s = dims(shape),
      t = strides ? Array.from(strides) : cStrides(s);
    if (t.length !== s.length) throw new RangeError("Strides must match rank");
    this.shape = Object.freeze(s);
    this.strides = Object.freeze(t);
    this.ndim = s.length;
    this.size = product(s);
    let lo = integer(offset, "offset"),
      hi = lo,
      step = 1,
      contiguous = true;
    for (let k = s.length - 1; k >= 0; k--) {
      const extent = integer(t[k], "stride") * Math.max(0, s[k] - 1);
      lo += Math.min(0, extent);
      hi += Math.max(0, extent);
      if (s[k] > 1 && t[k] !== step) contiguous = false;
      step *= s[k];
    }
    if (
      this.size
        ? lo < 0 || hi >= data.length
        : offset < 0 || offset > data.length
    )
      throw new RangeError("Array view exceeds its storage");
    this.isContiguous = !this.size || contiguous;
  }
  get itemsize() {
    return this.data.BYTES_PER_ELEMENT;
  }
  get nbytes() {
    return this.itemsize * this.size;
  }
  get T() {
    return this.transpose();
  }
  get flat() {
    return this.values();
  }
  private address(indices: readonly number[]) {
    if (indices.length !== this.ndim)
      throw new RangeError("Expected " + this.ndim + " indices");
    let p = this.offset;
    for (let k = 0; k < this.ndim; k++)
      p += indexAt(indices[k], this.shape[k]) * this.strides[k];
    return p;
  }
  get(...indices: number[]): number {
    return this.data[this.address(indices)];
  }
  set(indices: readonly number[], value: Scalar): this;
  set(...indicesAndValue: [...number[], Scalar]): this;
  set(...args: (number | boolean | readonly number[])[]): this {
    const value = args.pop();
    if (typeof value !== "number" && typeof value !== "boolean")
      throw new TypeError("Expected a scalar value");
    const idx =
      args.length === 1 && Array.isArray(args[0])
        ? args[0]
        : (args as number[]);
    this.assertWritable();
    this.data[this.address(idx)] = scalarCast(value, this.dtype);
    return this;
  }
  assertWritable() {
    if (!this.writable) throw new TypeError("Array is read-only");
  }
  item(...indices: number[]): number {
    if (!indices.length && this.size !== 1)
      throw new RangeError("item() requires one element or an index");
    if (indices.length > 1) return this.get(...indices);
    let i = indexAt(indices[0] ?? 0, this.size);
    if (this.isContiguous) return this.data[this.offset + i];
    let p = this.offset;
    for (let j = this.ndim - 1; j >= 0; j--) {
      p += (i % this.shape[j]) * this.strides[j];
      i = Math.floor(i / this.shape[j]);
    }
    return this.data[p];
  }
  *values(): IterableIterator<number> {
    if (this.isContiguous) {
      for (let i = 0; i < this.size; i++) yield this.data[this.offset + i];
    } else for (let i = 0; i < this.size; i++) yield this.item(i);
  }
  [Symbol.iterator]() {
    return this.values();
  }
  tolist(): List {
    const build = (axis: number, p: number): List =>
      axis === this.ndim
        ? this.dtype === "bool"
          ? !!this.data[p]
          : this.data[p]
        : Array.from({ length: this.shape[axis] }, (_, i) =>
            build(axis + 1, p + i * this.strides[axis]),
          );
    return build(0, this.offset);
  }
  toArray() {
    return this.tolist();
  }
  toString(): string {
    return array2string(this);
  }
  [Symbol.for("nodejs.util.inspect.custom")](): string {
    return (
      "NDArray(" +
      array2string(this, { separator: ", " }) +
      ", shape=[" +
      this.shape.join(", ") +
      "], dtype=" +
      this.dtype +
      ")"
    );
  }
  toJSON() {
    return this.tolist();
  }
  toTypedArray() {
    const out = allocate(this.dtype, this.size);
    // Buffer.slice aliases storage, so copy into a new standard typed array.
    if (this.isContiguous) {
      out.set(this.data.subarray(this.offset, this.offset + this.size));
      return out;
    }
    // Copy sliced feature matrices directly, including negative and zero strides.
    if (this.ndim <= 2) {
      const { shape, strides, data, offset, ndim } = this;
      const rows = ndim === 2 ? shape[0] : 1;
      const cols = shape[ndim - 1],
        step = strides[ndim - 1];
      let k = 0;
      for (let i = 0; i < rows; i++) {
        let p = offset + i * strides[0];
        for (let j = 0; j < cols; j++, p += step) out[k++] = data[p];
      }
      return out;
    }
    walk(this.shape, [this.strides], [this.offset], (i, [p]) => {
      out[i] = this.data[p];
    });
    return out;
  }
  copy(): NDArray {
    return new NDArray(this.toTypedArray(), this.shape, this.dtype);
  }
  astype(dtype: DType, copy = true) {
    dtypeName(dtype);
    if (dtype === this.dtype) return copy ? this.copy() : this;
    return this.map((x) => x, dtype);
  }
  map(fn: (v: number, i: number) => Scalar, dtype: DType = "float64"): NDArray {
    const out = zeros(this.shape, dtype);
    if (this.isContiguous)
      for (let i = 0; i < this.size; i++)
        out.data[i] = cast(fn(this.data[this.offset + i], i), dtype);
    else
      walk(this.shape, [this.strides], [this.offset], (i, [p]) => {
        out.data[i] = cast(fn(this.data[p], i), dtype);
      });
    return out;
  }
  assign(value: Input): this {
    copyto(this, value);
    return this;
  }
  fill(value: Scalar): this {
    this.assertWritable();
    const x = scalarCast(value, this.dtype);
    if (this.isContiguous)
      this.data.fill(x, this.offset, this.offset + this.size);
    else
      walk(this.shape, [this.strides], [this.offset], (_, [p]) => {
        this.data[p] = x;
      });
    return this;
  }
  slice(...indices: BasicIndex[]): NDArray {
    return basicView(this, indices);
  }
  index(...indices: Index[]): NDArray {
    return getitem(this, ...indices);
  }
  setAt(indices: readonly Index[], value: Input): this {
    setitem(this, indices, value);
    return this;
  }
  take(indices: Input, axis: number | null = null) {
    return take(this, indices, axis);
  }
  reshape(shape: Shape, ...rest: number[]): NDArray {
    if (typeof shape !== "number" && rest.length)
      throw new TypeError("Pass one shape or separate dimensions");
    const s = typeof shape === "number" ? [shape, ...rest] : Array.from(shape);
    const infer = s.indexOf(-1);
    if (infer >= 0) {
      s[infer] = 1;
      const n = product(dims(s));
      if (!n || this.size % n) throw new RangeError("Cannot infer shape");
      s[infer] = this.size / n;
    }
    if (product(dims(s)) !== this.size)
      throw new RangeError(
        "Cannot reshape " + this.size + " elements into [" + s + "]",
      );
    const t = reshapeStrides(this, s);
    return t
      ? new NDArray(this.data, s, this.dtype, t, this.offset, this.writable)
      : new NDArray(this.toTypedArray(), s, this.dtype);
  }
  ravel(): NDArray {
    return this.isContiguous ? this.reshape(-1) : this.flatten();
  }
  flatten(): NDArray {
    return new NDArray(this.toTypedArray(), [this.size], this.dtype);
  }
  transpose(axes?: readonly number[]): NDArray {
    const order = axes ? axesOf(axes, this.ndim) : range(this.ndim).reverse();
    if (order.length !== this.ndim)
      throw new RangeError("Expected a permutation of the axes");
    return new NDArray(
      this.data,
      order.map((i) => this.shape[i]),
      this.dtype,
      order.map((i) => this.strides[i]),
      this.offset,
      this.writable,
    );
  }
  swapaxes(a: number, b: number) {
    const order = range(this.ndim),
      i = axisIndex(a, this.ndim),
      j = axisIndex(b, this.ndim);
    [order[i], order[j]] = [j, i];
    return this.transpose(order);
  }
  squeeze(axis: Axis = null): NDArray {
    const remove =
      axis === null
        ? range(this.ndim).filter((i) => this.shape[i] === 1)
        : axesOf(axis, this.ndim);
    if (remove.some((i) => this.shape[i] !== 1))
      throw new RangeError("Squeezed axes must have size one");
    const keep = (_: number, i: number) => !remove.includes(i);
    return new NDArray(
      this.data,
      this.shape.filter(keep),
      this.dtype,
      this.strides.filter(keep),
      this.offset,
      this.writable,
    );
  }
  add(b: Input): NDArray {
    return ops.add(this, b);
  }
  sub(b: Input): NDArray {
    return ops.subtract(this, b);
  }
  mul(b: Input): NDArray {
    return ops.multiply(this, b);
  }
  div(b: Input): NDArray {
    return ops.divide(this, b);
  }
  pow(b: Input): NDArray {
    return ops.power(this, b);
  }
  mod(b: Input): NDArray {
    return ops.remainder(this, b);
  }
  eq(b: Input): NDArray {
    return ops.equal(this, b);
  }
  ne(b: Input): NDArray {
    return ops.not_equal(this, b);
  }
  gt(b: Input): NDArray {
    return ops.greater(this, b);
  }
  ge(b: Input): NDArray {
    return ops.greater_equal(this, b);
  }
  lt(b: Input): NDArray {
    return ops.less(this, b);
  }
  le(b: Input): NDArray {
    return ops.less_equal(this, b);
  }
  clip(lo: Input | null, hi: Input | null): NDArray {
    return ops.clip(this, lo, hi);
  }
  round(decimals = 0): NDArray {
    return ops.round(this, decimals);
  }
  dot(b: Input): NDArray {
    return dot(this, b);
  }
  matmul(b: Input): NDArray {
    return matmul(this, b);
  }
  sort(axis: number | null = -1): NDArray {
    return sort(this, axis);
  }
  argsort(axis: number | null = -1): NDArray {
    return argsort(this, axis);
  }
  sum(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.sum(this, axis, keepdims);
  }
  prod(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.prod(this, axis, keepdims);
  }
  mean(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.mean(this, axis, keepdims);
  }
  var(axis: stats.Reduction = null, ddof = 0, keepdims = false): NDArray {
    return stats.variance(this, axis, ddof, keepdims);
  }
  std(axis: stats.Reduction = null, ddof = 0, keepdims = false): NDArray {
    return stats.std(this, axis, ddof, keepdims);
  }
  min(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.min(this, axis, keepdims);
  }
  max(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.max(this, axis, keepdims);
  }
  all(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.all(this, axis, keepdims);
  }
  any(axis: stats.Reduction = null, keepdims = false): NDArray {
    return stats.any(this, axis, keepdims);
  }
  argmax(axis: number | null = null, keepdims = false): NDArray {
    return stats.argmax(this, axis, keepdims);
  }
  argmin(axis: number | null = null, keepdims = false): NDArray {
    return stats.argmin(this, axis, keepdims);
  }
  cumsum(axis: number | null = null): NDArray {
    return stats.cumsum(this, axis);
  }
  cumprod(axis: number | null = null): NDArray {
    return stats.cumprod(this, axis);
  }
}

// A reshape can split a strided run, but cannot join two runs across a gap.
function reshapeStrides(a: NDArray, s: number[]): number[] | undefined {
  if (a.isContiguous) return cStrides(s);
  const t: number[] = [],
    old = range(a.ndim).filter((k) => a.shape[k] !== 1);
  let j = s.length - 1,
    step = 1;
  for (let i = old.length - 1; i >= 0;) {
    step = a.strides[old[i]];
    let run = a.shape[old[i--]];
    while (i >= 0 && a.strides[old[i]] === run * step) run *= a.shape[old[i--]];
    let width = 1;
    while (j >= 0 && width < run) {
      t[j] = step * width;
      width *= s[j--];
    }
    if (width !== run) return;
    step *= width;
  }
  while (j >= 0) t[j--] = step;
  return t;
}
export function cast(v: Scalar, dt: DType) {
  return dt === "bool" ? Number(v !== 0 && v !== false) : Number(v);
}
export function scalarCast(
  v: Scalar,
  dt: DType,
  limits = dt.includes("int") ? iinfo(dt) : undefined,
) {
  if (limits && typeof v === "number") {
    const n = Math.trunc(v);
    if (!Number.isFinite(n) || n < limits.min || n > limits.max)
      throw new RangeError("Scalar out of bounds for " + dt);
  }
  return cast(v, dt);
}
export function zeros(shape: Shape, dtype?: DTypeLike): NDArray {
  const s = dims(shape),
    dt = dtypeName(dtype);
  return new NDArray(allocate(dt, product(s)), s, dt);
}
export function asarray(value: Input, dtype?: DTypeLike): NDArray {
  if (value instanceof NDArray)
    return value.astype(dtypeName(dtype, value.dtype), false);
  if (ArrayBuffer.isView(value)) {
    const storage = new NDArray(value);
    return dtype === undefined
      ? storage
      : storage.astype(dtypeName(dtype, storage.dtype), false);
  }
  const shape: number[] = [],
    values: Scalar[] = [];
  let booleanOnly = true,
    depth: number | undefined;
  function visit(x: Nested, k: number) {
    if (typeof x === "number" || typeof x === "boolean") {
      if (k < shape.length || (depth !== undefined && depth !== k))
        throw new RangeError("Ragged array");
      depth = k;
      values.push(x);
      if (typeof x === "number") booleanOnly = false;
      return;
    }
    if (!Array.isArray(x) && !ArrayBuffer.isView(x))
      throw new TypeError("Expected numbers, booleans or rectangular arrays");
    if (k >= 64) throw new RangeError("Maximum rank is 64");
    if (
      (depth !== undefined && k >= depth) ||
      (shape[k] !== undefined && shape[k] !== x.length)
    )
      throw new RangeError("Ragged array");
    shape[k] = x.length;
    for (let i = 0; i < x.length; i++) visit(x[i], k + 1);
  }
  visit(value, 0);
  const out = zeros(
    shape,
    dtypeName(dtype, booleanOnly && values.length ? "bool" : "float64"),
  );
  const limits = out.dtype.includes("int") ? iinfo(out.dtype) : undefined;
  for (let i = 0; i < values.length; i++)
    out.data[i] = limits
      ? scalarCast(values[i], out.dtype, limits)
      : cast(values[i], out.dtype);
  return out;
}
export function array(value: Input, dtype?: DTypeLike): NDArray {
  const a = asarray(value, dtype);
  return value === a || value === a.data ? a.copy() : a;
}
export function broadcast_to(value: Input, shape: Shape): NDArray {
  const a = asarray(value),
    s = dims(shape),
    pad = s.length - a.ndim;
  if (pad < 0 || !same(broadcast_shapes(a.shape, s), s))
    throw new RangeError("Cannot broadcast to [" + s + "]");
  return new NDArray(
    a.data,
    s,
    a.dtype,
    s.map((d, k) =>
      k < pad || d !== a.shape[k - pad] ? 0 : a.strides[k - pad],
    ),
    a.offset,
    false,
  );
}
export function broadcast_arrays(...values: Input[]) {
  const a = values.map((v) => asarray(v)),
    shape = broadcast_shapes(...a.map((x) => x.shape));
  return a.map((x) => broadcast_to(x, shape));
}
export function copyto(dst: NDArray, src: Input) {
  dst.assertWritable();
  if (typeof src === "number" || typeof src === "boolean") {
    dst.fill(src);
    return;
  }
  // Check every element of a plain list before the first destination write.
  let a = asarray(
    src,
    Array.isArray(src) && dst.dtype.includes("int") ? dst.dtype : undefined,
  );
  while (a.ndim > dst.ndim && a.shape[0] === 1) a = a.squeeze(0);
  if (a.data.buffer === dst.data.buffer) a = a.copy();
  if (!a.ndim) {
    dst.fill(a.item());
    return;
  }
  const b = broadcast_to(a, dst.shape);
  if (!dst.size) return;
  if (dst.isContiguous && b.isContiguous && dst.dtype === a.dtype) {
    dst.data.set(a.data.subarray(a.offset, a.offset + a.size), dst.offset);
    return;
  }
  walk(
    dst.shape,
    [dst.strides, b.strides],
    [dst.offset, b.offset],
    (_, [p, q]) => {
      dst.data[p] = cast(b.data[q], dst.dtype);
    },
  );
}
export const reshape = (a: Input, shape: Shape) => asarray(a).reshape(shape);
export const ravel = (a: Input) => asarray(a).ravel();
export const transpose = (a: Input, axes?: readonly number[]) =>
  asarray(a).transpose(axes);
export const swapaxes = (a: Input, i: number, j: number) =>
  asarray(a).swapaxes(i, j);
export const squeeze = (a: Input, axis: Axis = null) =>
  asarray(a).squeeze(axis);
export const copy = (a: Input) => array(a);
export const astype = (a: Input, dtype: DType) => asarray(a).astype(dtype);
export const ndim = (a: Input) => asarray(a).ndim;
export const shape = (a: Input) => asarray(a).shape;
export function size(value: Input, axis: number | null = null) {
  const a = asarray(value);
  return axis === null ? a.size : a.shape[axisIndex(axis, a.ndim)];
}
export function ascontiguousarray(value: Input, dtype?: DTypeLike) {
  const a = asarray(value, dtype);
  return !a.ndim ? a.reshape(1) : a.isContiguous ? a : a.copy();
}
