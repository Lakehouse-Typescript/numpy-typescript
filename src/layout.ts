export type Shape = number | readonly number[];
export type Axis = number | readonly number[] | null;
export type TypedArray =
  | Float64Array
  | Float32Array
  | Int32Array
  | Uint32Array
  | Int16Array
  | Uint16Array
  | Int8Array
  | Uint8Array;
export const storage = {
  float64: Float64Array,
  float32: Float32Array,
  int32: Int32Array,
  uint32: Uint32Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int8: Int8Array,
  uint8: Uint8Array,
  bool: Uint8Array,
};
export type DType = keyof typeof storage;
export type DTypeLike = DType | { dtype?: DType };
export const float64 = "float64",
  float32 = "float32",
  int32 = "int32",
  uint32 = "uint32",
  int16 = "int16",
  uint16 = "uint16",
  int8 = "int8",
  uint8 = "uint8",
  bool = "bool";
export function dtypeOf(data: TypedArray): DType {
  for (const [dtype, ctor] of Object.entries(storage))
    if (data instanceof ctor) return dtype as DType;
  throw new TypeError("Expected a typed array of real numbers");
}
export function dtypeName(
  arg: DTypeLike | undefined,
  fallback: DType = "float64",
): DType {
  const dt =
    typeof arg === "object" ? (arg?.dtype ?? fallback) : (arg ?? fallback);
  if (!Object.hasOwn(storage, dt)) throw new TypeError("Unknown dtype " + dt);
  return dt;
}
export function allocate(dtype: DType, n: number) {
  return new storage[dtypeName(dtype)](n);
}
export function itemsize(dtype: DType) {
  return storage[dtypeName(dtype)].BYTES_PER_ELEMENT;
}
export function iinfo(dtype: DType) {
  if (!/^(u?int)(8|16|32)$/.test(dtype))
    throw new TypeError("Expected an integer dtype");
  const bits = itemsize(dtype) * 8,
    signed = dtype.startsWith("int"),
    limit = 2 ** (bits - Number(signed));
  return { bits, min: signed ? -limit : 0, max: limit - 1 };
}
export function finfo(dtype: DType) {
  if (dtype === "float32")
    return {
      bits: 32,
      eps: 2 ** -23,
      min: -3.4028234663852886e38,
      max: 3.4028234663852886e38,
      tiny: 2 ** -126,
      smallest_subnormal: 2 ** -149,
    };
  if (dtype !== "float64")
    throw new TypeError("Expected a floating-point dtype");
  return {
    bits: 64,
    eps: Number.EPSILON,
    min: -Number.MAX_VALUE,
    max: Number.MAX_VALUE,
    tiny: 2 ** -1022,
    smallest_subnormal: Number.MIN_VALUE,
  };
}
export function promote_types(a: DType, b: DType): DType {
  dtypeName(a);
  dtypeName(b);
  if (a === b || b === "bool") return a;
  if (a === "bool") return b;
  if (a === "float64" || b === "float64") return "float64";
  if (a === "float32" || b === "float32")
    return itemsize(a === "float32" ? b : a) > 2 ? "float64" : "float32";
  const signed = a.startsWith("i") ? a : b,
    unsigned = a.startsWith("u") ? a : b;
  if (a[0] === b[0]) return itemsize(a) > itemsize(b) ? a : b;
  if (itemsize(signed) > itemsize(unsigned)) return signed;
  return itemsize(unsigned) === 1
    ? "int16"
    : itemsize(unsigned) === 2
      ? "int32"
      : "float64";
}
export function integer(v: number, label = "index") {
  if (!Number.isSafeInteger(v))
    throw new RangeError(label + " must be a safe integer");
  return v;
}
export function dim(v: number) {
  if (integer(v, "dimension") < 0)
    throw new RangeError("Dimensions must be nonnegative");
  return v;
}
export function dims(s: Shape): number[] {
  if (typeof s === "number") return [dim(s)];
  if (!Array.isArray(s)) throw new TypeError("Expected a shape");
  if (s.length > 64) throw new RangeError("Maximum rank is 64");
  return Array.from(s, dim);
}
export function product(s: readonly number[]) {
  let n = 1;
  for (const d of s) n = integer(n * d, "array size");
  return n;
}
export function cStrides(s: readonly number[]) {
  const strides = new Array<number>(s.length);
  let step = 1;
  for (let i = s.length - 1; i >= 0; i--) {
    strides[i] = step;
    step = integer(step * s[i], "stride");
  }
  return strides;
}
export function same(a: readonly number[], b: readonly number[]) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
export function range(n: number) {
  return Array.from({ length: dim(n) }, (_, i) => i);
}
export function axisIndex(axis: number, rank: number) {
  integer(axis, "axis");
  if (axis < -rank || axis >= rank)
    throw new RangeError("Axis " + axis + " is out of bounds for rank " + rank);
  return axis < 0 ? rank + axis : axis;
}
export function axesOf(axis: Axis, rank: number) {
  if (axis === null) return range(rank);
  const axes = (typeof axis === "number" ? [axis] : Array.from(axis)).map((i) =>
    axisIndex(i, rank),
  );
  if (new Set(axes).size !== axes.length)
    throw new RangeError("Duplicate axis");
  return axes;
}
export function indexAt(i: number, n: number) {
  integer(i);
  if (i < -n || i >= n)
    throw new RangeError(
      "Index " + i + " is out of bounds for axis of size " + n,
    );
  return i < 0 ? n + i : i;
}
export function broadcast_shapes(...shapes: Shape[]): number[] {
  const result: number[] = [];
  for (const shape of shapes) {
    const s = dims(shape);
    while (result.length < s.length) result.unshift(1);
    const pad = result.length - s.length;
    for (let i = 0; i < s.length; i++) {
      if (result[i + pad] === 1) result[i + pad] = s[i];
      else if (s[i] !== 1 && s[i] !== result[i + pad])
        throw new RangeError(
          "Cannot broadcast shapes " +
            shapes.map((x) => "[" + x + "]").join(" and "),
        );
    }
  }
  return result;
}
// Advance all offsets together, including reversed and broadcast (zero-stride) axes.
export function walk(
  shape: readonly number[],
  strides: readonly (readonly number[])[],
  offsets: readonly number[],
  visit: (i: number, p: number[], index: number[]) => void,
) {
  const p = offsets.slice(),
    idx = shape.map(() => 0),
    count = product(shape);
  for (let i = 0; i < count; i++) {
    visit(i, p, idx);
    for (let k = shape.length - 1; k >= 0; k--) {
      const wrap = ++idx[k] === shape[k],
        step = wrap ? 1 - shape[k] : 1;
      for (let j = 0; j < p.length; j++) p[j] += step * strides[j][k];
      if (!wrap) break;
      idx[k] = 0;
    }
  }
}
export function unravel(i: number, s: readonly number[]) {
  const idx = new Array<number>(s.length);
  for (let k = s.length - 1; k >= 0; k--) {
    idx[k] = i % s[k];
    i = Math.floor(i / s[k]);
  }
  return idx;
}
export function position(
  idx: readonly number[],
  strides: readonly number[],
  offset = 0,
) {
  for (let k = 0; k < idx.length; k++) offset += idx[k] * strides[k];
  return offset;
}
