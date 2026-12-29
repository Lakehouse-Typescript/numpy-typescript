import {
  NDArray,
  asarray,
  broadcast_to,
  zeros,
  scalarCast,
  type Input,
} from "./array.js";
import {
  type Shape,
  dims,
  integer,
  indexAt,
  iinfo,
  axisIndex,
  range,
  product,
  same,
  broadcast_shapes,
  position,
  walk,
  unravel,
  cStrides,
} from "./layout.js";
export const newaxis = null,
  ellipsis = "...";
export type Slice = {
  start?: number | null;
  stop?: number | null;
  step?: number | null;
};
export type BasicIndex = number | string | Slice | null | undefined;
export type Index = BasicIndex | Input;
export function slice(
  start?: number | null,
  stop?: number | null,
  step?: number | null,
): Slice {
  return arguments.length === 1 ? { stop: start } : { start, stop, step };
}
function parse(spec: string | Slice | undefined) {
  if (typeof spec === "string") {
    const parts = spec.split(":");
    if (
      parts.length < 2 ||
      parts.length > 3 ||
      parts.some((p) => p !== "" && !/^[+-]?\d+$/.test(p))
    )
      throw new TypeError("Invalid slice " + spec);
    const [start, stop, step] = parts.map((p) =>
      p === "" ? undefined : Number(p),
    );
    return { start, stop, step };
  }
  if (
    spec !== undefined &&
    (typeof spec !== "object" ||
      Array.isArray(spec) ||
      ArrayBuffer.isView(spec) ||
      spec instanceof NDArray)
  )
    throw new TypeError("Expected a slice, integer or new axis");
  return spec ?? {};
}
function interval(n: number, spec: string | Slice | undefined) {
  const { start, stop, step: stride } = parse(spec),
    step = integer(stride ?? 1, "slice step");
  if (!step) throw new RangeError("Slice step must be nonzero");
  const lo = step > 0 ? 0 : -1,
    hi = step > 0 ? n : n - 1;
  const clamp = (p: number) =>
    Math.max(lo, Math.min(hi, integer(p) + (p < 0 ? n : 0)));
  const first = start == null ? (step > 0 ? lo : hi) : clamp(start),
    end = stop == null ? (step > 0 ? hi : lo) : clamp(stop);
  return { first, step, length: Math.max(0, Math.ceil((end - first) / step)) };
}
function expand(indices: readonly BasicIndex[], rank: number) {
  const rest =
    rank - indices.filter((x) => x !== null && x !== ellipsis).length;
  if (rest < 0) throw new RangeError("Too many indices");
  if (indices.indexOf(ellipsis) !== indices.lastIndexOf(ellipsis))
    throw new RangeError("Expected one ellipsis at most");
  const result = indices.slice();
  const at = result.indexOf(ellipsis);
  result.splice(
    at < 0 ? result.length : at,
    at < 0 ? 0 : 1,
    ...Array<undefined>(rest).fill(undefined),
  );
  return result;
}
export function basicView(a: NDArray, indices: readonly BasicIndex[]): NDArray {
  let offset = a.offset,
    k = 0;
  const shape: number[] = [],
    strides: number[] = [];
  for (const x of expand(indices, a.ndim)) {
    if (x === null) {
      shape.push(1);
      strides.push(0);
      continue;
    }
    const d = a.shape[k],
      t = a.strides[k++];
    if (typeof x === "number") offset += indexAt(x, d) * t;
    else {
      const { first, step, length } = interval(d, x);
      shape.push(length);
      strides.push(step * t);
      offset += first * t;
    }
  }
  return new NDArray(
    a.data,
    shape,
    a.dtype,
    strides,
    shape.includes(0) ? a.offset : offset,
    a.writable,
  );
}
function advanced(x: Index): x is Exclude<Input, number> {
  return (
    x instanceof NDArray ||
    Array.isArray(x) ||
    ArrayBuffer.isView(x) ||
    typeof x === "boolean"
  );
}
// Broadcast all advanced indices together. Separated groups put those axes first.
function selection(a: NDArray, indices: readonly Index[]) {
  const expanded: (BasicIndex | NDArray)[] = [];
  const scalarMasks = new Set<NDArray>();
  // Resolve the ellipsis before comparing masks to the axes they consume.
  // A zero-width ellipsis still separates adjacent advanced index groups.
  const selectors = indices.map((x) => (advanced(x) ? asarray(x) : x));
  const at = selectors.indexOf(ellipsis);
  if (at !== selectors.lastIndexOf(ellipsis))
    throw new RangeError("Expected one ellipsis at most");
  let gap = a.ndim;
  for (const x of selectors) {
    if (x === null || x === ellipsis) continue;
    gap -= x instanceof NDArray && x.dtype === "bool" ? x.ndim : 1;
  }
  if (gap < 0) throw new RangeError("Too many indices");
  selectors.splice(
    at < 0 ? selectors.length : at,
    0,
    ...Array<undefined>(gap).fill(undefined),
  );
  let consumed = 0;
  for (const x of selectors) {
    if (!(x instanceof NDArray) || x.dtype !== "bool") {
      expanded.push(x);
      if (x !== ellipsis && x !== null) consumed++;
    } else if (!x.ndim) {
      const mask = zeros(x.item() ? 1 : 0);
      scalarMasks.add(mask);
      expanded.push(mask);
    } else {
      if (!same(a.shape.slice(consumed, consumed + x.ndim), x.shape))
        throw new RangeError("Boolean index shape mismatch");
      expanded.push(...nonzero(x));
      consumed += x.ndim;
    }
  }
  const batch = broadcast_shapes(
    ...expanded
      .filter((x): x is NDArray => x instanceof NDArray)
      .map((x) => x.shape),
  );
  const shape: number[] = [],
    strides: number[] = [],
    gather: { idx: NDArray; step: number; size: number }[] = [];
  let k = 0,
    offset = a.offset,
    where = -1,
    separated = false,
    breakSeen = false;
  for (const x of expanded) {
    if (x instanceof NDArray || typeof x === "number") {
      if (where < 0) where = shape.length;
      if (breakSeen) separated = true;
      if (x instanceof NDArray && scalarMasks.has(x)) continue;
      const d = a.shape[k],
        t = a.strides[k++];
      if (typeof x === "number") offset += indexAt(x, d) * t;
      else gather.push({ idx: broadcast_to(x, batch), step: t, size: d });
    } else {
      if (where >= 0) breakSeen = true;
      if (x === ellipsis) continue;
      if (x === null) {
        shape.push(1);
        strides.push(0);
        continue;
      }
      const { first, step, length } = interval(a.shape[k], x);
      offset += first * a.strides[k];
      shape.push(length);
      strides.push(step * a.strides[k++]);
    }
  }
  if (separated) where = 0;
  shape.splice(where, 0, ...batch);
  strides.splice(where, 0, ...batch.map(() => 0));
  const offsets = new Float64Array(product(shape));
  walk(shape, [strides], [offset], (i, [p], coords) => {
    const ix = coords.slice(where, where + batch.length);
    for (const { idx, step, size } of gather)
      p +=
        indexAt(idx.data[position(ix, idx.strides, idx.offset)], size) * step;
    offsets[i] = p;
  });
  return { shape, offsets };
}
export function getitem(value: Input, ...indices: Index[]): NDArray {
  const a = asarray(value);
  if (!indices.some(advanced)) return basicView(a, indices as BasicIndex[]);
  const { shape, offsets } = selection(a, indices),
    out = zeros(shape, a.dtype);
  for (let i = 0; i < out.size; i++) out.data[i] = a.data[offsets[i]];
  return out;
}
export function setitem(a: NDArray, indices: readonly Index[], value: Input) {
  a.assertWritable();
  if (!indices.some(advanced)) {
    basicView(a, indices as BasicIndex[]).assign(value);
    return;
  }
  const { shape, offsets } = selection(a, indices),
    src = zeros(shape, a.dtype).assign(value);
  for (let i = 0; i < src.size; i++) a.data[offsets[i]] = src.data[i];
}
export function take(
  value: Input,
  indices: Input,
  axis: number | null = null,
): NDArray {
  const a = axis === null ? asarray(value).ravel() : asarray(value);
  const k = axisIndex(axis ?? 0, a.ndim);
  const ix = asarray(indices);
  return getitem(
    a,
    ...range(k).map(() => ":"),
    ix.dtype === "bool" ? ix.astype("int32") : ix,
  );
}
export function take_along_axis(
  value: Input,
  indices: Input,
  axis: number | null = -1,
) {
  const a = axis === null ? asarray(value).ravel() : asarray(value),
    ix = asarray(indices),
    k = axisIndex(axis ?? 0, a.ndim);
  if (ix.ndim !== a.ndim) throw new RangeError("Indices must match array rank");
  const shape = broadcast_shapes(
    a.shape.map((n, i) => (i === k ? 1 : n)),
    ix.shape,
  );
  const source = broadcast_to(
      a,
      shape.map((n, i) => (i === k ? a.shape[i] : n)),
    ),
    idx = broadcast_to(ix, shape);
  const out = zeros(shape, a.dtype);
  walk(
    shape,
    [source.strides, idx.strides],
    [source.offset, idx.offset],
    (i, [p, q], coord) => {
      out.data[i] =
        a.data[
          p + (indexAt(idx.data[q], a.shape[k]) - coord[k]) * source.strides[k]
        ];
    },
  );
  return out;
}
export function put(a: NDArray, indices: Input, values: Input) {
  a.assertWritable();
  // Both operands can alias the destination. Resolve values and addresses
  // before writing so a later invalid element leaves every view intact.
  const limits = a.dtype.includes("int") ? iinfo(a.dtype) : undefined;
  const src = Array.from(asarray(values), (v) =>
      scalarCast(v, a.dtype, limits),
    ),
    idx = Array.from(asarray(indices), (v) => {
      const i = indexAt(v, a.size);
      return a.isContiguous
        ? a.offset + i
        : position(unravel(i, a.shape), a.strides, a.offset);
    });
  if (!src.length) return;
  for (let i = 0; i < idx.length; i++) a.data[idx[i]] = src[i % src.length];
}
export function flatnonzero(value: Input) {
  const a = asarray(value),
    out: number[] = [];
  for (let i = 0; i < a.size; i++) if (a.item(i) !== 0) out.push(i);
  return asarray(out, "int32");
}
export function nonzero(value: Input) {
  const a = asarray(value);
  if (!a.ndim) throw new RangeError("nonzero expects at least one dimension");
  const flat = flatnonzero(a);
  return unravel_index(flat, a.shape);
}
export function argwhere(value: Input) {
  const a = asarray(value),
    indices = flatnonzero(a),
    out = zeros([indices.size, a.ndim], "int32");
  for (let i = 0; i < indices.size; i++)
    out.data.set(unravel(indices.data[i], a.shape), i * a.ndim);
  return out;
}
export function extract(condition: Input, value: Input) {
  return take(value, flatnonzero(condition));
}
export function compress(
  condition: Input,
  value: Input,
  axis: number | null = null,
) {
  if (asarray(condition).ndim !== 1)
    throw new RangeError("Expected a vector condition");
  return take(value, flatnonzero(condition), axis);
}
export function unravel_index(indices: Input, shape: Shape) {
  const idx = asarray(indices),
    s = dims(shape),
    n = product(s),
    out = s.map(() => zeros(idx.shape, "int32"));
  for (let i = 0; i < idx.size; i++) {
    const p = integer(idx.item(i));
    if (p < 0 || p >= n) throw new RangeError("Flat index out of bounds");
    const coords = unravel(p, s);
    out.forEach((a, k) => {
      a.data[i] = coords[k];
    });
  }
  return out;
}
export function ravel_multi_index(indices: readonly Input[], shape: Shape) {
  const s = dims(shape),
    strides = cStrides(s);
  if (indices.length !== s.length)
    throw new RangeError("Expected one index per axis");
  const arrays = indices.map((v) => asarray(v)),
    out = zeros(broadcast_shapes(...arrays.map((a) => a.shape)));
  arrays.forEach((a, k) => {
    const view = broadcast_to(a, out.shape);
    for (let i = 0; i < out.size; i++) {
      const p = integer(view.item(i));
      if (p < 0 || p >= s[k]) throw new RangeError("Coordinate out of bounds");
      out.data[i] += p * strides[k];
    }
  });
  return out;
}
export function place(a: NDArray, mask: Input, values: Input) {
  const condition = asarray(mask);
  if (condition.size !== a.size) throw new RangeError("Mask size mismatch");
  const src = asarray(values);
  const idx = flatnonzero(condition);
  if (!src.size && idx.size)
    throw new RangeError("Expected at least one value");
  put(a, idx, src);
}
export function* ndindex(shape: Shape, ...rest: number[]) {
  const s = dims(typeof shape === "number" ? [shape, ...rest] : shape),
    n = product(s);
  for (let i = 0; i < n; i++) yield unravel(i, s);
}
export function* ndenumerate(value: Input) {
  const a = asarray(value);
  for (let i = 0; i < a.size; i++)
    yield [unravel(i, a.shape), a.item(i)] as const;
}
export function ix_(...values: Input[]) {
  return values.map((v, i) => {
    let a = asarray(v);
    if (a.ndim !== 1) throw new RangeError("Expected one-dimensional indices");
    if (a.dtype === "bool") a = flatnonzero(a);
    else for (const x of a) integer(x);
    return a.reshape(values.map((_, k) => (i === k ? a.size : 1)));
  });
}
