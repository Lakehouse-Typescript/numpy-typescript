import { NDArray, asarray, zeros, type Input } from "./array.js";
import {
  type Axis,
  type Shape,
  axesOf,
  axisIndex,
  dim,
  dims,
  integer,
  range,
  walk,
  position,
  product,
} from "./layout.js";
import { result_type } from "./math.js";
import { arange, full } from "./create.js";
import { take } from "./indexing.js";
type Axes = Exclude<Axis, null>;
export function expand_dims(value: Input, axis: Axes) {
  const a = asarray(value),
    count = typeof axis === "number" ? 1 : axis.length;
  const add = axesOf(axis, a.ndim + count);
  let i = 0;
  return a.reshape(
    range(a.ndim + count).map((k) => (add.includes(k) ? 1 : a.shape[i++])),
  );
}
export function moveaxis(value: Input, source: Axes, destination: Axes) {
  const a = asarray(value),
    src = axesOf(source, a.ndim),
    dst = axesOf(destination, a.ndim);
  if (src.length !== dst.length)
    throw new RangeError("Axis lists must have the same length");
  const order = range(a.ndim).filter((i) => !src.includes(i));
  dst
    .map((d, i) => [d, src[i]])
    .sort(([a], [b]) => a - b)
    .forEach(([d, i]) => order.splice(d, 0, i));
  return a.transpose(order);
}
export function atleast_1d(value: Input) {
  const a = asarray(value);
  return a.ndim ? a : a.reshape(1);
}
export function atleast_2d(value: Input) {
  const a = asarray(value);
  return a.ndim >= 2 ? a : a.reshape(1, a.size);
}
export function atleast_3d(value: Input) {
  const a = asarray(value);
  return a.ndim >= 3
    ? a
    : a.ndim === 2
      ? expand_dims(a, -1)
      : a.reshape(1, a.size, 1);
}
export function concatenate(inputs: readonly Input[], axis: number | null = 0) {
  if (!inputs.length) throw new RangeError("Expected at least one array");
  const arrays = inputs.map((v) =>
    axis === null ? asarray(v).ravel() : asarray(v),
  );
  const shape = arrays[0].shape.slice(),
    k = axisIndex(axis ?? 0, shape.length);
  shape[k] = 0;
  for (const a of arrays) {
    if (
      a.ndim !== shape.length ||
      a.shape.some((n, i) => i !== k && n !== shape[i])
    )
      throw new RangeError("Concatenation shape mismatch");
    shape[k] += a.shape[k];
  }
  const out = zeros(shape, result_type(...arrays));
  let start = 0;
  for (const a of arrays) {
    const stop = start + a.shape[k];
    out.slice(...range(k).map(() => ":"), { start, stop }).assign(a);
    start = stop;
  }
  return out;
}
export const concat = concatenate;
export function stack(arrays: readonly Input[], axis = 0) {
  return concatenate(
    arrays.map((a) => expand_dims(a, axis)),
    axis,
  );
}
export function hstack(values: readonly Input[]) {
  const a = values.map(atleast_1d);
  return concatenate(a, a[0]?.ndim === 1 ? 0 : 1);
}
export const vstack = (values: readonly Input[]) =>
  concatenate(values.map(atleast_2d));
export const dstack = (values: readonly Input[]) =>
  concatenate(values.map(atleast_3d), 2);
export const column_stack = (values: readonly Input[]) =>
  concatenate(
    values.map((v) => {
      const a = asarray(v);
      return a.ndim < 2 ? a.reshape(-1, 1) : a;
    }),
    1,
  );
export function append(a: Input, b: Input, axis: number | null = null) {
  return concatenate([a, b], axis);
}
export function array_split(value: Input, sections: Shape, axis = 0) {
  const a = asarray(value),
    k = axisIndex(axis, a.ndim),
    n = a.shape[k];
  let stops: number[] = [];
  if (typeof sections === "number") {
    if (!dim(sections))
      throw new RangeError("Expected a positive section count");
    stops = range(sections - 1).map(
      (i) => (i + 1) * Math.floor(n / sections) + Math.min(n % sections, i + 1),
    );
  } else stops = sections.map((x) => integer(x));
  const edges = [0, ...stops, n];
  return edges
    .slice(1)
    .map((stop, i) =>
      a.slice(...range(k).map(() => ":"), { start: edges[i], stop }),
    );
}
export function split(value: Input, sections: Shape, axis = 0) {
  const a = asarray(value);
  if (
    typeof sections === "number" &&
    a.shape[axisIndex(axis, a.ndim)] % sections
  )
    throw new RangeError("Expected equal divisions");
  return array_split(a, sections, axis);
}
export const hsplit = (a: Input, indices: Shape) =>
  split(a, indices, asarray(a).ndim === 1 ? 0 : 1);
export function vsplit(a: Input, indices: Shape) {
  if (asarray(a).ndim < 2)
    throw new RangeError("vsplit expects rank two or higher");
  return split(a, indices, 0);
}
export const dsplit = (a: Input, indices: Shape) => split(a, indices, 2);
export function unstack(value: Input, axis = 0) {
  const a = asarray(value),
    k = axisIndex(axis, a.ndim);
  return range(a.shape[k]).map((i) => a.slice(...range(k).map(() => ":"), i));
}
export function flip(value: Input, axis: Axis = null) {
  const a = asarray(value),
    which = axesOf(axis, a.ndim);
  return a.slice(...a.shape.map((_, i) => (which.includes(i) ? "::-1" : ":")));
}
export function fliplr(a: Input) {
  return flip(a, 1);
}
export function flipud(a: Input) {
  return flip(a, 0);
}
export function rot90(
  value: Input,
  k = 1,
  axes: readonly [number, number] = [0, 1],
) {
  const a = asarray(value),
    [i, j] = axesOf(axes, a.ndim);
  switch (((integer(k) % 4) + 4) % 4) {
    case 1:
      return flip(a, j).swapaxes(i, j);
    case 2:
      return flip(a, [i, j]);
    case 3:
      return flip(a, i).swapaxes(i, j);
    default:
      return a.slice();
  }
}
export function roll(value: Input, shift: Shape, axis: Axis = null) {
  const input = asarray(value),
    a = axis === null ? input.ravel() : input;
  const axes = axis === null ? [0] : typeof axis === "number" ? [axis] : axis,
    shifts = typeof shift === "number" ? [shift] : shift;
  if (axes.length !== shifts.length && axes.length !== 1 && shifts.length !== 1)
    throw new RangeError("Incompatible shifts and axes");
  const offsets = a.shape.map(() => 0);
  if (axes.length && shifts.length)
    for (let i = 0; i < Math.max(axes.length, shifts.length); i++)
      offsets[axisIndex(axes[i % axes.length], a.ndim)] += integer(
        shifts[i % shifts.length],
      );
  const out = zeros(a.shape, a.dtype);
  walk(a.shape, [], [], (i, _, idx) => {
    let p = a.offset;
    for (let k = 0; k < a.ndim; k++) {
      const n = a.shape[k];
      p += ((idx[k] - (offsets[k] % n) + n) % n) * a.strides[k];
    }
    out.data[i] = a.data[p];
  });
  return out.reshape(input.shape);
}
export function repeat(
  value: Input,
  repeats: Shape,
  axis: number | null = null,
) {
  const a = axis === null ? asarray(value).ravel() : asarray(value),
    k = axisIndex(axis ?? 0, a.ndim),
    r = typeof repeats === "number" ? [dim(repeats)] : Array.from(repeats, dim);
  if (r.length !== 1 && r.length !== a.shape[k])
    throw new RangeError("Expected one repeat count per element");
  const length =
      r.length === 1 ? r[0] * a.shape[k] : r.reduce((x, y) => x + y, 0),
    ix = zeros(length, "int32");
  let j = 0;
  for (let i = 0; i < a.shape[k]; i++) {
    const count = r[i % r.length];
    ix.data.fill(i, j, j + count);
    j += count;
  }
  return take(a, ix, k);
}
export function tile(value: Input, reps: Shape) {
  const a = asarray(value),
    r = dims(reps),
    n = Math.max(a.ndim, r.length),
    pad = n - a.ndim;
  const s = range(n).map(
      (k) => (a.shape[k - pad] ?? 1) * (r[k - n + r.length] ?? 1),
    ),
    out = zeros(s, a.dtype);
  walk(s, [], [], (i, _, idx) => {
    let p = a.offset;
    for (let k = 0; k < a.ndim; k++)
      p += (idx[k + pad] % a.shape[k]) * a.strides[k];
    out.data[i] = a.data[p];
  });
  return out;
}
export function resize(value: Input, shape: Shape) {
  const a = asarray(value),
    out = zeros(shape, a.dtype);
  if (a.size)
    for (let i = 0; i < out.size; i++) out.data[i] = a.item(i % a.size);
  return out;
}
type Pair = readonly [number, number];
export function pad(
  value: Input,
  width: number | Pair | readonly Pair[],
  mode: "constant" | "edge" | "wrap" | "reflect" | "symmetric" = "constant",
  constant = 0,
) {
  const a = asarray(value);
  const pairs: readonly Pair[] =
    typeof width === "number"
      ? a.shape.map(() => [width, width] as const)
      : typeof width[0] === "number"
        ? a.shape.map(() => width as Pair)
        : (width as readonly Pair[]);
  if (pairs.length !== a.ndim || pairs.some((pair) => pair.length !== 2))
    throw new RangeError("Expected a padding pair for each axis");
  const s = a.shape.map((n, k) => n + dim(pairs[k][0]) + dim(pairs[k][1])),
    out = full(s, constant, a.dtype);
  if (!["constant", "edge", "wrap", "reflect", "symmetric"].includes(mode))
    throw new RangeError("Unknown padding mode");
  if (mode === "constant") {
    out
      .slice(
        ...a.shape.map((n, k) => ({
          start: pairs[k][0],
          stop: pairs[k][0] + n,
        })),
      )
      .assign(a);
    return out;
  }
  if (a.shape.some((n, i) => n === 0 && s[i] > 0))
    throw new RangeError("Cannot extend an empty axis");
  walk(s, [], [], (i, _, idx) => {
    const src = idx.map((j, k) => {
      const x = j - pairs[k][0],
        n = a.shape[k];
      if (mode === "edge" || n === 1) return Math.min(n - 1, Math.max(0, x));
      if (mode === "wrap") return ((x % n) + n) % n;
      const mirror = Number(mode === "symmetric"),
        period = 2 * (n - 1 + mirror),
        q = ((x % period) + period) % period;
      return q < n ? q : period - q - mirror;
    });
    out.data[i] = a.data[position(src, a.strides, a.offset)];
  });
  return out;
}
export function sliding_window_view(
  value: Input,
  window_shape: Shape,
  axis: Axis = null,
) {
  const a = asarray(value),
    w = dims(window_shape),
    axes = axesOf(axis, a.ndim);
  if (w.length !== axes.length)
    throw new RangeError("Expected one window size per axis");
  const s = a.shape.slice();
  axes.forEach((k, i) => {
    if (w[i] > s[k]) throw new RangeError("Window exceeds input");
    s[k] += 1 - w[i];
  });
  return new NDArray(
    a.data,
    [...s, ...w],
    a.dtype,
    [...a.strides, ...axes.map((k) => a.strides[k])],
    a.offset,
    false,
  );
}
export function delete_(
  value: Input,
  indices: Input,
  axis: number | null = null,
) {
  const a = axis === null ? asarray(value).ravel() : asarray(value),
    k = axisIndex(axis ?? 0, a.ndim),
    keep = full(a.shape[k], true);
  keep.setAt([indices], false);
  return take(a, arange(keep.size).index(keep), k);
}
export { delete_ as delete };
function split_at(value: Input, axis: number, fn: (a: NDArray) => Input) {
  const a = moveaxis(value, axis, -1),
    shape = a.shape.slice(0, -1),
    out: NDArray[] = [];
  if (!product(shape)) throw new RangeError("Expected at least one slice");
  walk(shape, [], [], (_, __, idx) => {
    out.push(asarray(fn(a.slice(...idx))));
  });
  const packed = stack(out).reshape([...shape, ...out[0].shape]);
  return moveaxis(
    packed,
    range(out[0].ndim).map((i) => shape.length + i),
    range(out[0].ndim).map((i) => axisIndex(axis, a.ndim) + i),
  );
}
export function apply_along_axis(
  fn: (a: NDArray) => Input,
  axis: number,
  value: Input,
) {
  return split_at(value, axis, fn);
}
