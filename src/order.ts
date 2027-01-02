import { type Input, type NDArray, asarray, zeros } from "./array.js";
import { axisIndex, dim, integer, range, walk } from "./layout.js";
import { result_type } from "./math.js";
import { insertionIndex } from "./selection.js";

function compare(x: number, y: number) {
  return Number.isNaN(x)
    ? Number(!Number.isNaN(y))
    : Number.isNaN(y)
      ? -1
      : x < y
        ? -1
        : x > y
          ? 1
          : 0;
}
function ordered(value: Input, axis: number | null, indices: boolean) {
  const a = axis === null ? asarray(value).ravel() : asarray(value),
    k = axisIndex(axis ?? 0, a.ndim);
  const out = zeros(a.shape, indices ? "int32" : a.dtype);
  if (out.size === 0) return out;
  const n = a.shape[k],
    ix = range(n),
    s = a.shape.slice();
  s[k] = 1;
  walk(s, [a.strides, out.strides], [a.offset, 0], (_, [p, q]) => {
    const get = (j: number) => a.data[p + j * a.strides[k]];
    const order = ix.slice().sort((i, j) => compare(get(i), get(j)));
    for (let i = 0; i < n; i++)
      out.data[q + i * out.strides[k]] = indices ? order[i] : get(order[i]);
  });
  return out;
}
export const sort = (value: Input, axis: number | null = -1) =>
  ordered(value, axis, false);
export const argsort = (value: Input, axis: number | null = -1) =>
  ordered(value, axis, true);
export const msort = (value: Input) => sort(value, 0);
function positions(
  a: NDArray,
  query: Input,
  right: boolean,
  descending = false,
) {
  const find = insertionIndex(descending ? a.slice("::-1") : a, right);
  // The insertion point after the final key is the length itself.
  const dtype = a.size > 0x7fffffff ? "float64" : "int32";
  return asarray(query).map(descending ? (x) => a.size - find(x) : find, dtype);
}
export function searchsorted(
  value: Input,
  query: Input,
  side: "left" | "right" = "left",
) {
  const a = asarray(value);
  if (a.ndim !== 1) {
    throw new RangeError("Expected a sorted vector");
  }
  if (side !== "left" && side !== "right") {
    throw new RangeError("Unknown insertion side");
  }
  return positions(a, query, side === "right");
}
function singleAddress(a: NDArray) {
  return a.size > 0 && a.strides.every((s, i) => s === 0 || a.shape[i] === 1);
}
function addValues(seen: Set<number>, a: NDArray) {
  if (singleAddress(a)) {
    seen.add(a.data[a.offset]);
  } else if (a.isContiguous) {
    for (let i = 0; i < a.size; i++) seen.add(a.data[a.offset + i]);
  } else {
    for (const v of a) seen.add(v);
  }
  return seen;
}
function sortedValues(seen: Set<number>, dtype: NDArray["dtype"]) {
  const sorted = Array.from(seen).sort(compare);
  const out = zeros(sorted.length, dtype);
  out.data.set(sorted);
  return out;
}
export function unique(value: Input) {
  const a = asarray(value);
  return sortedValues(addValues(new Set<number>(), a), a.dtype);
}
export function unique_all(value: Input) {
  const a = asarray(value);
  const map = new Map<number, number>();
  const contiguous = a.isContiguous;
  const read = (i: number) => (contiguous ? a.data[a.offset + i] : a.item(i));
  // Unlike unique, unique_all keeps each NaN in its own trailing slot.
  let nanCount = 0;
  if (singleAddress(a)) {
    const v = a.data[a.offset];
    if (Number.isNaN(v)) nanCount = a.size;
    else map.set(v, 0);
  } else {
    for (let i = 0; i < a.size; i++) {
      const v = read(i);
      if (Number.isNaN(v)) nanCount++;
      else map.set(v, 0);
    }
  }
  const n = map.size + nanCount;
  const values = zeros(n, a.dtype),
    indices = zeros(n, a.size > 0x80000000 ? "float64" : "int32"),
    counts = zeros(n, a.size > 0x7fffffff ? "float64" : "int32"),
    inverse_indices = zeros(a.shape, n > 0x80000000 ? "float64" : "int32");
  let next = 0;
  for (const v of map.keys()) values.data[next++] = v;
  if (nanCount) values.data.fill(NaN, next);
  if (n === 1) {
    counts.data[0] = a.size;
    return { values, indices, counts, inverse_indices };
  }
  values.data.subarray(0, next).sort();
  for (let i = 0; i < next; i++) map.set(values.data[i], i);
  for (let i = 0; i < a.size; i++) {
    const v = read(i);
    const j = Number.isNaN(v) ? next++ : map.get(v)!;
    if (counts.data[j]++ === 0) indices.data[j] = i;
    inverse_indices.data[i] = j;
  }
  return { values, indices, counts, inverse_indices };
}
export function isin(value: Input, test: Input, invert = false) {
  const set = addValues(new Set<number>(), asarray(test));
  set.delete(NaN);
  return asarray(value).map((x) => set.has(x) !== invert, "bool");
}
export function union1d(a: Input, b: Input) {
  const x = typeof a === "number" || typeof a === "boolean" ? a : asarray(a);
  const y = typeof b === "number" || typeof b === "boolean" ? b : asarray(b);
  const dtype = result_type(x, y);
  const seen = new Set<number>();
  // Only weak scalars can narrow during promotion. Cast before deduplication.
  for (const input of [x, y]) {
    const scalar = typeof input === "number" || typeof input === "boolean";
    addValues(seen, asarray(input, scalar ? dtype : undefined));
  }
  return sortedValues(seen, dtype);
}
export function intersect1d(a: Input, b: Input) {
  const u = unique(a);
  return u.index(isin(u, b)).astype(result_type(a, b));
}
export function setdiff1d(a: Input, b: Input) {
  const u = unique(a);
  return u.index(isin(u, b, true));
}
export function setxor1d(a: Input, b: Input) {
  const x = asarray(a),
    y = asarray(b),
    left = addValues(new Set<number>(), x),
    right = addValues(new Set<number>(), y),
    out: number[] = [];
  // Deduplicate within each input, but NaN never matches across inputs.
  for (const v of left) if (Number.isNaN(v) || !right.has(v)) out.push(v);
  for (const v of right) if (Number.isNaN(v) || !left.has(v)) out.push(v);
  return asarray(out.sort(compare), result_type(x, y));
}
export function bincount(
  value: Input,
  weights: Input | null = null,
  minlength = 0,
) {
  const x = asarray(value),
    w = weights === null ? null : asarray(weights);
  if (x.ndim !== 1 || (w && (w.ndim !== 1 || w.size !== x.size)))
    throw new RangeError("Expected matching vectors");
  let n = dim(minlength);
  const step = x.strides[0];
  if (x.size && step === 0 && !w) {
    const bin = dim(x.data[x.offset]);
    const out = zeros(Math.max(n, bin + 1));
    out.data[bin] = x.size;
    return out;
  }
  for (let j = 0, p = x.offset; j < x.size; j++, p += step)
    n = Math.max(n, dim(x.data[p]) + 1);
  const out = zeros(n);
  for (let j = 0, p = x.offset; j < x.size; j++, p += step)
    out.data[x.data[p]] += w ? w.data[w.offset + j * w.strides[0]] : 1;
  return out;
}
export function digitize(value: Input, bins: Input, right = false) {
  const a = asarray(bins);
  if (a.ndim !== 1) {
    throw new RangeError("Expected a bin vector");
  }
  const { data, offset, size } = a,
    step = a.strides[0];
  const down = size > 1 && data[offset + (size - 1) * step] < data[offset];
  if (step !== 0) {
    for (let i = 1, p = offset + step; i < size; i++, p += step) {
      if (down ? data[p] > data[p - step] : data[p] < data[p - step]) {
        throw new RangeError("Bin edges must be monotonic");
      }
    }
  }
  return positions(a, value, !right, down);
}
export function argsortByKeys(keys: readonly Input[], axis = -1) {
  if (!keys.length) throw new RangeError("Expected sort keys");
  const arrays = keys.map((a) => asarray(a)),
    first = arrays[0];
  if (arrays.every((a) => a.ndim === 0)) return zeros([], "int32");
  const k = axisIndex(integer(axis), first.ndim),
    s = first.shape.slice(),
    n = s[k];
  s[k] = 1;
  if (
    arrays.some(
      (a) =>
        a.ndim !== first.ndim || a.shape.some((d, i) => d !== first.shape[i]),
    )
  )
    throw new RangeError("Key shape mismatch");
  const out = zeros(first.shape, "int32");
  if (out.size === 0) return out;
  walk(
    s,
    [...arrays.map((a) => a.strides), out.strides],
    [...arrays.map((a) => a.offset), 0],
    (_, p) => {
      const ix = range(n).sort((l, r) => {
        for (let i = arrays.length - 1; i >= 0; i--) {
          const a = arrays[i],
            d = compare(
              a.data[p[i] + l * a.strides[k]],
              a.data[p[i] + r * a.strides[k]],
            );
          if (d) return d;
        }
        return 0;
      });
      ix.forEach((v, i) => {
        out.data[p[arrays.length] + i * out.strides[k]] = v;
      });
    },
  );
  return out;
}
export { argsortByKeys as lexsort };
