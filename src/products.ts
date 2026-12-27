import {
  type Input,
  type NDArray,
  asarray,
  zeros,
  broadcast_to,
} from "./array.js";
import { axesOf, broadcast_shapes, product, range, walk } from "./layout.js";
import { multiply, result_type, subtract } from "./math.js";
export function matmul(left: Input, right: Input): NDArray {
  let a = asarray(left),
    b = asarray(right);
  if (!a.ndim || !b.ndim)
    throw new RangeError("matmul expects vectors or matrices");
  const av = a.ndim === 1,
    bv = b.ndim === 1;
  if (av) a = a.reshape(1, -1);
  if (bv) b = b.reshape(-1, 1);
  const m = a.shape.at(-2)!,
    n = b.shape.at(-1)!,
    k = a.shape.at(-1)!;
  if (k !== b.shape.at(-2)) throw new RangeError("Inner dimensions differ");
  const batch = broadcast_shapes(a.shape.slice(0, -2), b.shape.slice(0, -2));
  a = broadcast_to(a, [...batch, m, k]);
  b = broadcast_to(b, [...batch, k, n]);
  const dtype = result_type(a, b),
    out = zeros([...batch, ...(av ? [] : [m]), ...(bv ? [] : [n])], dtype);
  const [ar, ac] = a.strides.slice(-2),
    [br, bc] = b.strides.slice(-2),
    isInt = dtype.includes("int"),
    isBool = dtype === "bool";
  const x = a.data,
    y = b.data,
    z = out.data;
  if (!out.size || !k) return out;
  walk(batch, [a.strides, b.strides], [a.offset, b.offset], (p, [l, r]) => {
    for (let i = 0; i < m; i++) {
      const ip = l + i * ar,
        op = (p * m + i) * n;
      if (bc === 1 && dtype === "float64" && n >= 8) {
        for (let h = 0; h < k; h++) {
          const v = x[ip + h * ac],
            q = r + h * br;
          for (let j = 0; j < n; j++) z[op + j] += v * y[q + j];
        }
      } else
        for (let j = 0; j < n; j++) {
          let v = 0;
          for (let h = 0, u = ip, w = r + j * bc; h < k; h++, u += ac, w += br)
            v += isInt ? Math.imul(x[u], y[w]) : x[u] * y[w];
          z[op + j] = isBool ? Number(v !== 0) : v;
        }
    }
  });
  return out;
}
type Contraction =
  number | readonly [number | readonly number[], number | readonly number[]];
export function tensordot(left: Input, right: Input, axes: Contraction = 2) {
  const a = asarray(left),
    b = asarray(right);
  if (typeof axes === "number" && axes > Math.min(a.ndim, b.ndim))
    throw new RangeError("Too many contraction axes");
  const [i, j] =
    typeof axes === "number"
      ? [range(axes).map((k) => a.ndim - axes + k), range(axes)]
      : [axesOf(axes[0], a.ndim), axesOf(axes[1], b.ndim)];
  if (i.length !== j.length || i.some((k, l) => a.shape[k] !== b.shape[j[l]]))
    throw new RangeError("Contraction shape mismatch");
  const x = range(a.ndim).filter((k) => !i.includes(k)),
    y = range(b.ndim).filter((k) => !j.includes(k)),
    sx = x.map((k) => a.shape[k]),
    sy = y.map((k) => b.shape[k]),
    inner = product(i.map((k) => a.shape[k]));
  return matmul(
    a.transpose([...x, ...i]).reshape(product(sx), inner),
    b.transpose([...j, ...y]).reshape(inner, product(sy)),
  ).reshape([...sx, ...sy]);
}
export function dot(left: Input, right: Input): NDArray {
  const a = asarray(left),
    b = asarray(right);
  if (!a.ndim || !b.ndim) return multiply(a, b);
  return b.ndim <= 2 ? matmul(a, b) : tensordot(a, b, [-1, -2]);
}
export function inner(left: Input, right: Input) {
  const a = asarray(left),
    b = asarray(right);
  return !a.ndim || !b.ndim ? multiply(a, b) : tensordot(a, b, [-1, -1]);
}
export function vdot(a: Input, b: Input) {
  return matmul(asarray(a).ravel(), asarray(b).ravel());
}
export function outer(a: Input, b: Input) {
  return multiply(asarray(a).reshape(-1, 1), asarray(b).ravel());
}
export function kron(left: Input, right: Input) {
  const a = asarray(left),
    b = asarray(right),
    n = Math.max(a.ndim, b.ndim);
  const s = [...Array<number>(n - a.ndim).fill(1), ...a.shape],
    t = [...Array<number>(n - b.ndim).fill(1), ...b.shape];
  return multiply(
    a.reshape(s.flatMap((d) => [d, 1])),
    b.reshape(t.flatMap((d) => [1, d])),
  ).reshape(s.map((d, i) => d * t[i]));
}
export function cross(left: Input, right: Input) {
  const a = asarray(left),
    b = asarray(right),
    m = a.shape.at(-1)!,
    n = b.shape.at(-1)!;
  if (![2, 3].includes(m) || ![2, 3].includes(n))
    throw new RangeError("Expected vectors of length two or three");
  const component = (x: NDArray, k: number) =>
    k < x.shape.at(-1)! ? x.slice("...", k) : zeros([], x.dtype);
  const pair = (i: number, j: number) =>
    subtract(
      multiply(component(a, i), component(b, j)),
      multiply(component(a, j), component(b, i)),
    );
  const z = pair(0, 1);
  if (m === 2 && n === 2) return z;
  const out = zeros([...z.shape, 3], z.dtype);
  out.slice("...", 0).assign(pair(1, 2));
  out.slice("...", 1).assign(pair(2, 0));
  out.slice("...", 2).assign(z);
  return out;
}
// Labels define a shared iteration space. Repeated labels add their strides.
export function einsum(expression: string, ...operands: Input[]) {
  const [lhs, rhs, ...extra] = expression.replace(/\s/g, "").split("->"),
    terms = lhs.split(","),
    arrays = operands.map((a) => asarray(a));
  if (extra.length || !arrays.length || terms.length !== arrays.length)
    throw new RangeError("Operand count mismatch");
  const labels = (term: string) => {
    const parts = term.split("...");
    if (parts.length > 2 || !/^[A-Za-z]*$/.test(parts.join("")))
      throw new RangeError("Invalid subscript");
    return parts;
  };
  const counts = terms.map((term, i) => {
    const parts = labels(term),
      n = arrays[i].ndim - parts.join("").length;
    if (n < 0 || (parts.length === 1 && n))
      throw new RangeError("Subscripts do not match rank");
    return n;
  });
  const batch = range(Math.max(...counts)).map((i) => "@" + i);
  function expand(term: string, n: number) {
    const [l, r] = labels(term);
    return r === undefined
      ? [...l]
      : [...l, ...batch.slice(batch.length - n), ...r];
  }
  const names = terms.map((term, i) => expand(term, counts[i])),
    all = names.flat();
  const output =
    rhs === undefined
      ? [
          ...batch,
          ...all
            .filter(
              (x) =>
                !x.startsWith("@") && all.indexOf(x) === all.lastIndexOf(x),
            )
            .sort(),
        ]
      : expand(rhs, batch.length);
  if (
    new Set(output).size !== output.length ||
    output.some((x) => !all.includes(x)) ||
    batch.some((x) => !output.includes(x))
  )
    throw new RangeError("Invalid output subscripts");
  const order = Array.from(new Set([...output, ...all])),
    shape = order.map(() => 1);
  const strides = arrays.map((a, i) => {
    const t = order.map(() => 0),
      seen = new Map<string, number>();
    names[i].forEach((x, k) => {
      const j = order.indexOf(x),
        d = a.shape[k];
      if (seen.has(x) && seen.get(x) !== d)
        throw new RangeError("Diagonal shape mismatch");
      seen.set(x, d);
      if (shape[j] === 1) shape[j] = d;
      else if (d !== 1 && d !== shape[j])
        throw new RangeError("Incompatible einsum dimensions");
      if (d !== 1) t[j] += a.strides[k];
    });
    return t;
  });
  const out = zeros(shape.slice(0, output.length), result_type(...arrays));
  const dst = [...out.strides, ...shape.slice(output.length).map(() => 0)];
  const integral = out.dtype.includes("int");
  walk(
    shape,
    [...strides, dst],
    [...arrays.map((a) => a.offset), 0],
    (_, p) => {
      let v = 1;
      for (let i = 0; i < arrays.length; i++)
        v = integral
          ? Math.imul(v, arrays[i].data[p[i]])
          : v * arrays[i].data[p[i]];
      const q = p[arrays.length];
      out.data[q] =
        out.dtype === "bool" ? Number(!!(out.data[q] || v)) : out.data[q] + v;
    },
  );
  return out;
}
