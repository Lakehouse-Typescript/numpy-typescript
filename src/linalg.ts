import { NDArray, asarray, broadcast_to, zeros, type Input } from "./array.js";
import {
  type Axis,
  axesOf,
  broadcast_shapes,
  integer,
  range,
  walk,
} from "./layout.js";
import { eye, identity } from "./create.js";
import { abs, multiply, square } from "./math.js";
import { moveaxis } from "./manipulation.js";
import { matmul } from "./products.js";
export { matmul, outer, cross, tensordot } from "./products.js";

export class LinAlgError extends RangeError {
  override name = "LinAlgError";
}
function matrix(value: Input, square = false) {
  const a = asarray(value);
  if (a.ndim < 2 || (square && a.shape.at(-1) !== a.shape.at(-2)))
    throw new LinAlgError(
      square ? "Expected square matrices" : "Expected at least two dimensions",
    );
  return a;
}
function finite(a: NDArray) {
  for (const x of a)
    if (!Number.isFinite(x))
      throw new LinAlgError("Expected finite matrix entries");
}
function batched(
  a: NDArray,
  shapes: number[][],
  fn: (m: NDArray) => NDArray[],
) {
  const batch = a.shape.slice(0, -2);
  if (!batch.length) return fn(a);
  const output = shapes.map((s) => zeros([...batch, ...s]));
  walk(batch, [], [], (i, _, idx) => {
    const results = fn(a.slice(...idx));
    results.forEach((x, k) => output[k].data.set(x.toTypedArray(), i * x.size));
  });
  return output;
}
// Partial pivoting, with right-hand sides updated alongside each elimination.
function eliminate(a: NDArray, b?: NDArray) {
  const n = a.shape[0],
    m = b?.shape[1] ?? 0,
    u = Float64Array.from(a),
    rhs = b ? Float64Array.from(b) : new Float64Array(0);
  let sign = 1,
    log = 0;
  for (let k = 0; k < n; k++) {
    let pivot = k;
    for (let i = k + 1; i < n; i++)
      if (Math.abs(u[i * n + k]) > Math.abs(u[pivot * n + k])) pivot = i;
    if (u[pivot * n + k] === 0) {
      return { sign: 0, log: -Infinity, rhs };
    }
    if (pivot !== k) {
      for (let j = k; j < n; j++) {
        const p = k * n + j,
          q = pivot * n + j;
        [u[p], u[q]] = [u[q], u[p]];
      }
      for (let j = 0; j < m; j++) {
        const p = k * m + j,
          q = pivot * m + j;
        [rhs[p], rhs[q]] = [rhs[q], rhs[p]];
      }
      sign = -sign;
    }
    const d = u[k * n + k];
    sign *= Math.sign(d);
    log += Math.log(Math.abs(d));
    for (let i = k + 1; i < n; i++) {
      const v = u[i * n + k] / d;
      for (let j = k + 1; j < n; j++) u[i * n + j] -= v * u[k * n + j];
      for (let j = 0; j < m; j++) rhs[i * m + j] -= v * rhs[k * m + j];
    }
  }
  for (let i = n - 1; i >= 0; i--)
    for (let j = 0; j < m; j++) {
      let v = rhs[i * m + j];
      for (let k = i + 1; k < n; k++) v -= u[i * n + k] * rhs[k * m + j];
      rhs[i * m + j] = v / u[i * n + i];
    }
  return { sign, log, rhs };
}
export function solve(left: Input, right: Input) {
  const a = matrix(left, true),
    b = asarray(right),
    n = a.shape.at(-1)!,
    vector = b.ndim === 1;
  if (!b.ndim || b.shape.at(vector ? -1 : -2) !== n)
    throw new LinAlgError("Right-hand side length must match matrix rows");
  const m = vector ? 1 : b.shape.at(-1)!,
    batch = broadcast_shapes(
      a.shape.slice(0, -2),
      vector ? [] : b.shape.slice(0, -2),
    );
  const x = broadcast_to(a, [...batch, n, n]),
    y = broadcast_to(vector ? b.reshape(n, 1) : b, [...batch, n, m]),
    out = zeros([...batch, n, ...(vector ? [] : [m])]);
  walk(batch, [], [], (i, _, idx) => {
    const { sign, rhs } = eliminate(x.slice(...idx), y.slice(...idx));
    if (sign === 0) {
      throw new LinAlgError("Singular matrix");
    }
    out.data.set(rhs, i * n * m);
  });
  return out;
}
export function inv(value: Input) {
  const a = matrix(value, true);
  return solve(a, identity(a.shape.at(-1)!));
}
export function slogdet(value: Input): [NDArray, NDArray] {
  const a = matrix(value, true);
  return batched(a, [[], []], (x) => {
    const { sign, log } = eliminate(x);
    return [asarray(sign), asarray(log)];
  }) as [NDArray, NDArray];
}
export function det(value: Input) {
  const [sign, log] = slogdet(value);
  return sign.mul(log.map(Math.exp));
}
export function matrix_power(value: Input, n: number) {
  let a = matrix(value, true);
  integer(n);
  let out = broadcast_to(identity(a.shape.at(-1)!), a.shape).copy();
  if (n < 0) {
    a = inv(a);
    n = -n;
  }
  while (n) {
    if (n % 2) out = matmul(out, a);
    n = Math.floor(n / 2);
    if (n) a = matmul(a, a);
  }
  return out;
}
export function cholesky(value: Input, upper = false) {
  const a = matrix(value, true),
    n = a.shape.at(-1)!;
  return batched(a, [[n, n]], (x) => {
    const out = zeros([n, n]),
      l = out.data;
    for (let i = 0; i < n; i++)
      for (let j = 0; j <= i; j++) {
        let sum = upper ? x.get(j, i) : x.get(i, j);
        for (let k = 0; k < j; k++) sum -= l[i * n + k] * l[j * n + k];
        if (i === j && !(sum > 0))
          throw new LinAlgError("Matrix is not positive definite");
        l[i * n + j] = i === j ? Math.sqrt(sum) : sum / l[j * n + j];
      }
    return [upper ? out.T.copy() : out];
  })[0];
}
function norm2(
  x: ArrayLike<number>,
  start = 0,
  step = 1,
  count = Math.ceil((x.length - start) / step),
) {
  let scale = 0,
    ssq = 1;
  for (let i = start; count > 0; i += step, count--) {
    const v = Math.abs(x[i]);
    if (Number.isNaN(v)) return NaN;
    if (v === Infinity) {
      scale = Infinity;
      continue;
    }
    if (v > scale) {
      ssq = 1 + ssq * (scale / v) ** 2;
      scale = v;
    } else if (v > 0) ssq += (v / scale) ** 2;
  }
  return scale * Math.sqrt(ssq);
}
function frobenius(x: NDArray) {
  return x.isContiguous
    ? norm2(x.data, x.offset, 1, x.size)
    : norm2(x.toTypedArray());
}
export function qr(
  value: Input,
  mode: "reduced" | "complete" = "reduced",
): [NDArray, NDArray] {
  if (mode !== "reduced" && mode !== "complete")
    throw new RangeError("Expected reduced or complete QR");
  const a = matrix(value),
    [m, n] = a.shape.slice(-2),
    r = Math.min(m, n),
    width = mode === "complete" ? m : r;
  return batched(
    a,
    [
      [m, width],
      [width, n],
    ],
    (x) => {
      finite(x);
      const R = x.astype("float64"),
        Q = eye(m, width),
        vectors: Float64Array[] = [];
      function reflect(
        data: Float64Array | NDArray["data"],
        cols: number,
        k: number,
        v: Float64Array,
      ) {
        for (let j = k; j < cols; j++) {
          let dot = 0;
          for (let i = k; i < m; i++) dot += v[i - k] * data[i * cols + j];
          for (let i = k; i < m; i++) data[i * cols + j] -= 2 * v[i - k] * dot;
        }
      }
      for (let k = 0; k < r; k++) {
        const v = Float64Array.from(
            { length: m - k },
            (_, i) => R.data[(k + i) * n + k],
          ),
          len = norm2(v);
        vectors.push(v);
        if (!len) continue;
        for (let i = 0; i < v.length; i++) v[i] /= len;
        v[0] += v[0] < 0 ? -1 : 1;
        const norm = norm2(v);
        for (let i = 0; i < v.length; i++) v[i] /= norm;
        reflect(R.data, n, k, v);
        for (let i = k + 1; i < m; i++) R.data[i * n + k] = 0;
      }
      for (let k = r - 1; k >= 0; k--) reflect(Q.data, width, k, vectors[k]);
      return [Q, R.slice({ stop: width }).copy()];
    },
  ) as [NDArray, NDArray];
}
// The smaller Jacobi rotation avoids cancellation when the diagonal gap is large.
function rotation(tau: number) {
  const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau)),
    c = 1 / Math.hypot(1, t);
  return [c, t * c, t] as const;
}
function rotateColumns(a: NDArray, p: number, q: number, c: number, s: number) {
  const [m, n] = a.shape;
  for (let i = 0; i < m; i++) {
    const l = i * n + p,
      r = i * n + q,
      x = a.data[l],
      y = a.data[r];
    a.data[l] = c * x - s * y;
    a.data[r] = s * x + c * y;
  }
}
export function eigh(value: Input, UPLO: "L" | "U" = "L"): [NDArray, NDArray] {
  const a = matrix(value, true),
    n = a.shape.at(-1)!;
  if (UPLO !== "L" && UPLO !== "U") throw new RangeError("Expected L or U");
  return batched(a, [[n], [n, n]], (x) => {
    const d = x.astype("float64").data,
      v = identity(n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < i; j++)
        d[i * n + j] = d[j * n + i] =
          UPLO === "L" ? d[i * n + j] : d[j * n + i];
    if (!d.every(Number.isFinite))
      throw new LinAlgError("Expected finite matrix entries");
    for (let sweep = 0; ; sweep++) {
      let changed = false;
      for (let p = 0; p < n; p++)
        for (let q = p + 1; q < n; q++) {
          const g = d[p * n + q],
            l = d[p * n + p],
            r = d[q * n + q];
          if (
            Math.abs(g) <=
            Number.EPSILON * Math.max(Math.abs(l), Math.abs(r))
          )
            continue;
          const [c, s, t] = rotation((r / 2 - l / 2) / g);
          changed = true;
          d[p * n + p] -= t * g;
          d[q * n + q] += t * g;
          d[q * n + p] = d[p * n + q] = 0;
          for (let i = 0; i < n; i++)
            if (i !== p && i !== q) {
              const u = d[i * n + p],
                w = d[i * n + q];
              d[i * n + p] = d[p * n + i] = c * u - s * w;
              d[i * n + q] = d[q * n + i] = s * u + c * w;
            }
          rotateColumns(v, p, q, c, s);
        }
      if (!changed) break;
      if (sweep >= 80)
        throw new LinAlgError("Eigenvalue iteration failed to converge");
    }
    const order = range(n).sort((i, j) => d[i * n + i] - d[j * n + j]);
    return [asarray(order.map((k) => d[k * n + k])), v.take(order, 1)];
  }) as [NDArray, NDArray];
}
export const eigvalsh = (a: Input, UPLO: "L" | "U" = "L") => eigh(a, UPLO)[0];

// Complete a rank-deficient orthonormal basis with reorthogonalized coordinate vectors.
function complete(u: NDArray, j: number) {
  const [m, n] = u.shape;
  for (let k = 0; k < m; k++) {
    const v = new Float64Array(m);
    v[k] = 1;
    for (let pass = 0; pass < 2; pass++)
      for (let l = 0; l < j; l++) {
        let dot = 0;
        for (let i = 0; i < m; i++) dot += v[i] * u.data[i * n + l];
        for (let i = 0; i < m; i++) v[i] -= dot * u.data[i * n + l];
      }
    const norm = norm2(v);
    if (norm > 1e-8) {
      for (let i = 0; i < m; i++) u.data[i * n + j] = v[i] / norm;
      return;
    }
  }
  throw new LinAlgError("Could not complete the orthogonal basis");
}
// One-sided Jacobi avoids squaring the condition number via A.T @ A.
// Only the two columns touched by a rotation need their norms recomputed.
function jacobiColumns(a: NDArray, v?: NDArray) {
  finite(a);
  const [m, n] = a.shape,
    b = a.astype("float64"),
    lengths = range(n).map((k) => norm2(b.data, k, n));
  for (let sweep = 0; ; sweep++) {
    let changed = false;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const l = lengths[p],
          r = lengths[q];
        if (!l) {
          break;
        }
        if (!r) {
          continue;
        }
        let corr = 0;
        for (let i = 0; i < m; i++)
          corr += (b.data[i * n + p] / l) * (b.data[i * n + q] / r);
        if (Math.abs(corr) <= Number.EPSILON * Math.max(m, 4)) continue;
        const [c, s] = rotation((r / l - l / r) / (2 * corr));
        changed = true;
        // Extreme ratios can underflow the rotation. Remove the projection in
        // normalized coordinates so a tiny parallel column cannot become a unit vector.
        if (s === 0) {
          const small = l < r ? p : q,
            large = l < r ? q : p;
          const lo = Math.min(l, r),
            hi = Math.max(l, r);
          for (let i = 0; i < m; i++) {
            const residual =
              b.data[i * n + small] / lo - corr * (b.data[i * n + large] / hi);
            b.data[i * n + small] =
              Math.abs(corr) >= 1 - 4 * Number.EPSILON ? 0 : residual * lo;
          }
          lengths[small] = norm2(b.data, small, n);
          continue;
        }
        rotateColumns(b, p, q, c, s);
        if (v) {
          rotateColumns(v, p, q, c, s);
        }
        lengths[p] = norm2(b.data, p, n);
        lengths[q] = norm2(b.data, q, n);
      }
    if (!changed) break;
    if (sweep >= 100)
      throw new LinAlgError("Singular value iteration failed to converge");
  }
  return { b, lengths };
}
function tallSVD(a: NDArray, full: boolean): [NDArray, NDArray, NDArray] {
  const [m, n] = a.shape,
    v = identity(n),
    { b, lengths } = jacobiColumns(a, v),
    order = range(n).sort((i, j) => lengths[j] - lengths[i]);
  const s = asarray(order.map((k) => lengths[k])),
    width = full ? m : n,
    u = zeros([m, width]);
  for (let j = 0; j < width; j++) {
    const length = s.data[j];
    if (length > 0)
      for (let i = 0; i < m; i++)
        u.data[i * width + j] = b.data[i * n + order[j]] / length;
    else complete(u, j);
  }
  return [u, s, v.take(order, 1).T.copy()];
}
export function svd(
  value: Input,
  full_matrices = true,
): [NDArray, NDArray, NDArray] {
  const a = matrix(value),
    [m, n] = a.shape.slice(-2),
    k = Math.min(m, n);
  return batched(
    a,
    [[m, full_matrices ? m : k], [k], [full_matrices ? n : k, n]],
    (x) => {
      if (m >= n) return tallSVD(x, full_matrices);
      const [u, s, vt] = tallSVD(x.T, full_matrices);
      return [vt.T.copy(), s, u.T.copy()];
    },
  ) as [NDArray, NDArray, NDArray];
}
export function svdvals(value: Input) {
  const a = matrix(value),
    [m, n] = a.shape.slice(-2);
  return batched(a, [[Math.min(m, n)]], (x) => {
    const { lengths } = jacobiColumns(m >= n ? x : x.T);
    return [asarray(lengths.sort((l, r) => r - l))];
  })[0];
}
function cutoff(s: NDArray, rcond: number) {
  return (s.size ? s.item(0) : 0) * rcond;
}
function pseudo(u: NDArray, s: NDArray, vt: NDArray, tol: number) {
  return matmul(vt.T.mul(s.map((v) => (v > tol ? 1 / v : 0))), u.T);
}
export function pinv(value: Input, rcond = 1e-15) {
  const a = matrix(value),
    [m, n] = a.shape.slice(-2);
  return batched(a, [[n, m]], (x) => {
    const [u, s, vt] = svd(x, false);
    return [pseudo(u, s, vt, cutoff(s, rcond))];
  })[0];
}
export function matrix_rank(value: Input, tol?: number) {
  const a = asarray(value);
  if (a.ndim < 2) return a.ne(0).any().astype("int32");
  return batched(a, [[]], (x) => {
    const s = svdvals(x),
      threshold = tol ?? cutoff(s, Math.max(...x.shape) * Number.EPSILON);
    return [s.gt(threshold).sum()];
  })[0].astype("int32");
}
export function lstsq(
  value: Input,
  right: Input,
  rcond?: number | null,
): [NDArray, NDArray, number, NDArray] {
  const a = matrix(value),
    b = asarray(right),
    [m, n] = a.shape;
  if (a.ndim !== 2 || ![1, 2].includes(b.ndim) || b.shape[0] !== m)
    throw new LinAlgError("Expected a matrix with matching right-hand sides");
  const [u, s, vt] = svd(a, false),
    tol = cutoff(
      s,
      rcond == null
        ? Math.max(m, n) * Number.EPSILON
        : rcond < 0
          ? Number.EPSILON
          : rcond,
    );
  const rank = s.gt(tol).sum().item(),
    x = matmul(pseudo(u, s, vt, tol), b);
  const residuals =
    rank === n && m > n
      ? square(matmul(a, x).sub(b)).sum(0).reshape(-1)
      : zeros(0);
  return [x, residuals, rank, s];
}
type NormOrder = number | "fro" | "nuc" | null;
function matrixNorm(x: NDArray, ord: NormOrder) {
  if (ord === null || ord === "fro") return asarray(frobenius(x));
  if (ord === "nuc") return svdvals(x).sum();
  if (Math.abs(ord) === 2) {
    const s = svdvals(x);
    return ord === 2 ? s.max() : s.min();
  }
  if (Math.abs(ord) === 1 || Math.abs(ord) === Infinity) {
    const sums = abs(x).sum(Math.abs(ord) === 1 ? 0 : 1);
    return ord > 0 ? sums.max() : sums.min();
  }
  throw new RangeError("Invalid matrix norm");
}
export function norm(
  value: Input,
  ord: NormOrder = null,
  axis: Axis = null,
  keepdims = false,
) {
  const a = asarray(value).astype("float64", false);
  if (axis === null && ord === null)
    return asarray(frobenius(a)).reshape(
      keepdims ? a.shape.map(() => 1) : [],
    );
  const axes = axesOf(axis, a.ndim);
  let out: NDArray;
  if (axes.length === 2) {
    const x = moveaxis(a, axes, [-2, -1]);
    out = batched(x, [[]], (v) => [matrixNorm(v, ord)])[0];
  } else if (axes.length === 1 && typeof ord !== "string") {
    const x = moveaxis(a, axes[0], -1),
      n = x.shape.at(-1)!;
    out = zeros(x.shape.slice(0, -1));
    // Walk the original storage directly, including reversed and repeated axes.
    if (ord === null || ord === 2) {
      walk(out.shape, [x.strides], [x.offset], (i, [start]) => {
        out.data[i] = norm2(x.data, start, x.strides.at(-1)!, n);
      });
    } else walk(out.shape, [], [], (i, _, idx) => {
      const v = x.slice(...idx);
      if (ord === 0) out.data[i] = v.ne(0).sum().item();
      else if (ord === Infinity || ord === -Infinity)
        out.data[i] = (ord > 0 ? abs(v).max() : abs(v).min()).item();
      else {
        let s = 0;
        for (let j = 0; j < n; j++) s += Math.abs(v.item(j)) ** ord;
        out.data[i] = s ** (1 / ord);
      }
    });
  } else throw new RangeError("Invalid axis or norm order");
  return keepdims
    ? out.reshape(a.shape.map((n, i) => (axes.includes(i) ? 1 : n)))
    : out;
}
export function cond(value: Input, p: NormOrder = null) {
  const spectral = p === null || p === 2 || p === -2,
    a = matrix(value, !spectral),
    [m, n] = a.shape.slice(-2);
  if (!m || !n) {
    throw new LinAlgError("Expected a nonempty matrix");
  }
  return batched(a, [[]], (x) => {
    if (spectral) {
      const s = svdvals(x);
      return [
        asarray(
          s.item(0) === 0
            ? Infinity
            : p === -2
              ? s.item(-1) / s.item(0)
              : s.item(0) / s.item(-1),
        ),
      ];
    }
    // A nonzero determinant can underflow. Detect a zero pivot during inversion.
    const y = x.astype("float64", false),
      { sign, rhs } = eliminate(y, identity(n));
    if (sign === 0) {
      return [asarray(Infinity)];
    }
    const inverse = new NDArray(rhs, y.shape);
    return [multiply(matrixNorm(y, p), matrixNorm(inverse, p))];
  })[0];
}
