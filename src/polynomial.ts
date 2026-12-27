import { type Input, asarray, zeros } from "./array.js";
import { dim } from "./layout.js";
import { concatenate } from "./manipulation.js";
import { convolve } from "./signal.js";
import { lstsq, norm } from "./linalg.js";
function coefficients(value: Input) {
  const p = asarray(value);
  if (p.ndim !== 1)
    throw new RangeError("Expected polynomial coefficients in a vector");
  return p.astype("float64", false);
}
export function vander(value: Input, N?: number, increasing = false) {
  const x = coefficients(value),
    width = dim(N ?? x.size),
    out = zeros([x.size, width]);
  for (let i = 0; i < x.size; i++) {
    let power = 1;
    for (let j = 0; j < width; j++) {
      out.data[i * width + (increasing ? j : width - 1 - j)] = power;
      power *= x.item(i);
    }
  }
  return out;
}
/** Fit descending powers. Column scaling improves conditioning before the SVD solve. */
export function polyfit(
  value: Input,
  targets: Input,
  degree: number,
  rcond?: number | null,
  weights?: Input,
) {
  const x = coefficients(value),
    n = x.size;
  if (!n) throw new RangeError("Expected at least one sample");
  let a = vander(x, dim(degree) + 1),
    y = asarray(targets);
  if (y.shape[0] !== n || (y.ndim !== 1 && y.ndim !== 2))
    throw new RangeError("Expected one target row per sample");
  if (weights !== undefined) {
    const w = coefficients(weights);
    if (w.size !== n) throw new RangeError("Expected one weight per sample");
    a = a.mul(w.reshape(n, 1));
    y = y.mul(y.ndim === 1 ? w : w.reshape(n, 1));
  }
  const scale = norm(a, 2, 0).map((x) => x || 1);
  const [solution] = lstsq(a.div(scale), y, rcond ?? n * Number.EPSILON);
  return solution.div(y.ndim === 1 ? scale : scale.reshape(-1, 1));
}
export function polyval(p: Input, value: Input) {
  const a = coefficients(p),
    x = asarray(value);
  return x.map((v) => {
    let y = 0;
    for (let i = 0; i < a.size; i++) y = y * v + a.item(i);
    return y;
  });
}
export function polyder(p: Input, m = 1) {
  let a = coefficients(p).copy();
  dim(m);
  while (m-- > 0 && a.size)
    a = a.slice(":-1").map((x, i) => x * (a.size - 1 - i));
  return a;
}
export function polyint(p: Input, m = 1, k: Input = 0) {
  let a = coefficients(p).copy();
  dim(m);
  const c = asarray(k);
  if (c.ndim > 1 || (c.size !== 1 && c.size !== m))
    throw new RangeError("Expected one integration constant per order");
  for (let j = 0; j < m; j++)
    a = concatenate([
      a.map((x, i) => x / (a.size - i)),
      [c.item(c.size === 1 ? 0 : j)],
    ]);
  return a;
}
export function polyadd(left: Input, right: Input) {
  const a = coefficients(left),
    b = coefficients(right),
    n = Math.max(a.size, b.size),
    out = zeros(n);
  for (const x of [a, b])
    for (let i = 0; i < x.size; i++) out.data[n - x.size + i] += x.item(i);
  return out;
}
export const polysub = (a: Input, b: Input) =>
  polyadd(a, coefficients(b).mul(-1));
function trim(x: Input) {
  const a = coefficients(x);
  let start = 0;
  while (start < a.size - 1 && a.item(start) === 0) start++;
  return a.size ? a.slice({ start }) : zeros(1);
}
export const polymul = (a: Input, b: Input) => convolve(trim(a), trim(b));
export function polydiv(left: Input, right: Input) {
  const a = trim(left).copy(),
    b = trim(right);
  if (b.item(0) === 0) throw new RangeError("Zero divisor polynomial");
  const n = Math.max(0, a.size - b.size + 1),
    q = zeros(Math.max(1, n));
  for (let i = 0; i < n; i++) {
    const factor = a.data[i] / b.item(0);
    q.data[i] = factor;
    for (let j = 0; j < b.size; j++) a.data[i + j] -= factor * b.item(j);
  }
  return [q, trim(a.slice({ start: n })).copy()] as const;
}
export function poly(roots: Input) {
  let out = asarray([1]);
  for (const r of coefficients(roots)) out = polymul(out, [1, -r]);
  return out;
}
