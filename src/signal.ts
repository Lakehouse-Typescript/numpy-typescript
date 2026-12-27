import { asarray, zeros, type Input } from "./array.js";
import { result_type } from "./math.js";
import { integer } from "./layout.js";
type Mode = "valid" | "same" | "full";
function convolution(x: Input, y: Input, mode: Mode, correlate: boolean) {
  const a = asarray(x),
    b = asarray(y);
  if (a.ndim !== 1 || b.ndim !== 1 || !a.size || !b.size)
    throw new RangeError("Expected two nonempty vectors");
  if (!["valid", "same", "full"].includes(mode))
    throw new RangeError("Unknown convolution mode");
  const m = a.size,
    n = b.size,
    small = Math.min(m, n),
    large = Math.max(m, n);
  const count =
    mode === "full" ? m + n - 1 : mode === "same" ? large : large - small + 1;
  const start =
    mode === "valid"
      ? small - 1
      : mode === "full"
        ? 0
        : correlate && m < n
          ? Math.floor(m / 2)
          : Math.floor((small - 1) / 2);
  const out = zeros(count, result_type(a, b)),
    int = out.dtype.includes("int");
  for (let i = 0; i < count; i++) {
    let v = 0;
    const k = start + i;
    for (let j = Math.max(0, k - n + 1); j <= Math.min(k, m - 1); j++) {
      const u = a.data[a.offset + j * a.strides[0]],
        w =
          b.data[b.offset + (correlate ? n - 1 - k + j : k - j) * b.strides[0]];
      v += int ? Math.imul(u, w) : u * w;
    }
    out.data[i] = out.dtype === "bool" ? Number(!!v) : v;
  }
  return out;
}
export const convolve = (a: Input, v: Input, mode: Mode = "full") =>
  convolution(a, v, mode, false);
export const correlate = (a: Input, v: Input, mode: Mode = "valid") =>
  convolution(a, v, mode, true);
function window(fn: (t: number) => number) {
  return (n: number) =>
    zeros(Math.max(0, integer(n))).map((_, i) =>
      n === 1 ? 1 : fn(i / (n - 1)),
    );
}
export const hanning = window((t) => 0.5 - 0.5 * Math.cos(2 * Math.PI * t)),
  hamming = window((t) => 0.54 - 0.46 * Math.cos(2 * Math.PI * t)),
  blackman = window(
    (t) =>
      0.42 - 0.5 * Math.cos(2 * Math.PI * t) + 0.08 * Math.cos(4 * Math.PI * t),
  ),
  bartlett = window((t) => 1 - Math.abs(2 * t - 1));
