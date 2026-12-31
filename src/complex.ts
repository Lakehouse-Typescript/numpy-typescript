import {
  type NDArray,
  type Input,
  asarray,
  broadcast_arrays,
  zeros,
} from "./array.js";
import { type Shape, same, walk } from "./layout.js";
import { arctan2, hypot, negative } from "./math.js";
import type { BasicIndex } from "./indexing.js";
export type ComplexInput = Input | ComplexArray;
export class ComplexArray {
  readonly dtype = "complex128";
  readonly real: NDArray;
  readonly imag: NDArray;
  constructor(re: Input, im?: Input) {
    let a = asarray(re, "float64"),
      b = im === undefined ? zeros(a.shape) : asarray(im, "float64");
    if (!same(a.shape, b.shape)) {
      [a, b] = broadcast_arrays(a, b).map((v) => v.copy());
    }
    this.real = a;
    this.imag = b;
  }
  get shape() {
    return this.real.shape;
  }
  get size() {
    return this.real.size;
  }
  get ndim() {
    return this.real.ndim;
  }
  get T() {
    return new ComplexArray(this.real.T, this.imag.T);
  }
  get(...idx: number[]) {
    return { re: this.real.get(...idx), im: this.imag.get(...idx) };
  }
  item(...idx: number[]) {
    return { re: this.real.item(...idx), im: this.imag.item(...idx) };
  }
  copy() {
    return new ComplexArray(this.real.copy(), this.imag.copy());
  }
  reshape(shape: Shape, ...rest: number[]) {
    return new ComplexArray(
      this.real.reshape(shape, ...rest),
      this.imag.reshape(shape, ...rest),
    );
  }
  slice(...idx: BasicIndex[]) {
    return new ComplexArray(this.real.slice(...idx), this.imag.slice(...idx));
  }
  conj() {
    return new ComplexArray(this.real, negative(this.imag));
  }
  abs() {
    return hypot(this.real, this.imag);
  }
  angle() {
    return arctan2(this.imag, this.real);
  }
  add(other: ComplexInput) {
    const z = ascomplex(other);
    return new ComplexArray(this.real.add(z.real), this.imag.add(z.imag));
  }
  sub(other: ComplexInput) {
    const z = ascomplex(other);
    return new ComplexArray(this.real.sub(z.real), this.imag.sub(z.imag));
  }
  mul(other: ComplexInput) {
    if (!(other instanceof ComplexArray)) {
      return new ComplexArray(this.real.mul(other), this.imag.mul(other));
    }
    return new ComplexArray(
      this.real.mul(other.real).sub(this.imag.mul(other.imag)),
      this.real.mul(other.imag).add(this.imag.mul(other.real)),
    );
  }
  div(other: ComplexInput): ComplexArray {
    if (!(other instanceof ComplexArray)) {
      return new ComplexArray(this.real.div(other), this.imag.div(other));
    }
    return divideComplex(this, other);
  }
  matmul(other: ComplexInput) {
    const b = ascomplex(other);
    return new ComplexArray(
      this.real.matmul(b.real).sub(this.imag.matmul(b.imag)),
      this.real.matmul(b.imag).add(this.imag.matmul(b.real)),
    );
  }
}

// Keep the products, their sums and any cancellation in the normal range.
function safeFactor(x: number) {
  return x === 0 || (Math.abs(x) >= 2 ** -480 && Math.abs(x) <= 2 ** 500);
}

// Dekker's split recovers the rounding error in a product of two doubles.
function productError(a: number, b: number, product: number) {
  const u = (2 ** 27 + 1) * a,
    v = (2 ** 27 + 1) * b;
  const ah = u - (u - a),
    bh = v - (v - b);
  const al = a - ah,
    bl = b - bh;
  return ah * bh - product + ah * bl + al * bh + al * bl;
}

function sumProducts(a: number, b: number, c: number, d: number) {
  const x = a * b,
    y = c * d,
    sum = x + y;
  // Only recover low bits when cancellation costs at least four bits.
  if (Math.abs(sum) < Math.abs(x) / 16) {
    return sum + (productError(a, b, x) + productError(c, d, y));
  }
  return sum;
}

function exponent(x: number) {
  // log2 rounds MAX_VALUE to 1024. Zero has exponent -Infinity.
  return Math.min(1023, Math.floor(Math.log2(Math.abs(x))));
}

function divideExtreme(a: number, b: number, c: number, d: number) {
  if (![a, b, c, d].every(Number.isFinite)) {
    // Use the dominant divisor component for NumPy's signed zeros and NaNs.
    if (Math.abs(c) >= Math.abs(d)) {
      const r = d / c,
        den = c + d * r;
      return [(a + b * r) / den, (b - a * r) / den];
    }
    const r = c / d,
      den = d + c * r;
    return [(a * r + b) / den, (b * r - a) / den];
  }
  const pa = exponent(a),
    pb = exponent(b),
    pc = exponent(c),
    pd = exponent(d);
  const k = Math.max(pc, pd),
    scale = 2 ** k;
  const norm = (c / scale) ** 2 + (d / scale) ** 2;
  a /= 2 ** pa || 1;
  b /= 2 ** pb || 1;
  c /= 2 ** pc || 1;
  d /= 2 ** pd || 1;

  // Align each pair of products separately. A tiny component can still
  // contribute to the result when multiplied by a large component.
  function component(u: number, pu: number, v: number, pv: number) {
    const p = pa + pu,
      q = pb + pv,
      top = Math.max(p, q);
    if (top === -Infinity) {
      return a * u + b * v;
    }
    const value =
      sumProducts(a, u * 2 ** (p - top), b, v * 2 ** (q - top)) / norm;
    if (value === 0) {
      return value;
    }
    // Apply the scale in two steps when the power itself is out of range.
    const shift = top - 2 * k;
    const last = Math.max(-1022, Math.min(1023, shift));
    return value * 2 ** (shift - last) * 2 ** last;
  }
  return [component(c, pc, d, pd), component(-d, pd, c, pc)];
}

function divideComplex(x: ComplexArray, y: ComplexArray) {
  const parts = broadcast_arrays(x.real, x.imag, y.real, y.imag);
  const [ar, ai, br, bi] = parts,
    shape = ar.shape;
  const out = new ComplexArray(zeros(shape));
  if (!out.size) {
    return out;
  }
  const re = out.real.data,
    im = out.imag.data;
  const width = shape.at(-1) ?? 1;
  const [da, db, dc, dd] = parts.map((v) => v.strides.at(-1) ?? 0);
  walk(
    shape.slice(0, -1),
    parts.map((v) => v.strides),
    parts.map((v) => v.offset),
    (row, [p, q, r, s]) => {
      const end = (row + 1) * width;
      for (
        let i = row * width;
        i < end;
        i++, p += da, q += db, r += dc, s += dd
      ) {
        const a = ar.data[p],
          b = ai.data[q],
          c = br.data[r],
          d = bi.data[s];
        if (c === 0 && d === 0) {
          re[i] = a / 0;
          im[i] = b / 0;
        } else if (
          (c === 0 || d === 0) &&
          Number.isFinite(a) &&
          Number.isFinite(b) &&
          Number.isFinite(c) &&
          Number.isFinite(d)
        ) {
          // A real or imaginary divisor needs no intermediate products.
          re[i] = d === 0 ? a / c : b / d;
          im[i] = d === 0 ? b / c : -a / d;
        } else if (
          safeFactor(a) &&
          safeFactor(b) &&
          safeFactor(c) &&
          safeFactor(d)
        ) {
          const norm = c * c + d * d;
          re[i] = sumProducts(a, c, b, d) / norm;
          im[i] = sumProducts(a, -d, b, c) / norm;
        } else {
          [re[i], im[i]] = divideExtreme(a, b, c, d);
        }
      }
    },
  );
  return out;
}

export const complex = (real: Input, imag?: Input) =>
  new ComplexArray(real, imag);
export function ascomplex(value: ComplexInput) {
  return value instanceof ComplexArray ? value : new ComplexArray(value);
}
export const real = (a: ComplexInput) =>
  a instanceof ComplexArray ? a.real : asarray(a);
export const imag = (a: ComplexInput) =>
  a instanceof ComplexArray ? a.imag : zeros(asarray(a).shape);
export const angle = (a: ComplexInput) => ascomplex(a).angle();
export const conj = (a: ComplexInput) => ascomplex(a).conj();
export const conjugate = conj;
export function iscomplexobj(a: ComplexInput): a is ComplexArray {
  return a instanceof ComplexArray;
}
