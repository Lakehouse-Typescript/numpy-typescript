import {
  NDArray,
  type Input,
  asarray,
  broadcast_arrays,
  zeros,
} from "./array.js";
import { type Shape, same } from "./layout.js";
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
    if (!same(a.shape, b.shape))
      [a, b] = broadcast_arrays(a, b).map((v) => v.copy());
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
    if (!(other instanceof ComplexArray))
      return new ComplexArray(this.real.mul(other), this.imag.mul(other));
    return new ComplexArray(
      this.real.mul(other.real).sub(this.imag.mul(other.imag)),
      this.real.mul(other.imag).add(this.imag.mul(other.real)),
    );
  }
  div(other: ComplexInput): ComplexArray {
    if (!(other instanceof ComplexArray))
      return new ComplexArray(this.real.div(other), this.imag.div(other));
    const scale = other.abs(),
      unit = other.conj().div(scale);
    return this.mul(unit).div(scale);
  }
  matmul(other: ComplexInput) {
    const b = ascomplex(other);
    return new ComplexArray(
      this.real.matmul(b.real).sub(this.imag.matmul(b.imag)),
      this.real.matmul(b.imag).add(this.imag.matmul(b.real)),
    );
  }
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
