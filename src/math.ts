import type { ComplexInput } from "./complex.js";
import {
  NDArray,
  asarray,
  zeros,
  broadcast_to,
  cast,
  type Input,
  type Scalar,
} from "./array.js";
import {
  type DType,
  broadcast_shapes,
  integer,
  promote_types,
  iinfo,
  same,
  walk,
} from "./layout.js";
import { nonzero } from "./indexing.js";
export const pi = Math.PI,
  e = Math.E,
  inf = Infinity,
  nan = NaN;
export function result_type(...values: (Input | DType)[]): DType {
  if (!values.length) throw new RangeError("Expected an operand");
  const strong = values.filter(
    (x) => typeof x !== "number" && typeof x !== "boolean",
  );
  if (!strong.length)
    return values.some((x) => typeof x === "number") ? "float64" : "bool";
  let dtype = strong.reduce<DType>(
    (dt, x) => promote_types(dt, typeof x === "string" ? x : asarray(x).dtype),
    "bool",
  );
  if (
    values.some(
      (x) =>
        typeof x === "number" && (dtype === "bool" || !Number.isInteger(x)),
    ) &&
    dtype !== "float32"
  )
    dtype = "float64";
  return dtype;
}
function floating(dtype: DType): DType {
  return dtype === "float32" ? "float32" : "float64";
}
type Mode =
  | "common"
  | "float"
  | "bool"
  | "bitwise"
  | "divide"
  | "subtract"
  | "integerQuotient"
  | "power"
  | "multiply";
function binary(fn: (x: number, y: number) => Scalar, mode: Mode = "common") {
  return function operation(left: Input, right: Input): NDArray {
    const a = asarray(left),
      b = asarray(right);
    const dt = result_type(
      typeof left === "number" ? left : a,
      typeof right === "number" ? right : b,
    );
    const isInt = dt.includes("int");
    if (mode === "bitwise" && !isInt && dt !== "bool")
      throw new TypeError("Expected integer operands");
    if (mode === "subtract" && dt === "bool")
      throw new TypeError("Cannot subtract boolean arrays");
    if (isInt && mode !== "bool" && mode !== "float" && mode !== "divide") {
      const { min, max } = iinfo(dt);
      for (const x of [left, right])
        if (typeof x === "number" && (x < min || x > max))
          throw new RangeError("Scalar out of bounds for " + dt);
    }
    const dtype =
      mode === "bool"
        ? "bool"
        : mode === "float" || mode === "divide"
          ? floating(dt)
          : (mode === "power" || mode === "integerQuotient") && dt === "bool"
            ? "int8"
            : dt;
    const shape = broadcast_shapes(a.shape, b.shape),
      out = zeros(shape, dtype);
    const f =
      mode === "multiply" && isInt
        ? Math.imul
        : mode === "power" && isInt
          ? integerPower
          : fn;
    // A number input owns its scalar buffer. Round it once before broadcasting.
    if (dt === "float32") {
      if (typeof left === "number") a.data[0] = Math.fround(left);
      if (typeof right === "number") b.data[0] = Math.fround(right);
    }
    const op =
      dtype === "bool" ? (x: number, y: number) => cast(f(x, y), "bool") : f;
    const x = a.data,
      y = b.data,
      z = out.data;
    function row(
      start: number,
      width: number,
      p: number,
      q: number,
      dp: number,
      dq: number,
    ) {
      const end = start + width;
      for (let i = start; i < end; i++, p += dp, q += dq)
        z[i] = Number(op(x[p], y[q]));
    }
    if (
      a.isContiguous &&
      b.isContiguous &&
      (a.size === 1 || a.size === out.size) &&
      (b.size === 1 || b.size === out.size)
    ) {
      const da = a.size === 1 ? 0 : 1,
        db = b.size === 1 ? 0 : 1;
      row(0, out.size, a.offset, b.offset, da, db);
    } else {
      const u = broadcast_to(a, shape),
        v = broadcast_to(b, shape);
      // Keep the innermost row in a simple loop, even for reversed or broadcast views.
      const width = shape.at(-1)!,
        du = u.strides.at(-1)!,
        dv = v.strides.at(-1)!;
      if (out.size)
        walk(
          shape.slice(0, -1),
          [u.strides, v.strides],
          [u.offset, v.offset],
          (i, [p, q]) => row(i * width, width, p, q, du, dv),
        );
    }
    return out;
  };
}
function integerPower(x: number, y: number) {
  if (y < 0) throw new RangeError("Integer exponent must be nonnegative");
  let result = 1;
  while (y) {
    if (y % 2) result = Math.imul(result, x);
    x = Math.imul(x, x);
    y = Math.floor(y / 2);
  }
  return result;
}
function unary(
  fn: (x: number) => Scalar,
  mode: "same" | "bool" | "float" = "float",
) {
  return (value: Input): NDArray => {
    const a = asarray(value);
    return a.map(
      fn,
      mode === "same" ? a.dtype : mode === "bool" ? "bool" : floating(a.dtype),
    );
  };
}
export const add = binary((x, y) => x + y),
  subtract = binary((x, y) => x - y, "subtract"),
  multiply = binary((x, y) => x * y, "multiply"),
  divide = binary((x, y) => x / y, "divide"),
  true_divide = divide;
function realPower(x: number, y: number) {
  return x === 1 || (x === -1 && Math.abs(y) === Infinity) ? 1 : x ** y;
}
export const power = binary(realPower, "power");
export function float_power(x: Input, y: Input) {
  return power(asarray(x, "float64"), asarray(y, "float64"));
}
function divmodScalar(x: number, y: number): [number, number] {
  if (y === 0) return [x / y, NaN];
  let rem = x % y,
    div = (x - rem) / y;
  if (rem !== 0 && rem < 0 !== y < 0) {
    rem += y;
    div--;
  }
  if (rem === 0) rem = y < 0 ? -0 : 0;
  let q = Math.floor(div);
  if (div - q > 0.5) q++;
  if (div === 0) q = 0 * (x / y);
  return [q, rem];
}
export const floor_divide = binary(
    (x, y) => divmodScalar(x, y)[0],
    "integerQuotient",
  ),
  remainder = binary((x, y) => divmodScalar(x, y)[1], "integerQuotient"),
  mod = remainder,
  fmod = binary((x, y) => x % y, "integerQuotient");
export const divmod = (a: Input, b: Input) =>
  [floor_divide(a, b), remainder(a, b)] as const;
export const maximum = binary(Math.max),
  minimum = binary(Math.min),
  fmax = binary((x, y) =>
    Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.max(x, y),
  ),
  fmin = binary((x, y) =>
    Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.min(x, y),
  );
export const equal = binary((x, y) => x === y, "bool"),
  not_equal = binary((x, y) => x !== y, "bool"),
  greater = binary((x, y) => x > y, "bool"),
  greater_equal = binary((x, y) => x >= y, "bool"),
  less = binary((x, y) => x < y, "bool"),
  less_equal = binary((x, y) => x <= y, "bool");
export const logical_and = binary((x, y) => x !== 0 && y !== 0, "bool"),
  logical_or = binary((x, y) => x !== 0 || y !== 0, "bool"),
  logical_xor = binary((x, y) => (x === 0) !== (y === 0), "bool"),
  logical_not = unary((x) => x === 0, "bool");
export const bitwise_and = binary((x, y) => x & y, "bitwise"),
  bitwise_or = binary((x, y) => x | y, "bitwise"),
  bitwise_xor = binary((x, y) => x ^ y, "bitwise");
export function invert(value: Input) {
  const a = asarray(value);
  if (a.dtype === "bool") return logical_not(a);
  iinfo(a.dtype);
  return a.map((x) => ~x, a.dtype);
}
export const bitwise_not = invert;
export const isnan = unary(Number.isNaN, "bool"),
  isfinite = unary(Number.isFinite, "bool"),
  isinf = unary((x) => Math.abs(x) === Infinity, "bool"),
  isposinf = unary((x) => x === Infinity, "bool"),
  isneginf = unary((x) => x === -Infinity, "bool"),
  signbit = unary((x) => x < 0 || Object.is(x, -0), "bool");
const realAbs = unary(Math.abs, "same");
export function abs(x: ComplexInput): NDArray {
  return typeof x === "object" && "abs" in x ? x.abs() : realAbs(x);
}
function signed(fn: (x: number) => number) {
  return (value: Input) => {
    const a = asarray(value);
    if (a.dtype === "bool") throw new TypeError("Expected a numeric dtype");
    return a.map(fn, a.dtype);
  };
}
export const absolute = abs,
  fabs = unary(Math.abs),
  negative = signed((x) => -x),
  positive = signed((x) => x),
  sign = signed(Math.sign);
export const square = (value: Input) => {
    const a = asarray(value);
    return a.dtype === "bool" ? a.astype("int8") : multiply(a, a);
  },
  sqrt = unary(Math.sqrt),
  cbrt = unary(Math.cbrt),
  reciprocal = (value: Input) => {
    const a = asarray(value);
    return a.map((x) => 1 / x, a.dtype === "bool" ? "int8" : a.dtype);
  };
export const exp = unary(Math.exp),
  expm1 = unary(Math.expm1),
  exp2 = unary((x) => 2 ** x),
  log = unary(Math.log),
  log2 = unary(Math.log2),
  log10 = unary(Math.log10),
  log1p = unary(Math.log1p);
export const logaddexp = binary(
  (x, y) =>
    x === y
      ? x + Math.LN2
      : Math.max(x, y) + Math.log1p(Math.exp(-Math.abs(x - y))),
  "float",
);
export const logaddexp2 = binary(
  (x, y) =>
    x === y
      ? x + 1
      : Math.max(x, y) + Math.log1p(2 ** -Math.abs(x - y)) / Math.LN2,
  "float",
);
export const sin = unary(Math.sin),
  cos = unary(Math.cos),
  tan = unary(Math.tan),
  arcsin = unary(Math.asin),
  arccos = unary(Math.acos),
  arctan = unary(Math.atan),
  arctan2 = binary(Math.atan2, "float"),
  hypot = binary(Math.hypot, "float");
export const sinh = unary(Math.sinh),
  cosh = unary(Math.cosh),
  tanh = unary(Math.tanh),
  arcsinh = unary(Math.asinh),
  arccosh = unary(Math.acosh),
  arctanh = unary(Math.atanh);
export const degrees = unary((x) => x * (180 / pi)),
  radians = unary((x) => x * (pi / 180)),
  deg2rad = radians,
  rad2deg = degrees;
export const sinc = unary((x) => (x === 0 ? 1 : Math.sin(x * pi) / (x * pi)));
export const floor = unary(Math.floor, "same"),
  ceil = unary(Math.ceil, "same"),
  trunc = unary(Math.trunc, "same"),
  fix = trunc;
function even(x: number) {
  const n = Math.round(x);
  return n - x === 0.5 && n % 2 !== 0 ? n - 1 : n;
}
export const rint = unary(even);
export function round(value: Input, decimals = 0) {
  const a = asarray(value),
    scale = 10 ** Math.abs(integer(decimals, "decimals"));
  if (decimals === 0) return a.map(even, a.dtype);
  return a.map(
    (x) => (decimals < 0 ? even(x / scale) * scale : even(x * scale) / scale),
    a.dtype,
  );
}
export const around = round;
export function clip(a: Input, lo: Input | null, hi: Input | null) {
  const input = asarray(a);
  if (input.dtype.includes("int")) {
    const { min, max } = iinfo(input.dtype);
    if (typeof lo === "number" && Number.isInteger(lo) && lo < min) lo = null;
    if (typeof hi === "number" && Number.isInteger(hi) && hi > max) hi = null;
  }
  const x = lo === null ? input : maximum(input, lo);
  return hi === null ? x.copy() : minimum(x, hi);
}
export function nan_to_num(
  value: Input,
  nan = 0,
  posinf?: number,
  neginf?: number,
) {
  const a = asarray(value),
    max = a.dtype === "float32" ? 3.4028234663852886e38 : Number.MAX_VALUE;
  return a.map(
    (x) =>
      Number.isNaN(x)
        ? nan
        : x === Infinity
          ? (posinf ?? max)
          : x === -Infinity
            ? (neginf ?? -max)
            : x,
    a.dtype,
  );
}
export function where(condition: Input): NDArray[];
export function where(condition: Input, x: Input, y: Input): NDArray;
export function where(condition: Input, x?: Input, y?: Input) {
  if (x === undefined && y === undefined) return nonzero(condition);
  if (x === undefined || y === undefined)
    throw new TypeError("Expected both choices");
  const dtype = result_type(x, y);
  const a = asarray(condition),
    b = asarray(x, typeof x === "number" ? dtype : undefined),
    c = asarray(y, typeof y === "number" ? dtype : undefined),
    s = broadcast_shapes(a.shape, b.shape, c.shape),
    out = zeros(s, dtype);
  const views = [a, b, c].map((v) => broadcast_to(v, s));
  walk(
    s,
    views.map((v) => v.strides),
    views.map((v) => v.offset),
    (i, [p, q, r]) => {
      out.data[i] = a.data[p] !== 0 ? b.data[q] : c.data[r];
    },
  );
  return out;
}
export function select(
  conditions: readonly Input[],
  choices: readonly Input[],
  otherwise: Input = 0,
) {
  if (!conditions.length || conditions.length !== choices.length)
    throw new RangeError("Expected one choice per condition");
  let out = asarray(otherwise);
  for (let i = conditions.length - 1; i >= 0; i--)
    out = where(conditions[i], choices[i], out);
  return out;
}
export function isclose(
  a: Input,
  b: Input,
  rtol = 1e-5,
  atol = 1e-8,
  equal_nan = false,
) {
  return binary(
    (x, y) =>
      x === y ||
      (equal_nan && Number.isNaN(x) && Number.isNaN(y)) ||
      (Number.isFinite(x) &&
        Number.isFinite(y) &&
        Math.abs(x - y) <= atol + rtol * Math.abs(y)),
    "bool",
  )(a, b);
}
export function allclose(
  a: Input,
  b: Input,
  rtol = 1e-5,
  atol = 1e-8,
  equal_nan = false,
) {
  return isclose(a, b, rtol, atol, equal_nan).data.every((x) => x !== 0);
}
export function array_equal(x: Input, y: Input, equal_nan = false) {
  const a = asarray(x),
    b = asarray(y);
  if (!same(a.shape, b.shape)) return false;
  for (let i = 0; i < a.size; i++) {
    const u = a.item(i),
      v = b.item(i);
    if (u !== v && !(equal_nan && Number.isNaN(u) && Number.isNaN(v)))
      return false;
  }
  return true;
}
export function array_equiv(a: Input, b: Input) {
  try {
    return equal(a, b).data.every((x) => x !== 0);
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}
