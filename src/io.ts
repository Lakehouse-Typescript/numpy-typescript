import { NDArray, asarray, zeros, type Input } from "./array.js";
import { ComplexArray, type ComplexInput } from "./complex.js";
import {
  type DType,
  type DTypeLike,
  type Shape,
  cStrides,
  walk,
  dim,
  dims,
  product,
  itemsize,
} from "./layout.js";
export type Bytes = ArrayBuffer | Uint8Array;
const magic = [0x93, 78, 85, 77, 80, 89];
const codes = {
  float64: "<f8",
  float32: "<f4",
  int32: "<i4",
  int16: "<i2",
  int8: "|i1",
  uint32: "<u4",
  uint16: "<u2",
  uint8: "|u1",
  bool: "|b1",
} as const;
const writeCodes = {
  ...codes,
  int64: "<i8",
  uint64: "<u8",
  complex128: "<c16",
};
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
function bytes(input: Bytes) {
  return input instanceof Uint8Array
    ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
    : new Uint8Array(input);
}
function swap(data: Uint8Array, width: number) {
  for (let i = 0; i < data.length; i += width)
    data.subarray(i, i + width).reverse();
}
/** Exact 64-bit integer storage in row-major order for NPY interchange. */
export class NpyIntegerArray {
  readonly shape: readonly number[];
  readonly dtype: "int64" | "uint64";
  get nbytes() {
    return this.data.byteLength;
  }
  constructor(
    readonly data: BigInt64Array | BigUint64Array,
    shape: Shape = [data.length],
  ) {
    if (!(data instanceof BigInt64Array || data instanceof BigUint64Array))
      throw new TypeError("Expected a signed or unsigned bigint typed array");
    this.shape = Object.freeze(dims(shape));
    if (product(this.shape) !== data.length)
      throw new RangeError("Integer storage length must match shape");
    this.dtype = data instanceof BigInt64Array ? "int64" : "uint64";
  }
}
export interface NpyLoadOptions {
  /** Keep i8/u8 values as bigint typed arrays, including values outside the safe number range. */
  integers?: "number" | "bigint";
}

export function save(
  value: ComplexInput | NpyIntegerArray | BigInt64Array | BigUint64Array,
): Uint8Array {
  const a =
    value instanceof ComplexArray || value instanceof NpyIntegerArray
      ? value
      : value instanceof BigInt64Array || value instanceof BigUint64Array
        ? new NpyIntegerArray(value)
        : asarray(value);
  const shape =
    "(" + a.shape.join(", ") + (a.shape.length === 1 ? "," : "") + ")";
  const descr = writeCodes[a.dtype];
  const metadata =
    "{'descr': '" +
    descr +
    "', 'fortran_order': False, 'shape': " +
    shape +
    ", }";
  const offset = Math.ceil((11 + metadata.length) / 64) * 64;
  const out = new Uint8Array(
    offset + (a instanceof ComplexArray ? 16 * a.size : a.nbytes),
  );
  out.set([...magic, 1, 0]);
  new DataView(out.buffer).setUint16(8, offset - 10, true);
  out.set(new TextEncoder().encode(metadata.padEnd(offset - 11) + "\n"), 10);
  if (a instanceof ComplexArray) {
    const view = new DataView(out.buffer, offset);
    for (let i = 0; i < a.size; i++) {
      view.setFloat64(i * 16, a.real.item(i), true);
      view.setFloat64(i * 16 + 8, a.imag.item(i), true);
    }
  } else {
    const storage =
      a instanceof NpyIntegerArray
        ? a.data
        : a.isContiguous
          ? a.data.subarray(a.offset, a.offset + a.size)
          : a.toTypedArray();
    out.set(
      new Uint8Array(storage.buffer, storage.byteOffset, storage.byteLength),
      offset,
    );
    if (!littleEndian && storage.BYTES_PER_ELEMENT > 1)
      swap(out.subarray(offset), storage.BYTES_PER_ELEMENT);
  }
  return out;
}
function header(b: Uint8Array) {
  if (b.length < 10 || !magic.every((v, i) => v === b[i]))
    throw new TypeError("Invalid NPY signature");
  const major = b[6],
    pos = major === 1 ? 10 : 12;
  if (![1, 2, 3].includes(major) || b[7] !== 0 || b.length < pos)
    throw new TypeError("Unknown NPY version");
  const view = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const size = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  if (
    !size ||
    size > 65536 ||
    pos + size > b.length ||
    b[pos + size - 1] !== 10
  )
    throw new RangeError("Invalid NPY header length");
  const text = new TextDecoder("utf-8", { fatal: true })
    .decode(b.subarray(pos, pos + size))
    .trim();
  // Parse just the three literal fields of an unstructured numerical array.
  if (!text.startsWith("{") || !text.endsWith("}"))
    throw new TypeError("Invalid NPY header");
  const fields = new Map<string, string>();
  let rest = text.slice(1, -1).trim();
  while (rest) {
    const match =
      /^(['"])(descr|fortran_order|shape)\1\s*:\s*('[^']*'|"[^"]*"|True|False|\([^()]*\))\s*(?:,|$)/.exec(
        rest,
      );
    if (!match || fields.has(match[2]))
      throw new TypeError("Invalid NPY header field");
    fields.set(match[2], match[3]);
    rest = rest.slice(match[0].length).trim();
  }
  const descr = fields.get("descr") ?? "",
    order = fields.get("fortran_order"),
    shape = fields.get("shape") ?? "";
  const code = /^['"]([<>|=])([fiucb]\d+)['"]$/.exec(descr);
  if (
    !code ||
    !["True", "False"].includes(order ?? "") ||
    !/^\(\s*(?:\d+\s*,\s*)*(?:\d+\s*)?\)$/.test(shape)
  )
    throw new TypeError("Expected a numeric NPY array");
  const s = dims(
    shape
      .slice(1, -1)
      .split(",")
      .map((x) => x.trim())
      .filter(Boolean)
      .map(Number),
  );
  return {
    shape: s,
    fortran: order === "True",
    kind: code[2],
    little: code[1] === "=" ? littleEndian : code[1] !== ">",
    offset: pos + size,
  };
}
function half(word: number) {
  const sign = word & 32768 ? -1 : 1,
    e = (word >>> 10) & 31,
    m = word & 1023;
  return (
    sign *
    (e === 31
      ? m
        ? NaN
        : Infinity
      : e === 0
        ? m * 2 ** -24
        : (1 + m / 1024) * 2 ** (e - 15))
  );
}
export function load(
  input: Bytes,
  options?: { integers?: "number" },
): NDArray | ComplexArray;
export function load(
  input: Bytes,
  options: NpyLoadOptions,
): NDArray | ComplexArray | NpyIntegerArray;
export function load(
  input: Bytes,
  { integers = "number" }: NpyLoadOptions = {},
): NDArray | ComplexArray | NpyIntegerArray {
  if (integers !== "number" && integers !== "bigint")
    throw new TypeError("Expected number or bigint for NPY integers");
  const b = bytes(input),
    { shape, fortran, kind, little, offset } = header(b),
    n = product(shape);
  const dt = (Object.keys(codes) as DType[]).find(
    (k) => codes[k].slice(1) === kind,
  );
  if (!dt && !["f2", "i8", "u8", "c8", "c16"].includes(kind))
    throw new TypeError("Unsupported NPY dtype " + kind);
  const width = Number(kind.slice(1));
  if (n * width !== b.length - offset)
    throw new RangeError("NPY payload length does not match shape");
  const payload = b.subarray(offset),
    v = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  if (integers === "bigint" && (kind === "i8" || kind === "u8")) {
    const data = kind === "i8" ? new BigInt64Array(n) : new BigUint64Array(n);
    if (fortran && shape.length > 1 && n) {
      const strides = cStrides(shape.slice().reverse()).reverse();
      walk(shape, [strides], [0], (i, [source]) => {
        data[i] =
          kind === "i8"
            ? v.getBigInt64(source * 8, little)
            : v.getBigUint64(source * 8, little);
      });
    } else {
      const dst = new Uint8Array(data.buffer);
      dst.set(payload);
      if (little !== littleEndian) swap(dst, 8);
    }
    return new NpyIntegerArray(data, shape);
  }
  const layout = (a: NDArray) =>
    fortran && shape.length > 1
      ? a.reshape(shape.slice().reverse()).T
      : a.reshape(shape);
  if (kind === "c8" || kind === "c16") {
    const re = zeros(n),
      im = zeros(n);
    const get =
      width === 8
        ? (i: number) => v.getFloat32(i, little)
        : (i: number) => v.getFloat64(i, little);
    for (let i = 0; i < n; i++) {
      re.data[i] = get(i * width);
      im.data[i] = get(i * width + width / 2);
    }
    return new ComplexArray(layout(re), layout(im));
  }
  const out = zeros(n, dt);
  if (dt) {
    const dst = new Uint8Array(out.data.buffer);
    dst.set(payload);
    if (itemsize(dt) > 1 && little !== littleEndian) swap(dst, width);
    if (dt === "bool")
      for (let i = 0; i < n; i++) dst[i] = Number(dst[i] !== 0);
  } else
    for (let i = 0; i < n; i++) {
      if (kind === "f2") out.data[i] = half(v.getUint16(i * 2, little));
      else {
        const x = Number(
          kind === "i8"
            ? v.getBigInt64(i * 8, little)
            : v.getBigUint64(i * 8, little),
        );
        if (!Number.isSafeInteger(x))
          throw new RangeError(
            "64-bit integer exceeds exact JavaScript number range",
          );
        out.data[i] = x;
      }
    }
  return layout(out);
}
export const saveNpy = save,
  loadNpy = load;
export interface TextOptions {
  delimiter?: string;
  comments?: string;
  skiprows?: number;
  dtype?: DTypeLike;
  ndmin?: 0 | 1 | 2;
}
export function loadtxt(source: string, options: TextOptions = {}) {
  const { delimiter, comments = "#", skiprows = 0, dtype, ndmin = 0 } = options;
  const rows: number[][] = [];
  if (delimiter === "") throw new RangeError("Expected a delimiter");
  for (const line of source.split(/\r?\n/).slice(dim(skiprows))) {
    const text = (comments ? line.split(comments)[0] : line).trim();
    if (!text) continue;
    const values = text.split(delimiter ?? /\s+/).map((raw) => {
      const s = raw.trim();
      if (/^[+-]?nan$/i.test(s)) return NaN;
      if (/^[+-]?inf(inity)?$/i.test(s))
        return s[0] === "-" ? -Infinity : Infinity;
      if (!s || Number.isNaN(Number(s)))
        throw new TypeError("Invalid numeric field " + s);
      return Number(s);
    });
    rows.push(values);
  }
  const a = rows.length ? asarray(rows, dtype) : zeros([0, 1], dtype);
  if (ndmin === 2) return a;
  return ndmin === 1 && a.size === 1 ? a.reshape(1) : a.squeeze();
}
export function savetxt(
  value: Input,
  {
    delimiter = " ",
    header = "",
    comments = "# ",
  }: { delimiter?: string; header?: string; comments?: string } = {},
) {
  const a = asarray(value);
  if (a.ndim !== 1 && a.ndim !== 2)
    throw new RangeError("Expected a vector or matrix");
  const b = a.ndim === 1 ? a.reshape(-1, 1) : a,
    lines = header ? header.split("\n").map((s) => comments + s) : [];
  for (let i = 0; i < b.shape[0]; i++)
    lines.push(
      Array.from(b.slice(i), (x) => (Object.is(x, -0) ? "-0" : String(x))).join(
        delimiter,
      ),
    );
  return lines.length ? lines.join("\n") + "\n" : "";
}
