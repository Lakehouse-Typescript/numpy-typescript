import { NDArray } from "../array.js";
import {
  allocate,
  dim,
  dtypeName,
  integer,
  product,
  storage,
  type DType,
  type TypedArray,
} from "../layout.js";

/** Physical vector layout exposed by arrow-typescript. */
export interface ArrowVector {
  readonly type: unknown;
  readonly length: number;
  readonly offset: number;
  readonly nullCount: number;
  readonly buffers: readonly Uint8Array[];
  readonly children: readonly ArrowVector[];
  get(index: number): unknown;
  isValid(index: number): boolean;
}

function column(vector: ArrowVector) {
  const rows = dim(vector.length);
  const type = vector.type;
  if (
    typeof type === "object" &&
    type &&
    "kind" in type &&
    type.kind === "fixedSizeList" &&
    "size" in type &&
    typeof type.size === "number"
  ) {
    const width = dim(type.size);
    const values = vector.children[0];
    const start = product([dim(vector.offset), width]);
    if (!values || start + product([rows, width]) > values.length) {
      throw new RangeError("Arrow fixed-size list exceeds its child");
    }
    return { values, start, shape: [rows, width], width };
  }
  return { values: vector, start: 0, shape: [rows], width: 1 };
}

function readValues(
  values: ArrowVector,
  start: number,
  shape: number[],
  copy: boolean,
) {
  const count = product(shape);
  const type = values.type;
  if (typeof type !== "string") {
    throw new TypeError("Expected a numeric Arrow column");
  }
  const dtype = dtypeName(type === "float16" ? "float32" : (type as DType));
  if (dtype === "bool" || type === "float16") {
    const data = allocate(dtype, count);
    for (let i = 0; i < count; i++) {
      data[i] = Number(values.get(start + i));
    }
    return new NDArray(data, shape, dtype);
  }
  const raw = values.buffers[1];
  const Storage: new (
    buffer: ArrayBufferLike,
    offset: number,
    count: number,
  ) => TypedArray = storage[dtype];
  const bytes = storage[dtype].BYTES_PER_ELEMENT;
  const first = integer((dim(values.offset) + start) * bytes);
  const last = integer(first + count * bytes);
  if (!(raw instanceof Uint8Array) || last > raw.byteLength) {
    throw new RangeError("Arrow values exceed their buffer");
  }
  const aligned = (raw.byteOffset + first) % bytes === 0;
  const source = raw.subarray(first, last);
  const packed = copy || !aligned ? new Uint8Array(source) : source;
  const data = new Storage(packed.buffer, packed.byteOffset, count);
  return new NDArray(data, shape, dtype, undefined, 0, packed !== source);
}

export function arrowView(vector: ArrowVector, copy: boolean) {
  if (typeof copy !== "boolean") {
    throw new TypeError("Expected a boolean copy option");
  }
  const { values, start, shape, width } = column(vector);
  const data = readValues(values, start, shape, copy);
  const bytes = new Uint8Array(data.size);
  if (values.nullCount) {
    const validity = values.buffers[0];
    const offset = dim(values.offset) + start;
    if (!validity || validity.length < Math.ceil((offset + data.size) / 8)) {
      throw new RangeError("Arrow validity exceeds its bitmap");
    }
    // Arrow stores valid bits least significant first, NumPy stores missing bytes.
    for (let i = 0, bit = offset; i < data.size; i++, bit++) {
      bytes[i] = 1 - ((validity[bit >>> 3] >>> (bit & 7)) & 1);
    }
  }
  if (vector !== values && vector.nullCount) {
    for (let row = 0; row < vector.length; row++) {
      if (!vector.isValid(row)) {
        bytes.fill(1, row * width, (row + 1) * width);
      }
    }
  }
  return { data, mask: new NDArray(bytes, shape, "bool") };
}
