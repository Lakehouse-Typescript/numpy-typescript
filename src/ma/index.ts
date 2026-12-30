import { NDArray, scalarCast } from "../array.js";
import type { BasicIndex } from "../indexing.js";
import { same, type DType, type TypedArray } from "../layout.js";
import { logical_not } from "../math.js";
import { sum, type Reduction } from "../reduce.js";
import { arrowView, type ArrowVector } from "./arrow.js";

export type { ArrowVector } from "./arrow.js";

/** A packed, row-major array with one mask byte per element. One means missing. */
export interface MaskedView {
  readonly shape: readonly number[];
  readonly data: TypedArray;
  readonly mask: Uint8Array;
  readonly dtype?: DType;
}

/** A numeric array with a separate boolean mask in logical coordinates. */
export class MaskedArray {
  constructor(
    readonly data: NDArray,
    readonly mask: NDArray,
  ) {
    if (mask.dtype !== "bool" || !same(mask.shape, data.shape)) {
      throw new TypeError("Expected a boolean mask matching the data shape");
    }
  }

  get shape() {
    return this.data.shape;
  }

  get dtype() {
    return this.data.dtype;
  }

  get size() {
    return this.data.size;
  }

  get T() {
    return new MaskedArray(this.data.T, this.mask.T);
  }

  slice(...indices: BasicIndex[]) {
    return new MaskedArray(
      this.data.slice(...indices),
      this.mask.slice(...indices),
    );
  }

  get(...indices: number[]): number | null {
    return this.mask.get(...indices) ? null : this.data.get(...indices);
  }

  filled(value: number): NDArray {
    const fill = scalarCast(value, this.dtype);
    const result = this.data.copy();
    const mask = this.mask.toTypedArray();
    for (let i = 0; i < mask.length; i++) {
      if (mask[i]) {
        result.data[i] = fill;
      }
    }
    return result;
  }

  count(axis: Reduction = null, keepdims = false): NDArray {
    return sum(logical_not(this.mask), axis, keepdims);
  }

  private aggregate(axis: Reduction, keepdims: boolean, average: boolean) {
    const counts = this.count(axis, keepdims);
    const totals = sum(this.filled(0), axis, keepdims);
    const invalid = new Uint8Array(totals.size);
    for (let i = 0; i < totals.size; i++) {
      const n = counts.data[i];
      const value = totals.data[i];
      if (average && n) {
        counts.data[i] = value / n;
      }
      // NumPy masks invalid vector quotients and keeps IEEE scalar results.
      if (!n || (average && totals.ndim > 0 && !Number.isFinite(value))) {
        invalid[i] = 1;
      }
    }
    return new MaskedArray(
      average ? counts : totals,
      new NDArray(invalid, totals.shape, "bool"),
    );
  }

  sum(axis: Reduction = null, keepdims = false) {
    return this.aggregate(axis, keepdims, false);
  }

  mean(axis: Reduction = null, keepdims = false) {
    return this.aggregate(axis, keepdims, true);
  }
}

/** Wrap data and mask buffers supplied by a frame or worker. */
export function fromView(view: MaskedView): MaskedArray {
  const { data, shape, mask, dtype } = view;
  if ("strides" in view || "offset" in view || !Array.isArray(shape)) {
    throw new TypeError("Expected a packed masked view");
  }
  const values = new NDArray(data, shape, dtype);
  if (
    values.size !== data.length ||
    !(mask instanceof Uint8Array) ||
    mask.length !== data.length
  ) {
    throw new RangeError("Expected one value and mask byte per element");
  }
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] > 1) {
      throw new RangeError("Mask bytes must be zero or one");
    }
  }
  return new MaskedArray(values, new NDArray(mask, shape, "bool"));
}

/** Interpret a numeric Arrow vector, expanding parent and child nulls into one cell mask. */
export function fromArrow(
  vector: ArrowVector,
  { copy = false }: { copy?: boolean } = {},
): MaskedArray {
  const { data, mask } = arrowView(vector, copy);
  return new MaskedArray(data, mask);
}

export interface ArrowBuffers {
  readonly type: DType;
  readonly length: number;
  readonly data: TypedArray;
  readonly nullCount: number;
  readonly nullBitmap?: Uint8Array;
}

/** Pack one logical column for arrow-typescript's vectorFromBuffers. */
export function toArrowBuffers(array: MaskedArray): ArrowBuffers {
  if (array.shape.length !== 1) {
    throw new TypeError("Expected a one-dimensional masked column");
  }
  const { size: length, dtype: type } = array;
  const values = array.data.toTypedArray();
  const mask = array.mask.toTypedArray();
  const nullBitmap = new Uint8Array(Math.ceil(length / 8));
  const data = type === "bool" ? new Uint8Array(nullBitmap.length) : values;
  let nullCount = 0;
  for (let i = 0; i < length; i++) {
    if (mask[i]) {
      nullCount++;
      values[i] = 0;
    } else {
      const bit = 1 << (i & 7);
      nullBitmap[i >>> 3] |= bit;
      if (type === "bool" && values[i]) {
        data[i >>> 3] |= bit;
      }
    }
  }
  return { type, length, data, nullCount, ...(nullCount && { nullBitmap }) };
}
