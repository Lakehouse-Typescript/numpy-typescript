import { NDArray } from "./array.js";
import type { DType, TypedArray } from "./layout.js";

/** Strides and offset are in elements, relative to the provided typed array. */
export interface ArrayView {
  readonly data: TypedArray;
  readonly shape: readonly number[];
  readonly strides?: readonly number[];
  readonly offset?: number;
  readonly dtype?: DType;
  readonly writable?: boolean;
}

/** A standalone row-major buffer with its logical shape and dtype. */
export interface PackedView {
  readonly data: ReturnType<NDArray["toTypedArray"]>;
  readonly shape: readonly number[];
  readonly dtype: DType;
}

/** Share the supplied storage by default. Set copy to own an independent array. */
export function fromView(
  input: ArrayView,
  { copy = false }: { copy?: boolean } = {},
): NDArray {
  if (typeof copy !== "boolean")
    throw new TypeError("Expected a boolean copy option");
  if (input instanceof NDArray) return copy ? input.copy() : input;
  const { data, shape, strides, offset, dtype, writable = true } = input;
  if (!Array.isArray(shape)) throw new TypeError("Expected a shape array");
  if (strides !== undefined && !Array.isArray(strides))
    throw new TypeError("Expected a stride array");
  if (typeof writable !== "boolean")
    throw new TypeError("Expected a boolean writable flag");
  const view = new NDArray(data, shape, dtype, strides, offset, writable);
  return copy ? view.copy() : view;
}

/** Share storage and layout with a consumer that reads a plain strided buffer. */
export function toView(input: ArrayView): Required<ArrayView> {
  const { data, shape, strides, offset, dtype, writable } = fromView(input);
  return { data, shape, strides, offset, dtype, writable };
}

/** Copy only the logical elements into a buffer ready for worker transfer. */
export function packView(input: ArrayView): PackedView {
  const view = fromView(input);
  return { data: view.toTypedArray(), shape: view.shape, dtype: view.dtype };
}
