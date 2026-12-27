import { asarray, type Input } from "./array.js";
import { dim } from "./layout.js";
export interface PrintOptions {
  precision?: number;
  separator?: string;
  threshold?: number;
  edgeitems?: number;
}
export function array2string(value: Input, options: PrintOptions = {}): string {
  const a = asarray(value);
  const {
    precision = 8,
    separator = " ",
    threshold = 1000,
    edgeitems = 3,
  } = options;
  if (dim(precision) > 100)
    throw new RangeError("Precision must be at most 100");
  dim(edgeitems);
  const compact = a.size > dim(threshold);
  if (!a.size) return "[]";
  function scalar(x: number) {
    if (a.dtype === "bool") return x ? "True" : "False";
    if (Number.isNaN(x)) return "nan";
    if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
    if (Object.is(x, -0)) return "-0";
    if (Number.isInteger(x) && Number.isSafeInteger(x)) return String(x);
    const magnitude = Math.abs(x);
    return magnitude >= 1e8 || magnitude < 1e-4
      ? x.toExponential(precision)
      : String(Number(x.toFixed(precision)));
  }
  // Keep inspection bounded for high-rank broadcast views with many short axes.
  let remaining = Math.max(1, threshold, 2 * edgeitems);
  function render(axis: number, offset: number): string {
    if (axis === a.ndim) {
      remaining--;
      return scalar(a.data[offset]);
    }
    const length = a.shape[axis],
      step = a.strides[axis],
      parts: string[] = [];
    const cut = compact && length > 2 * edgeitems;
    for (let j = 0; j < length; j++) {
      if (remaining <= 0) {
        parts.push("...");
        break;
      }
      if (cut && j === edgeitems) {
        parts.push("...");
        j = length - edgeitems;
        if (j === length) break;
      }
      parts.push(render(axis + 1, offset + j * step));
    }
    const between =
      axis === a.ndim - 1
        ? separator
        : separator.trimEnd() +
          "\n".repeat(a.ndim - axis - 1) +
          " ".repeat(axis + 1);
    return "[" + parts.join(between) + "]";
  }
  return render(0, a.offset);
}
