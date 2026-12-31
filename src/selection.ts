import type { NDArray } from "./array.js";
import type { TypedArray } from "./layout.js";

export function insertionIndex(a: NDArray, right: boolean) {
  const { data, offset, size } = a,
    step = a.strides[0];
  function before(i: number, x: number) {
    const key = data[offset + i * step];
    // NaNs sort last. A numeric query never advances past a NaN key.
    return (
      (right ? key <= x : key < x) ||
      (Number.isNaN(x) && (right || !Number.isNaN(key)))
    );
  }
  if (step === 0) {
    return (x: number) => (size && before(0, x) ? size : 0);
  }

  // Nearby queries often stay in the same interval or cross just one key.
  // Check its boundaries, then binary search the remaining range for jumps.
  let last = 0;
  return (x: number) => {
    let lo = 0,
      hi = size;
    if (last > 0 && !before(last - 1, x)) {
      hi = last - 1;
      if (hi === 0 || before(hi - 1, x)) {
        last = hi;
        return last;
      }
    } else if (last < size && before(last, x)) {
      lo = last + 1;
      if (lo === size || !before(lo, x)) {
        last = lo;
        return last;
      }
    } else {
      return last;
    }
    while (lo < hi) {
      // The unsigned shift is safe only when lo + hi fits in 32 bits.
      const mid =
        size <= 0x7fffffff ? (lo + hi) >>> 1 : lo + Math.floor((hi - lo) / 2);
      if (before(mid, x)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    last = lo;
    return last;
  };
}

// Partition the private copy into values below, equal to and above the pivot.
function partition(
  values: Float64Array,
  low: number,
  high: number,
  pivot: number,
) {
  let left = low,
    right = high,
    i = low;
  while (i < right) {
    const x = values[i];
    if (x < pivot) {
      values[i++] = values[left];
      values[left++] = x;
    } else if (x > pivot) {
      values[i] = values[--right];
      values[right] = x;
    } else {
      i++;
    }
  }
  return [left, right] as const;
}

// Keep the median's original pivot and tie order, including for signed zero.
export function middle(group: Float64Array, count: number) {
  const mid = Math.floor(count / 2);
  let low = 0,
    high = count,
    budget = 4 * count;
  while (high - low > 1) {
    budget -= high - low;
    if (budget < 0) {
      group.subarray(0, count).sort((x, y) => x - y);
      break;
    }
    const pivot = group[Math.floor((low + high) / 2)];
    const [left, right] = partition(group, low, high, pivot);
    if (mid < left) {
      high = left;
    } else if (mid >= right) {
      low = right;
    } else {
      break;
    }
  }
  const upper = group[mid];
  if (count % 2) {
    return upper;
  }
  let lower = group[0];
  for (let i = 1; i < mid; i++) {
    lower = Math.max(lower, group[i]);
  }
  const sum = lower + upper;
  return Number.isFinite(sum) ? sum / 2 : lower / 2 + upper / 2;
}

const smallSlice = 32;

// Three-way partitioning can repeatedly move a sorted tail out of order.
// Check for either direction first. Unordered data usually fails in a few steps.
function orderMonotone(values: Float64Array, count: number) {
  let ascending = true,
    descending = true;
  for (let i = 1; i < count; i++) {
    if (values[i - 1] > values[i]) {
      ascending = false;
    } else if (values[i - 1] < values[i]) {
      descending = false;
    }
    if (!ascending && !descending) {
      return false;
    }
  }
  if (!ascending) {
    values.subarray(0, count).reverse();
  }
  return true;
}

function preferSort(length: number, ranks: number) {
  return length <= smallSlice || ranks * 4 >= length;
}

// Recurse only into partitions that contain a requested rank. Limit depth
// for uneven splits and switch to native sorting for small or dense ranges.
function selectRanks(
  values: Float64Array,
  low: number,
  high: number,
  ranks: Float64Array,
  first: number,
  end: number,
  depth: number,
) {
  if (first === end || high - low <= 1) {
    return;
  }
  if (!depth || preferSort(high - low, end - first)) {
    values.subarray(low, high).sort();
    return;
  }
  const a = values[low],
    b = values[Math.floor((low + high) / 2)],
    c = values[high - 1];
  const pivot = Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
  const [left, right] = partition(values, low, high, pivot);
  let next = first;
  while (next < end && ranks[next] < left) {
    next++;
  }
  selectRanks(values, low, left, ranks, first, next, depth - 1);
  while (next < end && ranks[next] < right) {
    next++;
  }
  selectRanks(values, right, high, ranks, next, end, depth - 1);
}

export function rankSelector(levels: TypedArray, length: number) {
  // Each interpolation needs at most two neighbors. Reuse the same plan
  // across slices unless skipping NaNs changes the number of valid values.
  const ranks = preferSort(length, levels.length * 2)
    ? null
    : new Float64Array(levels.length * 2);
  const depth = 2 * Math.ceil(Math.log2(length));
  let previous = 0;
  return (values: Float64Array, count: number) => {
    if (count < 2 || (count > smallSlice && orderMonotone(values, count))) {
      return;
    }
    if (!ranks || preferSort(count, ranks.length)) {
      const slice = count === length ? values : values.subarray(0, count);
      slice.sort();
      return;
    }
    if (previous !== count) {
      for (let i = 0; i < levels.length; i++) {
        const t = levels[i] * (count - 1);
        ranks[2 * i] = Math.floor(t);
        ranks[2 * i + 1] = Math.ceil(t);
      }
      ranks.sort();
      previous = count;
    }
    selectRanks(values, 0, count, ranks, 0, ranks.length, depth);
  };
}
