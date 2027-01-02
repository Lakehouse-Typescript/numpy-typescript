import assert from "node:assert/strict";
import test from "node:test";
import { setxor1d } from "../dist/order.js";

test("setxor1d keeps one NaN per input and sorts exclusive values", () => {
  const result = setxor1d([[3, NaN], [NaN, 1]], [1, 2, NaN, 2]);
  assert.deepEqual([...result], [2, 3, NaN, NaN]);
});

test("setxor1d preserves the promoted dtype for empty results", () => {
  const result = setxor1d(new Int32Array([1, 1]), new Float64Array([1]));
  assert.equal(result.dtype, "float64");
  assert.deepEqual([...result], []);
});
