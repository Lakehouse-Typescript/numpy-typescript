import assert from "node:assert/strict";
import test from "node:test";
import { asarray, lexsort, unique } from "../dist/index.js";

test("lexsort returns a scalar zero for scalar keys", () => {
  const result = lexsort([3, 1]);
  assert.deepEqual(result.shape, []);
  assert.equal(result.item(), 0);
});

test("unique respects contiguous slice bounds and dtype", () => {
  const a = asarray(new Float32Array([9, 2, NaN, 2, 1, 8])).slice("1:5");
  const result = unique(a);
  assert.equal(result.dtype, "float32");
  assert.deepEqual([...result], [1, 2, NaN]);
});
