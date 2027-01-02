import assert from "node:assert/strict";
import test from "node:test";
import { broadcast_to, count_nonzero } from "../dist/index.js";

test("count_nonzero widens by reduced length and counts broadcast copies", () => {
  const n = 2 ** 31;
  const x = broadcast_to([0, NaN, -2], [n, 3]);
  const counts = count_nonzero(x, 0, true);
  assert.deepEqual(counts.shape, [1, 3]);
  assert.equal(counts.dtype, "float64");
  assert.deepEqual([...counts], [0, n, n]);
  assert.equal(count_nonzero(x).item(), 2 * n);
  const limit = count_nonzero(broadcast_to(1, [n - 1]));
  assert.equal(limit.dtype, "int32");
  assert.equal(limit.item(), n - 1);
});

test("count_nonzero preserves unreduced broadcasts and empty slices", () => {
  const x = broadcast_to([0, 1, NaN], [4, 3]);
  assert.deepEqual([...count_nonzero(x, 1)], [2, 2, 2, 2]);
  assert.deepEqual([...count_nonzero(broadcast_to(1, [0, 2]), 0)], [0, 0]);
  assert.deepEqual([...count_nonzero([[0, 1], [1, 2]], 0)], [1, 2]);
});
