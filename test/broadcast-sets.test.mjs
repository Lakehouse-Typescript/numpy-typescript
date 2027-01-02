import assert from "node:assert/strict";
import test from "node:test";
import {
  asarray,
  bincount,
  broadcast_to,
  isin,
  setxor1d,
  union1d,
} from "../dist/index.js";

test("set operations handle broadcasts larger than a JS array", () => {
  const view = broadcast_to(asarray([9, 3]).slice("1:"), [2 ** 32]);
  assert.deepEqual(union1d(view, [2, 3]).tolist(), [2, 3]);
  assert.deepEqual(setxor1d([2, 3], view).tolist(), [2]);
  assert.deepEqual(isin([2, 3], view).tolist(), [false, true]);
  assert.deepEqual(bincount(view, null, 5).tolist(), [0, 0, 0, 2 ** 32, 0]);
});

test("union casts weak scalars before deduplication", () => {
  const values = new Float32Array([0.1, NaN]);
  const out = union1d(values, 0.1);
  assert.equal(out.dtype, "float32");
  assert.deepEqual(out.tolist(), [Math.fround(0.1), NaN]);
  assert.throws(() => union1d(new Uint8Array([0]), 256), RangeError);
});

test("bincount follows independent label and weight strides", () => {
  const labels = asarray([0, 1, 1]).slice("::-1");
  const weights = asarray([9, 1, 2, 4]).slice("1:");
  assert.deepEqual(bincount(labels, weights).tolist(), [4, 3]);
  assert.deepEqual(bincount([], null, 2).tolist(), [0, 0]);
  assert.throws(() => bincount(broadcast_to([-1], [3])), RangeError);
});
