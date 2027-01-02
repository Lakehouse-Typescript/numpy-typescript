import assert from "node:assert/strict";
import test from "node:test";
import { asarray, broadcast_to } from "../dist/array.js";
import { unique, unique_all } from "../dist/order.js";

test("unique reads a broadcast scalar at its actual offset", () => {
  const view = asarray(new Float32Array([3, -0])).slice("1:");
  const values = unique(broadcast_to(view, [2147483648, 1]));
  assert.equal(values.dtype, "float32");
  assert.deepEqual([...values], [0]);
  assert.deepEqual([...unique(broadcast_to(view, [0, 1]))], []);
});

test("unique_all keeps dense writable inverse indices for one value", () => {
  for (const input of [
    broadcast_to(7, [2, 2]),
    [
      [7, 7],
      [7, 7],
    ],
  ]) {
    const { values, indices, counts, inverse_indices } = unique_all(input);
    assert.deepEqual([...values], [7]);
    assert.deepEqual([...indices], [0]);
    assert.equal(counts.dtype, "int32");
    assert.deepEqual([...counts], [4]);
    assert.deepEqual(inverse_indices.shape, [2, 2]);
    inverse_indices.set(0, 1, 1);
    assert.deepEqual([...inverse_indices], [0, 1, 0, 0]);
  }
});

test("unique_all assigns each broadcast NaN its logical index", () => {
  const result = unique_all(broadcast_to(NaN, [2, 2]));
  assert.deepEqual([...result.values], [NaN, NaN, NaN, NaN]);
  assert.deepEqual([...result.indices], [0, 1, 2, 3]);
  assert.deepEqual([...result.counts], [1, 1, 1, 1]);
  assert.deepEqual(result.inverse_indices.tolist(), [
    [0, 1],
    [2, 3],
  ]);
});
