import assert from "node:assert/strict";
import test from "node:test";
import { diff, zeros } from "../dist/index.js";

test("zero order skips axis validation", () => {
  assert.equal(diff(5, 0, 99).data[0], 5);
  const a = zeros([3]);
  assert.equal(diff(a, 0), a);
  assert.throws(() => diff(a, 1, 99), RangeError);
  assert.throws(() => diff(a, -1), RangeError);
});

test("empty differences preserve dtype and reduce only the selected axis", () => {
  for (const dtype of ["bool", "uint8", "int16", "float32"]) {
    const a = zeros([3, 4], dtype);
    const out = diff(a, 3, 0);
    assert.deepEqual(out.shape, [0, 4]);
    assert.equal(out.dtype, dtype);
    assert.deepEqual(diff(a, 5, -1).shape, [3, 0]);
    assert.deepEqual(diff(out, 2, 1).shape, [0, 2]);
    assert.deepEqual(diff(a, 2, 0).shape, [1, 4]);
  }
});
