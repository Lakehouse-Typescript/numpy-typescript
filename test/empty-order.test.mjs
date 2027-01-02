import assert from "node:assert/strict";
import test from "node:test";
import { zeros } from "../dist/array.js";
import { argsort, lexsort, sort } from "../dist/order.js";

test("empty sorts preserve shape and dtype without building indices", () => {
  for (const shape of [[0, 2 ** 32], [2 ** 27, 0, 2 ** 27]]) {
    const a = zeros(shape, "float32");
    for (const out of [sort(a, 1), argsort(a, 1), lexsort([a], 1)]) {
      assert.deepEqual(out.shape, shape);
      assert.equal(out.size, 0);
    }
    assert.equal(sort(a, 1).dtype, "float32");
    assert.equal(argsort(a, 1).dtype, "int32");
    assert.equal(lexsort([a], 1).dtype, "int32");
  }
});

test("empty sorts still validate axes and key shapes", () => {
  const a = zeros([0, 3]);
  assert.throws(() => sort(a, 2), RangeError);
  assert.throws(() => lexsort([a, zeros([0, 4])]), /Key shape mismatch/);
});
