import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

test("matrix products respect reversed, broadcast and partial rows and columns", () => {
  const a = np
    .arange(2 * 3 * 5)
    .reshape(2, 3, 5)
    .slice(":", "::-1", "::-1");
  const b = np
    .arange(7 * 5)
    .reshape(7, 5)
    .slice("::-1", ":")
    .T.astype("int16");
  const result = np.matmul(a, b);
  assert.deepEqual(result.shape, [2, 3, 7]);
  assert.equal(result.dtype, "float64");
  for (let batch = 0; batch < 2; batch++)
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 7; j++) {
        let sum = 0;
        for (let h = 0; h < 5; h++) sum += a.get(batch, i, h) * b.get(h, j);
        assert.equal(result.get(batch, i, j), sum);
      }
});

test("float32 matmul and einsum preserve their respective rounding points", () => {
  const a = np.broadcast_to(
    np.array([2 ** 24, 1, -(2 ** 24)], "float32"),
    [2, 3],
  );
  const b = np.ones([3, 4], "float32");
  assert.deepEqual(np.matmul(a, b).data, new Float32Array(8).fill(1));
  assert.deepEqual(np.einsum("ij,jk->ik", a, b).data, new Float32Array(8));
});

test("one-axis einsum handles diagonals, broadcast contraction and empty sums", () => {
  const a = np.arange(9).reshape(3, 3).slice("::-1", ":");
  assert.equal(np.einsum("ii,i->", a, [1, 2, 3]).item(), 20);
  assert.deepEqual(np.einsum("ji,i->j", a, [2]).tolist(), [42, 24, 6]);
  assert.deepEqual(np.einsum("ij,j->i", np.zeros([2, 0]), []).tolist(), [0, 0]);
});

test("integer products wrap and boolean products retain logical values", () => {
  const a = np.full([2, 3], 2 ** 31 - 1, "int32");
  assert.deepEqual(
    np.matmul(a, np.full([3, 4], 2, "int32")).data,
    new Int32Array(8).fill(-6),
  );
  const b = np.array([
    [true, true],
    [false, false],
  ]);
  assert.deepEqual(np.matmul(b, np.ones([2, 4], "bool")).tolist(), [
    [true, true, true, true],
    [false, false, false, false],
  ]);
});
