import test from "node:test";
import assert from "node:assert/strict";
import np from "numpy-typescript";

test("insertion positions include the end of large broadcast vectors", () => {
  const key = np.array([4, 7]).slice("1:");
  for (const n of [2 ** 31, 2 ** 31 - 1, 2 ** 32, Number.MAX_SAFE_INTEGER]) {
    const keys = np.broadcast_to(key, [n]);
    const dtype = n < 2 ** 31 ? "int32" : "float64";
    for (const side of ["left", "right"]) {
      const expected = [0, side === "left" ? 0 : n, n, n];
      const query = [6, 7, 8, NaN];
      const positions = np.searchsorted(keys, query, side);
      assert.deepEqual(positions.tolist(), expected);
      assert.equal(positions.dtype, dtype);
      const bins = np.digitize(query, keys, side === "left");
      assert.deepEqual(bins.tolist(), expected);
      assert.equal(bins.dtype, dtype);
    }
  }
});

test("interpolation uses exact positions for large broadcast views", () => {
  const n = 2 ** 32;
  const xp = np.broadcast_to([2], [n]);
  const fp = np.broadcast_to([9], [n]);
  const result = np.interp([1, 2, 3, NaN], xp, fp, -4, 6);
  assert.deepEqual(result.tolist(), [-4, 9, 6, NaN]);
});

test("search handles nearby queries, jumps and changes of direction", () => {
  const keys = np
    .array([NaN, NaN, Infinity, 4, 3, 3, 1, -0, -Infinity])
    .slice("::-1");
  const queries = np
    .array([
      [NaN, 4, 3, 2, 1, 0, -Infinity],
      [-1, -0, 0, 1, 2, 5, Infinity],
      [NaN, 0, Infinity, 1, -Infinity, 4, NaN],
    ])
    .slice(":", "::-1");
  for (const side of ["left", "right"]) {
    const expected = queries.tolist().map((row) =>
      row.map((x) => {
        const pos = keys.tolist().findIndex((key) => {
          if (Number.isNaN(x)) {
            return side === "left" && Number.isNaN(key);
          }
          return Number.isNaN(key) || (side === "left" ? key >= x : key > x);
        });
        return pos === -1 ? keys.size : pos;
      }),
    );
    assert.deepEqual(np.searchsorted(keys, queries, side).tolist(), expected);
  }
  assert.equal(np.searchsorted([], NaN).item(), 0);
  assert.deepEqual(np.searchsorted(keys, np.zeros([2, 0])).shape, [2, 0]);
  assert.throws(() => np.searchsorted(keys, 1, "other"), RangeError);
});

test("digitize handles decreasing strided bins, ties and invalid order", () => {
  const bins = np.array([99, 4, 0, 3, 0, 3, 0, 1]).slice("1::2");
  const query = [0, 1, 2, 3, 4, 5, NaN];
  assert.deepEqual(np.digitize(query, bins).tolist(), [4, 3, 3, 1, 0, 0, 0]);
  assert.deepEqual(
    np.digitize(query, bins, true).tolist(),
    [4, 4, 3, 3, 1, 0, 0],
  );
  assert.throws(() => np.digitize(query, [4, 2, 3, 1]), RangeError);
  assert.throws(() => np.digitize(query, [1, 3, 2, 4]), RangeError);
});

test("interp respects independent sample strides, fills and repeated coordinates", () => {
  const xp = np.array([8, 99, 3, 99, 3, 99, 1]).slice("::-2");
  const fp = np.array([99, 2, 4, 5, 15, 99]).slice("1:-1");
  const query = np.array([
    [10, 8, 5, 3],
    [2, 1, 0, NaN],
  ]).T;
  assert.deepEqual(np.interp(query, xp, fp, -1, 20).tolist(), [
    [20, 3],
    [15, 2],
    [9, -1],
    [5, NaN],
  ]);
  assert.equal(np.interp(3, xp, fp).item(), 5);
  assert.deepEqual(np.interp([-1, 2, 5], [2], [7]).tolist(), [7, 7, 7]);
});

test("interp retains small distances from either end of a wide interval", () => {
  const span = 2 ** 56;
  const near = [0.5, 1, 2, 4];
  assert.deepEqual(np.interp(near, [0, span], [0, span]).tolist(), near);
  const negative = near.map((x) => -x);
  assert.deepEqual(np.interp(negative, [-span, 0], [span, 0]).tolist(), near);
});
