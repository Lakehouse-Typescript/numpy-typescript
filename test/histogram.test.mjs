import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

test("generated bins require distinct edges even at the limits of float64", () => {
  for (const [lo, hi] of [
    [1e16, 1e16 + 2],
    [1e16, 1e16],
    [0, Number.MIN_VALUE],
  ]) {
    assert.throws(() => np.histogram([lo, hi], 4), RangeError);
    assert.throws(() => np.histogram_bin_edges([], 4, [lo, hi]), RangeError);
  }
  assert.deepEqual(np.histogram([1e16, 1e16 + 2], 1)[0].tolist(), [2]);
  assert.deepEqual(np.histogram([0, Number.MIN_VALUE], 1)[0].tolist(), [2]);
});

test("the returned edges decide ties and their nearest neighbors", () => {
  // 0.3 and the third generated edge occupy adjacent float64 values.
  const edge = 0.1 * 3;
  const x = [-Infinity, -1, 0, 0.3, edge, 0.99, 1, 1.01, Infinity, NaN];
  const [counts, edges] = np.histogram(x, 10, [0, 1]);
  assert.equal(edges.item(3), edge);
  assert.deepEqual(counts.tolist(), [1, 0, 1, 1, 0, 0, 0, 0, 0, 2]);
  assert.deepEqual(np.histogram(x, edges)[0].tolist(), counts.tolist());
  assert.deepEqual(
    np.histogram(edges, 10)[0].tolist(),
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
  );
});

test("explicit edges allow repeated boundaries and include the last endpoint", () => {
  const bins = np.array([3, 3, 1, 1, 0], "int16").slice("::-1");
  const [counts, edges] = np.histogram([-1, 0, 1, 2, 3, 4], bins);
  assert.deepEqual(counts.tolist(), [1, 0, 2, 1]);
  assert.equal(edges.dtype, "int16");
  assert.deepEqual(edges.tolist(), [0, 1, 1, 3, 3]);
  assert.notEqual(edges.data, bins.data);
  const all = np.histogram(
    [-Infinity, 0, Infinity, NaN],
    [-Infinity, 0, Infinity],
  );
  assert.deepEqual(all[0].tolist(), [1, 2]);
  assert.throws(() => np.histogram([0], [1, 0]), RangeError);
  assert.throws(() => np.histogram([0], [0, NaN, 2]), RangeError);
});

test("clustered boundaries give the same bins for small and large inputs", () => {
  const edges = [0, 0.01, 0.02, 0.02, 0.03, 0.99, 1, 1];
  const row = [0, 0.01, 0.015, 0.02, 0.03, 0.5, 0.99, 1, NaN];
  const expected = [1, 2, 0, 1, 2, 1, 1];
  for (const repeats of [1, 128]) {
    const x = np.broadcast_to(row, [repeats, row.length]);
    assert.deepEqual(
      np.histogram(x, edges)[0].tolist(),
      expected.map((count) => count * repeats),
    );
  }
});

test("samples and weights follow their own offsets and strides", () => {
  const x = np.arange(8).slice("1:7").reshape(2, 3);
  const w = np.arange(10, 18).slice("1:7").reshape(2, 3);
  const repeated = np.broadcast_to([1, 2, 4], x.shape);
  const reversed = x.slice("::-1", "::-1");
  assert.deepEqual(
    np.histogram(x, 3, [1, 7], false, w)[0].tolist(),
    [23, 27, 31],
  );
  assert.deepEqual(
    np.histogram(reversed, 3, undefined, false, repeated)[0].tolist(),
    [6, 5, 3],
  );
  assert.deepEqual(
    np.histogram(x.T, [1, 3, 5, 7], undefined, false, w.T)[0].tolist(),
    [23, 27, 31],
  );
  assert.throws(() => np.histogram(x, 3, undefined, false, w.T), RangeError);
  assert.throws(() => np.histogram([0, NaN], 3), RangeError);
});

test("density stays finite when only an intermediate width or count overflows", () => {
  assert.deepEqual(
    np.histogram([0, 0], [0, 1e-308, 1], undefined, true)[0].tolist(),
    [1e308, 0],
  );
  assert.equal(np.histogram([0], 1, [-1e308, 1e308], true)[0].item(), 5e-309);
});
