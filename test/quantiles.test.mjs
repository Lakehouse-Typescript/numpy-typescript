import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

test("sparse and dense quantiles keep request order and leave views unchanged", () => {
  const shuffled = np.arange(1025).map((i) => (17 * i) % 1025);
  const levels = np
    .array([
      [0, 0.125, 0.9],
      [0.9, 0.5, 1],
    ])
    .slice(":", "::-1");
  for (const x of [shuffled, np.arange(1025), np.arange(1025).slice("::-1")]) {
    const before = x.tolist();
    assert.deepEqual(
      np.quantile(x, levels).tolist(),
      levels.mul(1024).tolist(),
    );
    const dense = np.linspace(0, 1, 257);
    assert.deepEqual(np.quantile(x, dense).tolist(), dense.mul(1024).tolist());
    assert.deepEqual(x.tolist(), before);
  }
  assert.deepEqual(np.quantile(shuffled, []).shape, [0]);
  assert.throws(() => np.quantile(shuffled, [0.5, NaN]), RangeError);
});

test("multi-axis percentiles respect offsets, negative strides and keepdims", () => {
  const x = np
    .arange(397)
    .slice("1:")
    .reshape(3, 4, 33)
    .transpose([1, 0, 2])
    .slice("::-1", ":", "::-1");
  const result = np.percentile(x, [75, 25], { axis: [-1, 0], keepdims: true });
  assert.deepEqual(result.shape, [2, 1, 3, 1]);
  assert.deepEqual(
    result.ravel().tolist(),
    [99.25, 231.25, 363.25, 33.75, 165.75, 297.75],
  );
  assert.deepEqual(np.quantile(x, 0.5, []).tolist(), x.tolist());
  const repeated = np.broadcast_to([3, 5, 9], [128, 3]);
  assert.deepEqual(np.quantile(repeated, 0.95, 0).tolist(), [3, 5, 9]);
});

test("a late change of direction still requires selection", () => {
  const x = np.arange(129);
  x.set(128, -1);
  for (const view of [x, x.slice("::-1")]) {
    assert.deepEqual(np.quantile(view, [0, 0.5, 1]).tolist(), [-1, 63, 127]);
  }
});

test("nanquantile recomputes ranks for each valid prefix of the buffer", () => {
  const lengths = [128, 73, 1, 0, 73, 8, 127];
  const rows = lengths.map((n, row) =>
    Array.from({ length: 128 }, (_, i) => {
      if (i >= n) {
        return NaN;
      }
      return row % 2 ? i : (i + 17) % n;
    }),
  );
  const x = np.array(rows).slice(":", "::-1");
  const q = [0.875, 0, 0.25, 1];
  assert.deepEqual(
    np.nanquantile(x, q, 1).tolist(),
    q.map((v) => lengths.map((n) => (n ? v * (n - 1) : NaN))),
  );
  assert.deepEqual(np.nanmedian(x, 1).tolist(), [
    63.5,
    36,
    0,
    NaN,
    36,
    3.5,
    63,
  ]);
  assert.deepEqual(np.quantile(x, 0.5, 1).tolist(), [
    63.5,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
  ]);
  assert.deepEqual(np.nanquantile(np.zeros([2, 0]), 0.5, 1).tolist(), [
    NaN,
    NaN,
  ]);
  assert.throws(() => np.quantile(np.zeros([2, 0]), 0.5, 1), RangeError);
});

test("ties retain signed zeros and exact ranks preserve infinities", () => {
  const x = [1, 0, -0];
  assert.deepEqual(np.quantile(x, [0, 0.5, 1]).tolist(), [0, -0, 1]);
  assert.equal(np.median(x).item(), 0);
  const repeated = np.arange(513).map((i) => i % 3);
  assert.deepEqual(
    np.quantile(repeated, [0.25, 0.5, 0.75]).tolist(),
    [0, 1, 2],
  );
  assert.deepEqual(np.quantile([1, Infinity], [0, 0.25, 0.5, 1]).tolist(), [
    1,
    Infinity,
    NaN,
    Infinity,
  ]);
});

test("constant broadcast slices need no storage per logical sample", () => {
  const base = np.array([3, NaN, 9]).slice("::-1");
  const x = np.broadcast_to(base, [2 ** 50, 3]);
  assert.deepEqual(np.nanmedian(x, 0).tolist(), [9, NaN, 3]);
  assert.deepEqual(np.percentile(x, [5, 95], 0).tolist(), [
    [9, NaN, 3],
    [9, NaN, 3],
  ]);
});

test("repeated samples preserve interpolation at nonfinite values and signed zero", () => {
  const x = np.broadcast_to([Infinity, -Infinity, -0, NaN, 3], [2, 1, 5]);
  const opts = { axis: [1, 0], keepdims: true };
  for (const op of [np.quantile, np.nanquantile]) {
    const q = [0, 0.25, 0.5, 1];
    assert.deepEqual(op(x, q, opts).tolist(), op(x.copy(), q, opts).tolist());
  }
  assert.deepEqual(
    np.median(x, opts).tolist(),
    np.median(x.copy(), opts).tolist(),
  );
});
