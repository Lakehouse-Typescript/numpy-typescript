import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

test("scalar rounding applies on either side of reversed float32 views", () => {
  const a = np.array([0.1, 0.1, 0.1, 0.1], "float32").slice("3:0:-1");
  assert.deepEqual(np.subtract(0.1, a).tolist(), [0, 0, 0]);
  assert.deepEqual(np.subtract(a, 0.1).tolist(), [0, 0, 0]);
  assert.deepEqual(np.equal(a, 0.1).tolist(), [true, true, true]);
  const strong = np.array(0.1);
  assert.deepEqual(np.equal(strong, a).tolist(), [false, false, false]);
  assert.equal(strong.item(), 0.1);
  const flags = np.array([true, false]);
  assert.deepEqual(np.add(flags, flags).data, Uint8Array.of(1, 0));
});

test("single-axis totals compensate cancellation, skip NaNs and retry overflow", () => {
  const large = Number.MAX_VALUE;
  const a = np.array([
    [1e16, 1, -1e16, 2, 3, 4, 5, 6],
    [large, large, 0, 0, 0, 0, 0, 0],
    [NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
  ]);
  assert.deepEqual(a.sum(-1).tolist(), [21, Infinity, NaN]);
  assert.deepEqual(np.nanmean(a, 1).tolist(), [21 / 8, large / 4, NaN]);
  const reversed = a.T.slice("::-1", "::-1");
  assert.deepEqual(np.nansum(reversed, 0, true).tolist(), [[0, Infinity, 21]]);
  const repeated = np.broadcast_to([NaN, 3], [12, 2]);
  assert.deepEqual(np.nanmean(repeated, 0).tolist(), [NaN, 3]);
  assert.deepEqual(np.nanstd(repeated, 0).tolist(), [NaN, 0]);
  assert.deepEqual(np.sum(np.zeros([2, 0, 3]), 1).tolist(), [
    [0, 0, 0],
    [0, 0, 0],
  ]);
});
