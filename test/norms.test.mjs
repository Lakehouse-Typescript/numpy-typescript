import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

const { norm, cond } = np.linalg;

// A fixed absolute tolerance would let a zero result pass for tiny vectors.
function relative(actual, expected) {
  assert.ok(
    Math.abs(actual / expected - 1) < 1e-12,
    `${actual} vs ${expected}`,
  );
}

test("finite vector orders retain the units of tiny and large values", () => {
  for (const scale of [1e-200, 1e200]) {
    const pair = [scale, -scale];
    for (const p of [3, 5, -2, -3, 0.5, -0.5]) {
      relative(norm(pair, p).item(), scale * 2 ** (1 / p));
    }
  }
  relative(norm([1e-300, 1e300], -3).item(), 1e-300);
  relative(norm([1e-300, 1e300], 3).item(), 1e300);
  relative(norm([3, -4], 1024).item(), 4);
  relative(norm([3, -4], -1024).item(), 3);
});

test("fractional orders can recover out-of-range intermediate values", () => {
  relative(norm([1e-300, 1e100], 0.01).item(), 1e100 * 1.0001 ** 100);
  relative(norm([1e-100, 1e300], -0.01).item(), 1e-100 * 1.0001 ** -100);
  // The unscaled factors are 2^1100 and 2^-1100.
  relative(norm([2 ** -1000, 2 ** -1000], 1 / 1100).item(), 2 ** 100);
  relative(norm([2 ** 1000, 2 ** 1000], -1 / 1100).item(), 2 ** -100);
});

test("each strided vector uses its own scale, including repeated elements", () => {
  const x = np.array([
    [99, -2e-200, 1e-200],
    [99, 2e200, -1e200],
  ]);
  const view = x.slice("::-1", "2:0:-1").T;
  const result = norm(view, 3, 0, true);
  assert.deepEqual(result.shape, [1, 2]);
  relative(result.get(0, 0), 1e200 * Math.cbrt(9));
  relative(result.get(0, 1), 1e-200 * Math.cbrt(9));
  const repeated = np.broadcast_to([1e200, 1e-200], [4, 2]);
  const inverse = norm(repeated, -2, -2);
  relative(inverse.item(0), 5e199);
  relative(inverse.item(1), 5e-201);
  assert.equal(x.get(0, 1), -2e-200);
});

test("zero, infinite and missing values retain vector norm semantics", () => {
  const x = np.array([
    [0, Infinity],
    [Infinity, -Infinity],
    [Infinity, 2],
    [0, 0],
    [0, NaN],
  ]);
  assert.deepEqual(norm(x, -3, 1).tolist(), [0, Infinity, 2, 0, NaN]);
  assert.deepEqual(norm(x, 3, 1).tolist(), [
    Infinity,
    Infinity,
    Infinity,
    0,
    NaN,
  ]);
  assert.deepEqual(norm(x, 0, 1).tolist(), [1, 2, 2, 0, 1]);
  assert.deepEqual(norm(x, -Infinity, 1).tolist(), [0, Infinity, 2, 0, NaN]);
  assert.deepEqual(norm(x, Infinity, 1).tolist(), [
    Infinity,
    Infinity,
    Infinity,
    0,
    NaN,
  ]);
  assert.equal(norm([], -3).item(), Infinity);
  assert.equal(norm([], 3).item(), 0);
  assert.throws(() => norm([], Infinity), RangeError);
});

test("condition numbers do not depend on the units of each matrix", () => {
  // Orthogonal columns with equal lengths, even at the limits of float64.
  const scales = [Number.MIN_VALUE, 1e-200, 1, Number.MAX_VALUE];
  const matrices = np.array(
    scales.map((s) => [
      [s, s],
      [-s, s],
    ]),
  );
  const view = matrices.slice("::-1", ":", "::-1");
  for (const [p, expected] of [
    [null, 1],
    [2, 1],
    [-2, 1],
    [1, 2],
    [-1, 2],
    [Infinity, 2],
    [-Infinity, 2],
    ["fro", 2],
    ["nuc", 4],
  ]) {
    const result = cond(view, p);
    assert.deepEqual(result.shape, [scales.length]);
    for (const x of result) {
      relative(x, expected);
    }
  }
  assert.equal(matrices.get(0, 1, 0), -Number.MIN_VALUE);
});

test("rescaling a matrix preserves tiny but nonzero pivots", () => {
  const x = np.diag([1e100, 1e-210]);
  assert.equal(cond(x, 1).item(), Infinity);
  relative(cond(x, -1).item(), 1e-310);
  relative(cond(x, -Infinity).item(), 1e-310);
  assert.equal(cond(np.diag([1e300, 1e-300]), -1).item(), 0);
});
