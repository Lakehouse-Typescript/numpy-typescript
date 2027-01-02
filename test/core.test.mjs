import test from "node:test";
import assert from "node:assert/strict";
import np, { NDArray, array, arange, zeros } from "numpy-typescript";
const eq = (a, b) => assert.deepEqual(a.tolist(), b);
test("typed arrays share through asarray and copy through array", () => {
  const x = new Int16Array([1, 2, 3]),
    a = np.asarray(x),
    b = array(x);
  a.set(-1, -12);
  assert.equal(a.dtype, "int16");
  assert.equal(b.item(-1), 3);
  assert.equal(x[2], -12);
  assert.equal(np.asarray(a), a);
  assert.notEqual(array(a), a);
  assert.equal(a.itemsize, 2);
  assert.equal(a.nbytes, 6);
  eq(a.astype(np.bool), [true, true, true]);
  eq(np.array([false, NaN, true], "bool"), [false, true, true]);
  eq(array(4), 4);
  eq(array([[], []]), [[], []]);
  assert.deepEqual(zeros([2, 0, 3]).shape, [2, 0, 3]);
  for (const x of [
    [[1], 2],
    [[], [1]],
    [[1], []],
    [2, [1]],
    [[1, 2], [3]],
    ["2"],
    [null],
    {},
  ])
    assert.throws(() => array(x));
  assert.throws(() => new NDArray(x, [3], "int16", [-1], 1));
  assert.throws(() => new NDArray(x, [3], "int8"));
  assert.throws(() => zeros([2, -1]));
  assert.throws(() => zeros(1.5));
  assert.throws(() => zeros(2, "object"));
});
test("negative strides, inserted axes, ellipsis and strided reshape share memory", () => {
  const a = arange(12).reshape(3, 4),
    b = a.slice("::-1", null, "...", np.slice(1, 4, 2));
  assert.deepEqual(b.shape, [3, 1, 2]);
  assert.deepEqual(b.strides, [-4, 0, 2]);
  eq(b, [[[9, 11]], [[5, 7]], [[1, 3]]]);
  b.set([1, 0, 0], -2);
  assert.equal(a.get(1, 1), -2);
  assert.equal(a.slice(":", "::2").reshape(-1).data, a.data);
  assert.equal(a.slice(":", "::2").ravel().data === a.data, false);
  assert.notEqual(a.T.reshape(-1).data, a.data);
  eq(a.slice("1:1", "::-1"), []);
  eq(a.slice("-99:99:3", "3:-9:-2"), [[3, 1]]);
  for (const f of [
    () => a.transpose([1, 1]),
    () => a.slice("::0"),
    () => a.slice("...", "..."),
    () => a.slice(3),
    () => a.get(1),
    () => a.reshape(-1, -1),
    () => zeros(0).reshape(0, -1),
    () => a.squeeze(0),
    () => a.item(),
  ])
    assert.throws(f);
});
test("overlapping assignments stage values, broadcast views are read-only", () => {
  const a = arange(6);
  a.slice("1:").assign(a.slice(":-1"));
  eq(a, [0, 0, 1, 2, 3, 4]);
  a.assign(a.slice("::-1"));
  eq(a, [4, 3, 2, 1, 0, 0]);
  const b = np.broadcast_to(a, [2, 6]);
  assert.throws(() => b.set(0, 0, 9));
  assert.throws(() => b.slice(0).fill(2));
  assert.deepEqual(np.broadcast_shapes([0, 1], [1, 3]), [0, 3]);
  assert.throws(() => a.add([1, 2]));
  assert.throws(() => np.broadcast_to([1, 2], [1]));
  const x = arange(9).reshape(3, 3);
  x.assign(x.T);
  eq(x, [
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
  ]);
});
test("advanced indexing copies, masks select blocks, scatter validates before writing", () => {
  const a = arange(12).reshape(3, 4);
  eq(a.index([true, false, true], "1::2"), [
    [1, 3],
    [9, 11],
  ]);
  eq(a.index([[2], [0]], [3, 1]), [
    [11, 9],
    [3, 1],
  ]);
  eq(a.index(a.gt(8)), [9, 10, 11]);
  assert.deepEqual(a.index(false).shape, [0, 3, 4]);
  const b = a.index([1, 2]);
  b.fill(77);
  assert.equal(a.item(4), 4);
  a.setAt([[1, 1, 1], 2], [5, 6, 7]);
  assert.equal(a.get(1, 2), 7);
  assert.throws(() => a.setAt([[0, 5], 1], -1));
  assert.equal(a.get(0, 1), 1);
  assert.throws(() => a.index([true]));
  assert.throws(() => a.index([[1.1]]));
  eq(np.take(a, [-1, 1]), [11, 1]);
  eq(np.take_along_axis(a, [[3], [2], [1]], 1), [[3], [7], [9]]);
  eq(
    np.argwhere([
      [0, 2],
      [4, 0],
    ]),
    [
      [0, 1],
      [1, 0],
    ],
  );
  eq(
    np.ravel_multi_index(np.unravel_index([0, 4, 6, 11], [3, 4]), [3, 4]),
    [0, 4, 6, 11],
  );
});
test("creation, diagonal offsets and packed buffers", () => {
  eq(np.linspace(-1, 1, 4, true, "int32"), [-1, -1, 0, 1]);
  eq(np.linspace([0, 10], [2, 20], 3, true, undefined, 1), [
    [0, 1, 2],
    [10, 15, 20],
  ]);
  eq(np.arange(3, -4, -2), [3, 1, -1, -3]);
  eq(np.eye(2, 3, 1), [
    [0, 1, 0],
    [0, 0, 1],
  ]);
  eq(np.diag([4, 8], -1), [
    [0, 0, 0],
    [4, 0, 0],
    [0, 8, 0],
  ]);
  eq(np.diagonal(np.eye(3)), [1, 1, 1]);
  eq(np.triu([1, 2, 3]), [
    [1, 2, 3],
    [0, 2, 3],
    [0, 0, 3],
  ]);
  eq(
    np.fromfunction((i, j) => i * j, [2, 3]),
    [
      [0, 0, 0],
      [0, 1, 2],
    ],
  );
  const x = new Uint16Array([3, 4, 5, 6]);
  np.frombuffer(x.buffer, "uint16", 2, 2).fill(0);
  assert.deepEqual([...x], [3, 0, 0, 6]);
  assert.throws(() => np.arange(0, 3, 0));
  assert.throws(() => np.frombuffer(x.buffer, "uint16", 2, 1));
});
test("numeric promotion, arithmetic, comparisons and IEEE edge cases", () => {
  eq(array([127, -128], "int8").add(1), [-128, -127]);
  assert.equal(np.promote_types("int8", "uint8"), "int16");
  assert.equal(np.promote_types("uint32", "int32"), "float64");
  assert.equal(array([1], "float32").mul(0.2).dtype, "float32");
  eq(
    np.multiply(array([-2147483647], "int32"), array([-2147483647], "int32")),
    [1],
  );
  eq(np.round([0.5, 1.5, 2.5, -0.5, -1.5, -2.5]), [0, 2, 2, -0, -2, -2]);
  eq(np.mod([-1, 1, 2], [3, -3, -2]), [2, -2, -0]);
  eq(np.floor_divide(1, 0.1), 9);
  eq(np.where([[1], [0]], [1, 2], -1), [
    [1, 2],
    [-1, -1],
  ]);
  eq(np.isfinite([NaN, 0, Infinity]), [false, true, false]);
  assert.equal(np.allclose([Infinity], [1]), false);
  assert.equal(np.allclose([1, NaN], [1, NaN], 1e-5, 1e-8, true), true);
  assert.throws(() => array([1], "uint8").add(256));
  assert.throws(() => np.bitwise_or(array([1.1]), 1));
});
test("multi-axis reductions, compensation, NaN handling, empty identities and quantiles", () => {
  const a = arange(24).reshape(2, 3, 4);
  eq(a.mean({ axis: [0, -1], keepdims: true }), [[[7.5], [11.5], [15.5]]]);
  eq(np.sum([1e16, 1, -1e16]), 1);
  eq(np.std([2, 4, 6], { ddof: 1 }), 2);
  eq(np.var([2, 4]), 1);
  eq(np.max([2, NaN]), NaN);
  eq(np.nanmin([NaN, 9]), 9);
  eq(np.nanmean([NaN]), NaN);
  eq(np.nanargmax([NaN, 3, 4, 4]), 2);
  eq(np.argmax([2, NaN, 3, NaN]), 1);
  eq(
    np.cumsum(
      [
        [2, 4],
        [1, 3],
      ],
      0,
    ),
    [
      [2, 4],
      [3, 7],
    ],
  );
  eq(np.sum(zeros([0, 3]), 0), [0, 0, 0]);
  eq(np.prod([]), 1);
  eq(np.any([]), false);
  eq(np.all([]), true);
  eq(
    np.quantile(
      [
        [1, 5],
        [3, 7],
      ],
      [0.25, 0.75],
      0,
    ),
    [
      [1.5, 5.5],
      [2.5, 6.5],
    ],
  );
  assert.throws(() => np.min([]));
  assert.throws(() => np.nanargmin([NaN]));
  assert.throws(() => np.quantile([1], 2));
  assert.throws(() => np.mean(a, [1, 1]));
  assert.throws(() => np.sum(a, 3));
});
test("ordering, stable ties, unique inverse and counting", () => {
  const a = array([2, NaN, 3, 2, NaN, 0]);
  eq(np.argsort(a), [5, 0, 3, 2, 1, 4]);
  const { values, counts, inverse_indices, indices } = np.unique_all(a);
  eq(counts, [1, 2, 1, 1, 1]);
  eq(np.unique(a), [0, 2, 3, NaN]);
  eq(indices, [5, 0, 2, 1, 4]);
  eq(inverse_indices, [1, 3, 2, 1, 4, 0]);
  assert.ok(np.array_equal(values.index(inverse_indices), a, true));
  eq(np.searchsorted([1, 2, 2, 3], [2, 4], "right"), [3, 4]);
  eq(np.bincount([2, 0, 2], [1, 5, 9]), [5, 0, 10]);
  eq(
    np.lexsort([
      [4, 2, 1, 5],
      [1, 1, 0, 0],
    ]),
    [2, 3, 1, 0],
  );
  eq(np.isin([NaN, 2], [NaN, 2]), [false, true]);
});
test("matrix batches, vector promotion, inner products and contractions", () => {
  const a = arange(12).reshape(2, 2, 3),
    b = arange(6).reshape(3, 2);
  eq(np.matmul([1, 2], [3, 4]), 11);
  eq(np.matmul(b, [1, 2]), [2, 8, 14]);
  eq(np.matmul(a, b), [
    [
      [10, 13],
      [28, 40],
    ],
    [
      [46, 67],
      [64, 94],
    ],
  ]);
  assert.ok(np.array_equal(np.einsum("...ij,jk->...ik", a, b), a.matmul(b)));
  eq(np.einsum("ii->", np.eye(4)), 4);
  eq(np.cross([1, 0, 0], [0, 1, 0]), [0, 0, 1]);
  eq(np.matmul(zeros([2, 0]), zeros([0, 3])), [
    [0, 0, 0],
    [0, 0, 0],
  ]);
  eq(np.tensordot([[2], [4]], [1, 2], [[0], [0]]), [10]);
  assert.throws(() => np.einsum("ii", b));
  assert.throws(() => np.matmul(a, a));
  assert.throws(() => np.dot(a, [1]));
});
test("Node buffers respect copy boundaries even for offset subarrays", () => {
  const buf = Buffer.from([9, 1, 2, 8]).subarray(1, 3);
  const shared = np.asarray(buf),
    own = np.array(buf),
    copied = shared.toTypedArray();
  buf.fill(7);
  eq(shared, [7, 7]);
  eq(own, [1, 2]);
  assert.deepEqual([...copied], [1, 2]);
  shared.fill(2);
  assert.deepEqual([...buf], [2, 2]);
});
test("integer comparisons and division use the scalar range of the operation", () => {
  const x = array([0, 255], "uint8");
  eq(x.gt(-1), [true, true]);
  eq(x.eq(256), [false, false]);
  eq(x.div(-1), [-0, -255]);
  eq(np.array([0.1], "float32").eq(0.1), [true]);
  eq(np.median([]), NaN);
  assert.throws(() => x.add(-1));
  assert.throws(() => x.slice([1]));
  eq(np.repeat(arange(100), Array(100).fill(1)), arange(100).tolist());
});
test("dtype limits and conversion paths", () => {
  assert.deepEqual(np.iinfo("int8"), { bits: 8, min: -128, max: 127 });
  assert.equal(np.finfo("float64").eps, Number.EPSILON);
  assert.equal(np.finfo("float32").eps, 2 ** -23);
  assert.throws(() => np.finfo("uint32"));
  assert.throws(() => np.iinfo("float64"));
  assert.equal(np.result_type("int32", "float32"), "float64");
  assert.equal(np.result_type("int8", "uint16"), "int32");
  assert.equal(np.result_type("uint16", "uint32"), "uint32");
  const x = array([1, 2], "uint8");
  eq(np.ones_like(x), [1, 1]);
  eq(np.full_like(x, 7), [7, 7]);
  assert.equal(np.zeros_like(x).dtype, "uint8");
  assert.equal(np.ascontiguousarray(x), x);
  assert.ok(np.ascontiguousarray(x.slice("::-1")).isContiguous);
  assert.equal(np.ndim(x), 1);
  assert.equal(np.size(x, 0), 2);
  assert.deepEqual(np.shape(x), [2]);
  assert.deepEqual(x.toArray(), [1, 2]);
  assert.deepEqual([...x.flat], [1, 2]);
  assert.equal(np.astype(x, "float64").dtype, "float64");
  eq(np.squeeze(np.reshape(np.copy(x), [2, 1])), [1, 2]);
  eq(
    np.ravel(
      np.transpose([
        [1, 2],
        [3, 4],
      ]),
    ),
    [1, 3, 2, 4],
  );
  eq(np.fromiter(new Set([1, 2, 3])), [1, 2, 3]);
  assert.throws(() => np.asarray(new BigInt64Array(1)));
});
test("grids, sparse coordinates and gathers", () => {
  eq(np.indices([2, 2]), [
    [
      [0, 0],
      [1, 1],
    ],
    [
      [0, 1],
      [0, 1],
    ],
  ]);
  const [x, y] = np.meshgrid(
    [
      [1, 2],
      [3, 4, 5],
    ],
    { sparse: true },
  );
  eq(x, [[1, 2]]);
  eq(y, [[3], [4], [5]]);
  const [i, j] = np.meshgrid(
    [
      [1, 2],
      [3, 4, 5],
    ],
    { indexing: "ij" },
  );
  eq(i, [
    [1, 1, 1],
    [2, 2, 2],
  ]);
  eq(j, [
    [3, 4, 5],
    [3, 4, 5],
  ]);
  eq(np.logspace(1, 3, 3), [10, 100, 1000]);
  assert.ok(np.allclose(np.geomspace(-1, -100, 3), [-1, -10, -100]));
  assert.throws(() => np.geomspace(-1, 1));
  assert.throws(() => np.meshgrid([x], { indexing: "bad" }));
  const a = arange(6).reshape(2, 3),
    b = a.T;
  np.put(b, [0, 1, -1], [8, 9]);
  eq(a, [
    [8, 1, 2],
    [9, 4, 8],
  ]);
  np.place(b, b.gt(5), [-1, -2]);
  eq(a, [
    [-1, 1, 2],
    [-2, 4, -1],
  ]);
  eq(np.compress([1, 0, 1], a, 1), [
    [-1, 2],
    [-2, -1],
  ]);
  eq(np.extract(a.lt(0), a), [-1, -2, -1]);
  eq(np.diagflat([[1, 2]]), [
    [1, 0],
    [0, 2],
  ]);
  eq(np.tri(2, 3), [
    [1, 0, 0],
    [1, 1, 0],
  ]);
});
test("floating transforms, boolean truth tables, rounding and NaN reductions", () => {
  const a = array([0.1, 0.3, 0.5]);
  for (const [forward, backward] of [
    ["exp", "log"],
    ["expm1", "log1p"],
    ["exp2", "log2"],
    ["sin", "arcsin"],
    ["cos", "arccos"],
    ["tan", "arctan"],
    ["sinh", "arcsinh"],
    ["cosh", "arccosh"],
    ["tanh", "arctanh"],
    ["degrees", "radians"],
    ["square", "sqrt"],
  ]) {
    assert.ok(np.allclose(np[backward](np[forward](a)), a), forward);
  }
  eq(np.logical_xor([true, true, false], [true, false, false]), [
    false,
    true,
    false,
  ]);
  eq(np.logical_or([0, NaN], [0, 0]), [false, true]);
  eq(np.logical_and([1, 0], true), [true, false]);
  eq(np.logical_not([1, 0]), [false, true]);
  eq(np.isinf([-Infinity, 0, Infinity]), [true, false, true]);
  eq(np.isposinf([-Infinity, 0, Infinity]), [false, false, true]);
  eq(np.isneginf([-Infinity, 0, Infinity]), [true, false, false]);
  eq(np.signbit([0, -0, 3, -2]), [false, true, false, true]);
  eq(np.nan_to_num([NaN, Infinity, -Infinity], 4, 5, 6), [4, 5, 6]);
  eq(np.fmin([NaN, 1], [3, NaN]), [3, 1]);
  eq(np.fmax([NaN, 1], [3, NaN]), [3, 1]);
  eq(np.select([a.lt(0.2), a.lt(0.4)], [1, 2], 3), [1, 2, 3]);
  eq(np.round([1.25, 1.75, 1.1], 1), [1.2, 1.8, 1.1]);
  eq(np.round([150, 250], -2), [200, 200]);
  const b = array([1, NaN, 3]);
  eq(np.nanprod(b), 3);
  eq(np.nanvar(b), 1);
  eq(np.nanmedian(b), 2);
  eq(np.nanpercentile(b, 50), 2);
  eq(np.nancumsum(b), [1, 1, 4]);
  eq(np.nancumprod(b), [1, 1, 3]);
  eq(np.count_nonzero(b), 3);
  eq(np.logaddexp2([0, Infinity], [0, Infinity]), [1, Infinity]);
  eq(np.sinc(0), 1);
});
test("integer functions and sorted sets", () => {
  const a = array([1, 2, 3], "uint8");
  eq(np.bitwise_and(a, 1), [1, 0, 1]);
  eq(np.bitwise_or(a, 1), [1, 3, 3]);
  eq(np.bitwise_xor(a, 3), [2, 1, 0]);
  eq(np.invert(a), [254, 253, 252]);
  eq(a.pow(4), [1, 16, 81]);
  assert.throws(() => array([2], "int16").pow(-2));
  eq(np.intersect1d([1, 2, 3], [2, 3, 5]), [2, 3]);
  eq(np.union1d([1, 2], [2, 4]), [1, 2, 4]);
  eq(np.setxor1d([1, 2, 3], [2, 3, 5]), [1, 5]);
  eq(np.setdiff1d([2, 1, 3], [3]), [1, 2]);
  eq(np.divmod(-3, 2)[0], -2);
  eq(np.divmod(-3, 2)[1], 1);
  eq(np.fmod(-3, 2), -1);
  assert.ok(np.array_equiv([1, 1], 1));
  assert.equal(np.array_equiv([1, 2], [1, 2, 3]), false);
});
test("ellipsis aligns boolean masks and separates advanced index groups", () => {
  const a = arange(24).reshape(2, 3, 4);
  eq(a.index("...", [false, true, true, false]), [
    [
      [1, 2],
      [5, 6],
      [9, 10],
    ],
    [
      [13, 14],
      [17, 18],
      [21, 22],
    ],
  ]);
  eq(a.index(null, "...", [true, false, true], -1), [
    [
      [3, 11],
      [15, 23],
    ],
  ]);
  eq(a.index(":", [0, 1], "...", [0, 1]), [
    [0, 12],
    [5, 17],
  ]);
  eq(a.index("...", [true, false, true], [2, 1]), [
    [2, 9],
    [14, 21],
  ]);
  a.setAt(["...", [false, true, false, true]], [-3, -4]);
  eq(a.slice(0, 0), [0, -3, 2, -4]);
  assert.throws(() => a.index("...", [true, true]));
  assert.throws(() => a.index("...", [0], "..."));
});
test("array displays respect shape, precision, nonfinite values and preview bounds", () => {
  assert.equal(String(arange(6).reshape(2, 3).T), "[[0 3]\n [1 4]\n [2 5]]");
  assert.equal(
    np.array2string([1.12345, Infinity, -Infinity, NaN, -0], {
      precision: 2,
      separator: ", ",
    }),
    "[1.12, inf, -inf, nan, -0]",
  );
  assert.equal(String(array([true, false])), "[True False]");
  assert.equal(
    np.array2string(arange(20), { threshold: 5, edgeitems: 2 }),
    "[0 1 ... 18 19]",
  );
  assert.equal(String(zeros([0, 4])), "[]");
  assert.equal(String(array(42)), "42");
  assert.ok(
    np.array2string(np.broadcast_to(1, Array(24).fill(2))).length < 20000,
  );
  assert.throws(() => np.array2string([1], { precision: 101 }));
});
test("method forms retain alignment on transposed and displaced views", () => {
  const a = arange(10).slice("1:9").reshape(2, 4).T;
  eq(a.take(1, 1), [5, 6, 7, 8]);
  eq(a.le(3), [
    [true, false],
    [true, false],
    [true, false],
    [false, false],
  ]);
  eq(a.ge(7), [
    [false, false],
    [false, false],
    [false, true],
    [false, true],
  ]);
  eq(a.clip(3, 5), [
    [3, 5],
    [3, 5],
    [3, 5],
    [4, 5],
  ]);
  eq(a.mod(4), [
    [1, 1],
    [2, 2],
    [3, 3],
    [0, 0],
  ]);
  eq(a.dot([1, -1]), [-4, -4, -4, -4]);
  eq(a.prod(1), [5, 12, 21, 32]);
  eq(a.var(1), [4, 4, 4, 4]);
  eq(a.argmin(0), [0, 0]);
  eq(a.cumsum(0), [
    [1, 5],
    [3, 11],
    [6, 18],
    [10, 26],
  ]);
  eq(a.cumprod(0), [
    [1, 5],
    [2, 30],
    [6, 210],
    [24, 1680],
  ]);
  eq(a.slice("::-1").sort(0), a.tolist());
  eq(a.swapaxes(0, 1), np.swapaxes(a, 0, 1).tolist());
});
test("checked integer inputs, explicit wrapping casts and boolean arithmetic", () => {
  const a = array([0, 255], "uint8");
  for (const x of [256, -1, Infinity, NaN]) {
    assert.throws(() => array([x], "uint8"));
    assert.throws(() => a.set(0, x));
    assert.throws(() => a.fill(x));
    assert.throws(() => a.assign(x));
  }
  eq(a, [0, 255]);
  eq(a.add(1), [1, 0]);
  eq(array([-1, 300]).astype("uint8"), [255, 44]);
  eq(a.clip(-10, 300), [0, 255]);
  eq(a.clip(-10, 200), [0, 200]);
  assert.throws(() => a.clip(300, 400));
  const mask = array([false, true]);
  for (const fn of [np.positive, np.negative, np.sign])
    assert.throws(() => fn(mask), TypeError);
  eq(np.square(mask), [0, 1]);
  assert.equal(np.square(mask).dtype, "int8");
  eq(np.floor_divide(mask, mask), [0, 1]);
  eq(np.mod(mask, mask), [0, 0]);
  eq(np.reciprocal(mask), [0, 1]);
  eq(np.power([1, -1, 1], [Infinity, -Infinity, NaN]), [1, 1, 1]);
  assert.equal(np.float_power(array([2], "float32"), 2).dtype, "float64");
});
