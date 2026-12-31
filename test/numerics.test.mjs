import test from "node:test";
import assert from "node:assert/strict";
import np from "numpy-typescript";
const { array, arange, eye, zeros, ones, linalg: la } = np;
const eq = (x, y) => assert.deepEqual(x.tolist(), y);
const close = (x, y) =>
  assert.ok(np.allclose(x, y, 1e-10, 1e-11), JSON.stringify([x, y]));
test("means and deviations preserve units for extreme strided slices", () => {
  const x = array([[1e308, 1e308], [3, 5], [-1e308, 1e308], [1e-300, -1e-300]]);
  eq(np.mean(x.T, 0), [1e308, 4, 0, 0]);
  eq(np.std(x.T, 0), [0, 1, 1e308, 1e-300]);
  eq(np.var(x, 1), [0, 1, Infinity, 0]);
  eq(np.nanmean([1e308, NaN, 1e308]), 1e308);
  eq(np.nanstd([NaN, 1e308, 1e308]), 0);
  eq(np.mean([Infinity, -Infinity]), NaN);
  eq(np.std([Infinity, Infinity]), NaN);
  eq(np.std([Number.MAX_VALUE, -Number.MAX_VALUE]), Number.MAX_VALUE);
  eq(np.std(Array(5).fill(Number.MAX_VALUE)), 0);
  eq(np.mean(Array(5).fill(Number.MAX_VALUE)), Number.MAX_VALUE);
  eq(np.mean([Number.MAX_VALUE, Number.MAX_VALUE, -Number.MAX_VALUE, -Number.MAX_VALUE]), 0);
});
test("deviations preserve adjacent values and repeated decimal slices", () => {
  const max = Number.MAX_VALUE;
  const x = array([
    [max, max - 2 ** 971],
    [1, 1 + Number.EPSILON],
    [2 ** -900, 2 ** -900 + 2 ** -952],
  ]);
  eq(np.std(x.T, 0), [2 ** 970, 2 ** -53, 2 ** -953]);
  eq(np.var(x.slice(1)), 2 ** -106);
  eq(np.nanstd([0.1, 0.1, NaN, 0.1]), 0);
});
test("nanvar and nanstd check degrees of freedom per floating-point slice", () => {
  for (const dtype of ["float32", "float64"]) {
    const a = array(
      [
        [1, 2, 3],
        [2, 4, NaN],
        [NaN, NaN, NaN],
        [1, 1, 1],
      ],
      dtype,
    ).T.slice("::-1", "::-1");
    const opts = { axis: 0, ddof: 2, keepdims: true };
    eq(np.nanvar(a, opts), [[0, NaN, NaN, 2]]);
    const root = dtype === "float32" ? Math.fround(Math.SQRT2) : Math.SQRT2;
    eq(np.nanstd(a, opts), [[0, NaN, NaN, root]]);
    eq(np.nanstd(a, 0, 3), [NaN, NaN, NaN, NaN]);
  }
  for (const op of [np.nanvar, np.nanstd]) {
    eq(op([1, 2], null, 2), NaN);
    eq(op(new Int16Array([1, 2]), null, 2), Infinity);
    eq(op([], null, -1), 0);
    eq(op([NaN], null, -1), 0);
  }
  eq(np.var([1, 2], null, 2), Infinity);
  eq(np.std([1, 2], null, 2), Infinity);
});
test("covariance preserves small differences and restores each pair's units", () => {
  const x = [1e16, 1e16 + 2];
  eq(np.cov(x), 2);
  eq(np.cov(x, [0, 1]), [[2, 1], [1, 0.5]]);
  eq(np.corrcoef(x, [0, 1]), [[1, 1], [1, 1]]);
  eq(np.cov([-1e154, 1e154], null, true, 0), 1e308);
  const large = [-1e200, 1e200], small = [1e-200, -1e-200];
  eq(np.cov(large, small), [[Infinity, -2], [-2, 0]]);
  eq(np.corrcoef(large, small), [[1, -1], [-1, 1]]);
  eq(np.corrcoef(large, [0, 1]), [[1, 1], [1, 1]]);
  eq(np.corrcoef([Number.MIN_VALUE, 0]), 1);
  eq(np.corrcoef([-Number.MAX_VALUE, Number.MAX_VALUE]), 1);
});
test("covariance respects views, degrees of freedom and undefined rows", () => {
  const source = array([[7, 1e16, 0], [8, 1e16 + 2, 1]]);
  const view = source.slice("::-1", "1:");
  eq(np.cov(view, null, false, 0), [[1, 0.5], [0.5, 0.25]]);
  eq(np.corrcoef(view, null, false), [[1, 1], [1, 1]]);
  eq(source, [[7, 1e16, 0], [8, 1e16 + 2, 1]]);
  eq(np.cov([0, 1], [1, 0], true, 2), [[Infinity, -Infinity], [-Infinity, Infinity]]);
  eq(np.corrcoef([2, 2], [0, 1]), [[NaN, NaN], [NaN, 1]]);
  eq(np.cov([Infinity, 1], [0, 1]), [[NaN, NaN], [NaN, 0.5]]);
  eq(np.corrcoef([NaN, 1], [0, 1]), [[NaN, NaN], [NaN, 1]]);
  eq(np.cov([]), NaN);
  eq(np.corrcoef([1]), NaN);
  assert.deepEqual(np.corrcoef(zeros([0, 3])).shape, [0, 0]);
  assert.throws(() => np.cov([1, 2], null, true, 0.5), RangeError);
  assert.throws(() => np.cov([1], [1, 2]), RangeError);
});
test("quantiles interpolate across the full finite range", () => {
  const x = [-1e308, 1e308];
  eq(np.quantile(x, [0, 0.25, 0.5, 0.75, 1]), [-1e308, -5e307, 0, 5e307, 1e308]);
  eq(np.nanmedian([...x, NaN]), 0);
  eq(np.median([Number.MAX_VALUE, -Number.MAX_VALUE]), 0);
});
test("vector norms respect strides, offsets and empty dimensions", () => {
  const x = array([[30, 40, 99], [3, 4, 99]]).slice("::-1", "1::-1");
  eq(la.norm(x, 2, 1), [5, 50]);
  eq(la.norm(x.T, null, 0, true), [[5, 50]]);
  close(la.norm(np.broadcast_to([3, 4], [2, 2]), 2, 0), [3 * Math.SQRT2, 4 * Math.SQRT2]);
  eq(la.norm(zeros([3, 0]), 2, 1), [0, 0, 0]);
  eq(la.norm(array([10, 3, 4, 20]).slice("1:3")), 5);
  eq(la.norm([Infinity, Infinity]), Infinity);
  eq(la.norm([Infinity, NaN]), NaN);
});
test("wide finite grids and interpolation retain interior coordinates", () => {
  const grid = np.linspace(-1e308, 1e308, 5);
  eq(grid, [-1e308, -5e307, 0, 5e307, 1e308]);
  eq(np.interp(grid, [-1e308, 1e308], [0, 4]), [0, 1, 2, 3, 4]);
  eq(np.histogram(grid, 2)[0], [2, 3]);
});
test("searchsorted follows strided vectors, duplicate keys and the NaN tail", () => {
  const keys = array([NaN, 0, 5, 0, 2, 0, 2, 0, 1, 0]).slice("8::-2");
  const query = [
    [2, 4],
    [5, NaN],
  ];
  eq(np.searchsorted(keys, query), [
    [1, 3],
    [3, 4],
  ]);
  eq(np.searchsorted(keys, query, "right"), [
    [3, 3],
    [4, 5],
  ]);
});
test("stacking, axis moves and splitting retain block boundaries", () => {
  const x = arange(24).reshape(2, 3, 4);
  const a = np.moveaxis(x, [0, 2], [2, 1]);
  assert.deepEqual(a.shape, [3, 4, 2]);
  assert.deepEqual(np.expand_dims(x, [0, -1]).shape, [1, 2, 3, 4, 1]);
  assert.deepEqual(
    np.array_split(x, 4, 1).map((a) => a.shape),
    [
      [2, 1, 4],
      [2, 1, 4],
      [2, 1, 4],
      [2, 0, 4],
    ],
  );
  const parts = np.split(x, [1, 2], 1);
  parts[0].fill(-1);
  assert.equal(x.item(0), -1);
  close(np.concatenate(parts, 1), x);
  close(np.stack(np.unstack(a, 1), 1), a);
  eq(np.hstack([[1, 2], [3]]), [1, 2, 3]);
  eq(
    np.vstack([
      [1, 2],
      [3, 4],
    ]),
    [
      [1, 2],
      [3, 4],
    ],
  );
  eq(
    np.column_stack([
      [1, 2],
      [3, 4],
    ]),
    [
      [1, 3],
      [2, 4],
    ],
  );
  eq(
    np.dstack([
      [1, 2],
      [3, 4],
    ]),
    [
      [
        [1, 3],
        [2, 4],
      ],
    ],
  );
  eq(
    np.apply_along_axis((x) => [x.max().item(), x.min().item()], 0, [
      [1, 3],
      [2, 0],
    ]),
    [
      [2, 3],
      [1, 0],
    ],
  );
  assert.throws(() => np.split(x, 2, 1));
  assert.throws(() => np.stack([[1], [2, 3]]));
  assert.throws(() => np.moveaxis(x, [0], []));
});
test("read-only windows, padding, rolls and repeated samples", () => {
  const a = arange(5),
    w = np.sliding_window_view(a, 3);
  eq(w, [
    [0, 1, 2],
    [1, 2, 3],
    [2, 3, 4],
  ]);
  assert.throws(() => w.fill(0));
  a.set(2, 5);
  eq(w.mean(1), [2, 3, 4]);
  eq(np.pad([1, 2, 3], 2, "reflect"), [3, 2, 1, 2, 3, 2, 1]);
  eq(np.pad([1, 2], 2, "symmetric"), [2, 1, 1, 2, 2, 1]);
  eq(
    np.pad(
      [[2]],
      [
        [1, 0],
        [0, 1],
      ],
      "constant",
      4,
    ),
    [
      [4, 4],
      [2, 4],
    ],
  );
  eq(np.repeat([1, 2, 3], [2, 0, 3]), [1, 1, 3, 3, 3]);
  eq(
    np.roll(
      [
        [1, 2],
        [3, 4],
      ],
      1,
    ),
    [
      [4, 1],
      [2, 3],
    ],
  );
  eq(np.delete([1, 2, 3], [-1, 0]), [2]);
  eq(np.resize([1, 2], [2, 3]), [
    [1, 2, 1],
    [2, 1, 2],
  ]);
  assert.throws(() => np.sliding_window_view([1, 2], 3));
  assert.throws(() => np.pad([], 1, "edge"));
});
test("weighted summaries, bins and one-dimensional signal processing", () => {
  eq(
    np.average(
      [
        [1, 3],
        [2, 4],
      ],
      1,
      [1, 3],
    ),
    [2.5, 3.5],
  );
  assert.throws(() => np.average([2], 0, [0]));
  close(
    np.cov([
      [1, 2, 3],
      [3, 2, 1],
    ]),
    [
      [1, -1],
      [-1, 1],
    ],
  );
  close(np.corrcoef([1, 2, 3], [5, 9, 13]), [
    [1, 1],
    [1, 1],
  ]);
  const [counts, edges] = np.histogram([-1, 0, 1, 2, 3, 4], [0, 1, 3]);
  eq(counts, [1, 3]);
  eq(edges, [0, 1, 3]);
  close(
    np.histogram([0, 1, 2, 3], [0, 1, 3], undefined, true)[0],
    [0.25, 0.375],
  );
  eq(np.digitize([0, 1, 3], [3, 2, 1]), [3, 2, 0]);
  eq(np.interp([-1, 1, 5], [0, 2, 4], [0, 4, 8]), [0, 2, 8]);
  eq(np.gradient([0, 1, 4, 9], 1, 0, 2), [0, 2, 4, 6]);
  eq(np.trapezoid([1, 2, 3], [0, 1, 3]), 6.5);
  eq(np.convolve([1, 2, 3], [2, 1]), [2, 5, 8, 3]);
  eq(np.correlate([1, 2, 3], [2, 1]), [4, 7]);
  assert.throws(() => np.gradient([1]));
  assert.throws(() => np.convolve([], []));
});
test("partial pivoting, batched solves, log determinants and inverse powers", () => {
  const a = array([
      [0, 2],
      [4, 3],
    ]),
    b = array([2, 7]);
  close(la.solve(a, b), [1, 1]);
  close(a.matmul(la.inv(a)), eye(2));
  close(la.det(a), -8);
  close(la.solve(np.stack([a, a.mul(2)]), b), [
    [1, 1],
    [0.5, 0.5],
  ]);
  close(la.solve(a, eye(2)), la.inv(a));
  close(la.matrix_power(a, -2).matmul(la.matrix_power(a, 2)), eye(2));
  const [sign, log] = la.slogdet(np.diag([1e200, -1e200]));
  eq(sign, -1);
  close(log, 400 * Math.LN10);
  eq(la.det(zeros([0, 0])), 1);
  eq(la.det(zeros([2, 2])), 0);
  assert.throws(
    () =>
      la.solve(
        [
          [1, 1],
          [1, 1],
        ],
        b,
      ),
    la.LinAlgError,
  );
  assert.throws(() => la.inv([1, 2]));
  assert.throws(() => la.solve(a, [1]));
});
test("symmetric decompositions reconstruct input and respect triangle selection", () => {
  const a = array([
    [6, 2, 1],
    [2, 5, 2],
    [1, 2, 3],
  ]);
  const l = la.cholesky(a),
    r = la.cholesky(a, true);
  close(l.matmul(l.T), a);
  close(r.T.matmul(r), a);
  const [w, v] = la.eigh(a);
  close(v.mul(w).matmul(v.T), a);
  close(v.T.matmul(v), eye(3));
  close(la.eigvalsh(np.tril(a)), w);
  close(la.eigvalsh(np.triu(a), "U"), w);
  assert.throws(() =>
    la.cholesky([
      [1, 3],
      [3, 1],
    ]),
  );
  assert.throws(() => la.eigh([[NaN]]));
});
test("Householder QR and Jacobi SVD give orthogonal factors for full and deficient ranks", () => {
  for (const a of [
    ones([3, 3]),
    ones([7, 4]),
    np.diag([1e200, 1, 1e-200]),
    arange(30).reshape(5, 6),
    zeros([0, 3]),
    zeros([3, 0]),
    array([
      [1, 2],
      [3, 4],
      [5, 6],
    ]),
  ]) {
    const [m, n] = a.shape,
      k = Math.min(m, n);
    for (const full of [false, true]) {
      const [q, r] = la.qr(a, full ? "complete" : "reduced");
      close(q.matmul(r), a);
      close(q.T.matmul(q), eye(q.shape[1]));
      const [u, s, vt] = la.svd(a, full);
      close(
        u
          .slice(":", { stop: k })
          .mul(s)
          .matmul(vt.slice({ stop: k })),
        a,
      );
      close(u.T.matmul(u), eye(u.shape[1]));
      close(vt.matmul(vt.T), eye(vt.shape[0]));
      assert.deepEqual(s.shape, [k]);
      assert.deepEqual(u.shape, [m, full ? m : k]);
      assert.deepEqual(vt.shape, [full ? n : k, n]);
    }
    close(
      a.matmul(la.pinv(a)).matmul(a),
      a.size > 0 && a.shape[0] === 3 && a.get(0, 0) === 1e200
        ? np.diag([1e200, 0, 0])
        : a,
    );
  }
});
test("svdvals agrees with reduced SVD on strided batches and deficient matrices", () => {
  const a = array([
    [1, 2, 0],
    [3, 5, 0],
  ]);
  const batch = np.stack([a, a.mul(2), zeros(a.shape)]).slice("::-1", ":", "::-1");
  for (const x of [
    batch,
    batch.swapaxes(-1, -2),
    np.broadcast_to(a, [2, 3, 2, 3]),
    ones([6, 4]),
    array([[1e200, 1e-200], [0, 1e-200]]),
    zeros([3, 0]),
    zeros([2, 0, 3]),
    zeros([0, 2, 3]),
  ]) {
    const before = x.copy();
    const s = la.svdvals(x);
    const expected = la.svd(x, false)[1];
    assert.deepEqual(s.shape, expected.shape);
    eq(s, expected.tolist());
    assert.ok(np.array_equal(x, before));
  }
  eq(la.svdvals(np.diag([0, 3, -5, 3])), [5, 3, 3, 0]);
  eq(la.matrix_rank(batch), [0, 2, 2]);
  assert.throws(() => la.svdvals([[1, Infinity]]), la.LinAlgError);
  assert.throws(() => la.svdvals([[NaN]]), la.LinAlgError);
});
test("condition numbers distinguish determinant underflow from singularity", () => {
  const scaled = eye(64).mul(1e-6);
  eq(la.det(scaled), 0);
  close(la.cond(scaled, 1), 1);
  close(la.cond(scaled, "fro"), 64);
  const small = np.diag([1e-200, 2e-200]);
  const batch = np.stack([small, zeros([2, 2]), eye(2)]).slice("::-1", "::-1");
  for (const p of [1, -1, Infinity, -Infinity]) {
    close(la.cond(batch, p), [1, Infinity, p > 0 ? 2 : 0.5]);
  }
  close(la.cond(small, "fro"), 2.5);
  close(la.cond(small, "nuc"), 4.5);
  assert.throws(() => la.inv(zeros([2, 2])), la.LinAlgError);
  assert.throws(() => la.cond(zeros([0, 2, 3]), 1), la.LinAlgError);
  assert.throws(() => la.cond(zeros([0, 0]), "fro"), la.LinAlgError);
  eq(la.cond(zeros([0, 2, 2]), 1), []);
});
test("condition numbers take absolute values in double precision", () => {
  const a = array([[-128, 0], [0, 1]], "int8");
  for (const p of [1, Infinity]) {
    eq(la.cond(a, p), 128);
    eq(la.cond(a, -p), 1 / 128);
  }
});
test("least squares and matrix norms", () => {
  const a = array([
    [1, 0],
    [1, 1],
    [1, 2],
    [1, 3],
  ]);
  const [x, residuals, rank, s] = la.lstsq(a, [1, 3, 5, 7]);
  close(x, [1, 2]);
  close(residuals, [0]);
  assert.equal(rank, 2);
  assert.equal(s.size, 2);
  const [x2, r2, k] = la.lstsq(
    [
      [1, 2],
      [2, 4],
    ],
    [1, 2],
  );
  close(x2, [0.2, 0.4]);
  eq(r2, []);
  assert.equal(k, 1);
  eq(la.matrix_rank(ones([3, 3])), 1);
  eq(la.norm([3, 4]), 5);
  eq(
    la.norm(
      [
        [1, -2],
        [3, 4],
      ],
      1,
    ),
    6,
  );
  eq(
    la.norm(
      [
        [1, -2],
        [3, 4],
      ],
      Infinity,
    ),
    7,
  );
  close(la.norm([[3, 4]], 2, -1, true), [[5]]);
  close(la.norm(np.diag([2, 1]), "nuc"), 3);
  close(la.cond(np.diag([2, 1])), 2);
  close(la.norm([1e300, 1e300]), Math.SQRT2 * 1e300);
});
test("polynomial fits, multiple targets, derivative, integral and division", () => {
  const x = arange(-4, 5),
    p = np.poly([1, 3]),
    y = np.polyval(p, x);
  close(p, [1, -4, 3]);
  close(np.polyfit(x, y, 2), p);
  close(
    np.polyfit(x, np.column_stack([y, y.mul(3)]), 2, undefined, x.add(5)),
    np.column_stack([p, p.mul(3)]),
  );
  close(np.polyder(p), [2, -4]);
  close(np.polyint(np.polyder(p), 1, 3), p);
  close(np.polyint([6], 2, [1, 2]), [3, 1, 2]);
  const [q, r] = np.polydiv([1, -4, 5], [1, -1]);
  close(q, [1, -3]);
  close(r, [2]);
  close(np.polyadd(np.polymul(q, [1, -1]), r), [1, -4, 5]);
  close(np.polysub([1, 2], [3]), [1, -1]);
  close(np.vander([1, 2], 3, true), [
    [1, 1, 1],
    [1, 2, 4],
  ]);
  assert.throws(() => np.polydiv([1], [0]));
  assert.throws(() => np.polyfit([], [], 3));
});
test("open mesh indexing, enumeration and deterministic coordinate order", () => {
  const a = arange(12).reshape(3, 4);
  eq(a.index(...np.ix_([true, false, true], [1, 3])), [
    [1, 3],
    [9, 11],
  ]);
  assert.deepEqual(
    [...np.ndindex(2, 2)],
    [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ],
  );
  assert.deepEqual(
    [...np.ndenumerate(a.slice("::-1", 2))],
    [
      [[0], 10],
      [[1], 6],
      [[2], 2],
    ],
  );
  assert.deepEqual([...np.ndindex([])], [[]]);
  assert.deepEqual([...np.ndindex([1, 0])], []);
});
test("matrix batches, rectangular products and singular condition numbers", () => {
  const a = array([
      [3, 1],
      [1, 3],
    ]),
    b = array([
      [5, 2],
      [2, 4],
    ]),
    z = np.stack([a, b]);
  for (const x of [z, z.slice("::-1")]) {
    const [q, r] = la.qr(x);
    close(q.matmul(r), x);
    const [u, s, vt] = la.svd(x, false);
    close(u.mul(np.expand_dims(s, 1)).matmul(vt), x);
    const [w, v] = la.eigh(x);
    close(v.mul(np.expand_dims(w, 1)).matmul(v.swapaxes(1, 2)), x);
    close(la.inv(x), la.pinv(x));
    close(la.cond(x, 1), [
      la.cond(x.slice(0), 1).item(),
      la.cond(x.slice(1), 1).item(),
    ]);
    const l = la.cholesky(x);
    close(l.matmul(l.swapaxes(-1, -2)), x);
  }
  const wide = arange(60).reshape(5, 12),
    narrow = arange(20).reshape(4, 5);
  close(narrow.matmul(wide), np.einsum("ij,jk->ik", narrow, wide));
  close(np.inner(a, b), a.matmul(b.T));
  eq(np.vdot(a, b), 31);
  eq(np.outer([1, 2], [3, 4]), [
    [3, 4],
    [6, 8],
  ]);
  eq(np.kron([[1, 2]], [[3], [4]]), [
    [3, 6],
    [4, 8],
  ]);
  eq(la.norm([0, 1, 2], 0), 2);
  eq(la.norm([1, -3], -Infinity), 1);
  eq(la.norm([1, -3], Infinity), 3);
  close(la.norm([1, -2], 3), 9 ** (1 / 3));
  eq(la.cond(zeros([2, 2])), Infinity);
  eq(la.matrix_rank([0, 0, 0]), 0);
  eq(la.matrix_rank([0, 1, 0]), 1);
  assert.throws(() => la.norm(a, 3));
  assert.throws(() => la.norm([1, 2], "fro"));
});
test("stacking, rotation, split helpers and window endpoints", () => {
  const a = arange(8).reshape(2, 2, 2);
  close(np.dstack(np.dsplit(a, 2)), a);
  close(np.hstack(np.hsplit(a, 2)), a);
  close(np.vstack(np.vsplit(a, 2)), a);
  assert.throws(() => np.vsplit([1, 2], 2));
  eq(np.append([1, 2], 3), [1, 2, 3]);
  eq(np.flipud([[1], [2]]), [[2], [1]]);
  eq(np.fliplr([[1, 2]]), [[2, 1]]);
  for (const k of [0, 1, 2, 3]) close(np.rot90(np.rot90(a, k), -k), a);
  for (const op of ["hanning", "hamming", "bartlett", "blackman"]) {
    eq(np[op](1), [1]);
    close(np[op](10), np.flip(np[op](10)));
  }
  eq(np.correlate([1, 2], [1, 2, 3, 4], "same"), [11, 8, 5, 2]);
  eq(np.resize([1, 2, 3], 5), [1, 2, 3, 1, 2]);
  eq(np.resize([], 3), [0, 0, 0]);
  close(np.histogram([1, 1], 2)[1], [0.5, 1, 1.5]);
  close(np.histogram([], 2)[1], [0, 0.5, 1]);
  close(
    np.trapezoid(
      [
        [1, 2],
        [1, 3],
      ],
      [
        [0, 2],
        [0, 3],
      ],
    ),
    [3, 6],
  );
});

test("median selects the middle pair in strided groups and preserves infinity", () => {
  eq(np.median([1, Infinity]), Infinity);
  eq(np.nanmedian([Infinity, NaN, Infinity]), Infinity);
  eq(np.median([-Infinity, Infinity]), NaN);
  eq(np.median([Number.MAX_VALUE, Number.MAX_VALUE]), Number.MAX_VALUE);
  eq(np.nanmedian([NaN, NaN]), NaN);
  const x = array([
    [NaN, 4, 1],
    [NaN, 9, 4],
    [NaN, 2, 3],
    [NaN, 1, 2],
  ]);
  eq(np.nanmedian(x.T.slice("::-1", "::-1"), 1, true), [[2.5], [3], [NaN]]);
  eq(np.median(x, 0), [NaN, 3, 2.5]);
  eq(np.median(zeros([3, 0]), 1), [NaN, NaN, NaN]);
  for (const n of [1, 2, 3, 16, 127, 1024]) {
    const input = Array.from({ length: n }, (_, i) => (i * 17 + 19) % 31);
    for (const values of [
      input,
      input.toSorted((a, b) => b - a),
      Array(n).fill(5),
    ]) {
      const expected = values.toSorted((a, b) => a - b);
      const view = array(values).slice("::-1");
      eq(
        np.median(view),
        (expected[Math.floor((n - 1) / 2)] + expected[Math.floor(n / 2)]) / 2,
      );
      eq(view, values.toReversed());
    }
  }
});
