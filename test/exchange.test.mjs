import test from "node:test";
import assert from "node:assert/strict";
import np from "numpy-typescript";
const { fft, random, arange, complex, zeros } = np;
function close(x, y, tol = 1e-11) {
  assert.deepEqual(x.shape, y.shape);
  assert.ok(np.allclose(np.real(x), np.real(y), tol, tol));
  assert.ok(np.allclose(np.imag(x), np.imag(y), tol, tol));
}
test("complex arithmetic, magnitudes, angles and matrix products", () => {
  const z = complex([1, 2], [3, 4]);
  close(z.mul(z.conj()), np.array([10, 20]));
  close(z.div(z), np.ones(2));
  close(z.add(2).sub(2), z);
  close(np.abs(z), np.sqrt([10, 20]));
  close(z.matmul(z.conj()), np.array(30));
  assert.deepEqual(z.get(-1), { re: 2, im: 4 });
  close(z.reshape(1, 2).T, complex([[1], [2]], [[3], [4]]));
  close(np.angle(complex([0, 1], [1, 0])), np.array([Math.PI / 2, 0]));
  close(complex([[1], [2]], [1, 2]).slice(0), complex([1, 1], [1, 2]));
});
test("Fourier inversion, Parseval and Hermitian symmetry on prime and composite lengths", () => {
  for (const n of [1, 2, 3, 5, 6, 7, 11, 16, 24, 64, 257, 1021]) {
    const g = random.default_rng(n),
      a = g.normal(0, 1, n),
      b = complex(a, g.normal(0, 1, n));
    for (const norm of ["ortho", "forward", "backward"]) {
      const f = fft.fft(b, n, 0, norm);
      close(fft.ifft(f, n, 0, norm), b);
      close(fft.irfft(fft.rfft(a, n, 0, norm), n, 0, norm), a);
      if (norm === "ortho")
        close(np.square(np.abs(f)).sum(), np.square(np.abs(b)).sum());
    }
    const x = fft.fft(a);
    close(x.slice("1:"), x.slice(":0:-1").conj());
    close(fft.ifftshift(fft.fftshift(x)), x);
  }
});
test("FFT axis selection, padding and multidimensional transforms", () => {
  const a = arange(30).reshape(2, 3, 5).slice("...", "::-1");
  close(fft.ifftn(fft.fftn(a)), a);
  close(fft.irfftn(fft.rfftn(a), a.shape), a);
  close(fft.irfft2(fft.rfft2(a), [3, 5]), a);
  close(fft.ifft2(fft.fft2(a, undefined, [2, 0]), undefined, [2, 0]), a);
  close(fft.ifft(fft.fft([1, 2], 4)), np.array([1, 2, 0, 0]));
  close(fft.fftfreq(4), np.array([0, 0.25, -0.5, -0.25]));
  close(fft.rfftfreq(4), np.array([0, 0.25, 0.5]));
  assert.throws(() => fft.fft([]));
  assert.throws(() => fft.fft([1], -1));
  assert.throws(() => fft.fft2([1, 2]));
  assert.throws(() => fft.fftn(a, [1], [1, 2]));
  assert.throws(() => fft.fft([1], 1, 0, "invalid"));
});
test("PCG64 NumPy reference, high seed bits, cached halves and state restoration", () => {
  const pcg = new random.PCG64(42);
  assert.equal(pcg.random_raw(), 14276969152011380360n);
  assert.equal(
    new random.PCG64(2n ** 40n + 11n).random_raw(),
    7911316369695829255n,
  );
  assert.equal(new random.PCG64([11, 256]).random_raw(), 7911316369695829255n);
  const g = random.default_rng(42);
  assert.deepEqual(
    g.integers(-50, 81, 10).tolist(),
    [-39, 51, 35, 7, 6, 62, -39, 41, -24, -38],
  );
  g.integers(10);
  const state = g.bit_generator.snapshot(),
    draw = g.integers(0, 15, 11);
  g.bit_generator.restore(state);
  close(g.integers(0, 15, 11), draw);
  assert.equal(random.default_rng(g), g);
  assert.throws(() => g.bit_generator.restore({ ...state, increment: 2n }));
  assert.throws(() => random.default_rng(-1));
  assert.throws(() => g.integers(1, 1));
  assert.equal(g.integers(7, 7, undefined, true).item(), 7);
  assert.deepEqual(g.normal(0, 1, [0, 3]).shape, [0, 3]);
});
test("distribution streams exercise rejection and tails deterministically", () => {
  const seeded = () => random.default_rng(42);
  close(
    seeded().normal(0, 1, 3),
    np.array([0.30471707975443135, -1.0399841062404955, 0.7504511958064572]),
  );
  close(
    seeded().exponential(1, 3),
    np.array([2.4042086039659947, 2.3361896558244535, 2.384760999874255]),
  );
  const g = seeded();
  for (const [array, mean, sd] of [
    [g.standard_normal(40000), 0, 1],
    [g.standard_exponential(40000), 1, 1],
    [g.uniform(0, 2, 40000), 1, Math.sqrt(1 / 3)],
    [g.gamma(0.5, 2, 40000), 1, Math.sqrt(2)],
    [g.gamma(4, 1, 40000), 4, 2],
    [g.chisquare(4, 40000), 4, Math.sqrt(8)],
    [g.standard_t(10, 40000), 0, Math.sqrt(1.25)],
  ]) {
    assert.ok(Math.abs(array.mean().item() - mean) < 0.04);
    assert.ok(Math.abs(array.std().item() - sd) < 0.08);
  }
  assert.ok(g.lognormal(0, 1, 8).gt(0).all().item());
  assert.deepEqual(
    g.multivariate_normal([1, 2], np.eye(2), [3, 4]).shape,
    [3, 4, 2],
  );
  assert.throws(() => g.chisquare(0));
  assert.throws(() => g.gamma(-1));
  assert.throws(() => g.normal(0, -2));
  assert.throws(() => g.uniform(3, 2));
});
test("sampling respects replacement, axis and probability constraints", () => {
  const g = random.default_rng(42),
    a = arange(8);
  close(np.sort(g.permutation(a)), a);
  assert.deepEqual(g.choice(10, [2, 3]).shape, [2, 3]);
  assert.equal(np.unique(g.choice(20, 20, false)).size, 20);
  close(g.choice([5, 6, 7], 4, true, [0, 1, 0]), np.full(4, 6));
  const m = arange(12).reshape(3, 4);
  g.shuffle(m, 1);
  close(np.sort(m), arange(12).reshape(3, 4));
  assert.throws(() => g.choice(4, 5, false));
  assert.throws(() => g.choice([1, 2], 1, true, [0.6, 0.6]));
  assert.throws(() => g.choice(3, 2, false, [1, 0, 0]));
});
test("NPY preserves view order, scalar shape, booleans and complex components", () => {
  const v = arange(24).reshape(4, 6).slice("::-1", "::2");
  for (const a of [
    v,
    complex(v, v.T.T.mul(-1)),
    v.gt(6),
    zeros([0, 2, 0]),
    np.array(2),
    ...[
      "uint8",
      "uint16",
      "uint32",
      "int8",
      "int16",
      "int32",
      "float32",
      "float64",
    ].map((dt) => v.astype(dt)),
  ]) {
    const data = np.save(a),
      padded = new Uint8Array(data.length + 7);
    padded.set(data, 3);
    const result = np.load(padded.subarray(3, 3 + data.length));
    close(result, a);
    assert.equal(result.dtype, a.dtype);
  }
  const raw = np.save([1, 2, 3]);
  assert.throws(() => np.load(raw.slice(1)));
  assert.throws(() => np.load(raw.slice(0, -1)));
  const bad = raw.slice();
  bad[6] = 9;
  assert.throws(() => np.load(bad));
  const invalid = raw.slice();
  invalid[8] = 22;
  assert.throws(() => np.load(invalid));
  const obj = raw.slice();
  obj.set(
    new TextEncoder().encode("|O8"),
    new TextDecoder().decode(raw).indexOf("<f8"),
  );
  assert.throws(() => np.load(obj));
});
test("NPZ validates members, handles arbitrary keys, and bounds decompression", async () => {
  const arrays = {
    temperature: arange(20),
    波: complex(2, 1),
    ["__proto__"]: np.eye(2),
  };
  for (const pack of [np.savez, np.savez_compressed]) {
    const archive = await pack(arrays),
      result = await np.loadz(archive);
    assert.equal(Object.getPrototypeOf(result), null);
    for (const [k, a] of Object.entries(arrays)) close(result[k], a);
    await assert.rejects(np.loadz(archive, 10));
    await assert.rejects(np.loadz(archive.slice(0, -4)));
    const corrupt = archive.slice();
    corrupt[60] ^= 1;
    await assert.rejects(np.loadz(corrupt));
  }
  assert.throws(() => np.savez({ "": arange(3) }));
  await assert.rejects(np.loadz(new Uint8Array(2)));
});
test("numeric text exchange with comments, quoted sign of zero and nonfinite values", () => {
  const a = np.array([
      [1, -0, Infinity],
      [3, NaN, -Infinity],
    ]),
    s = np.savetxt(a, { delimiter: ",", header: "x,y,z" });
  assert.deepEqual(np.loadtxt(s, { delimiter: "," }).tolist(), a.tolist());
  assert.deepEqual(
    np.loadtxt("name\n 1  2   # pair", { skiprows: 1, ndmin: 2 }).tolist(),
    [[1, 2]],
  );
  assert.throws(() => np.loadtxt("1,2\n3", { delimiter: "," }));
  assert.throws(() => np.loadtxt("bad"));
});
test("seeded discrete draws match NumPy across the small and large regimes", () => {
  const rng = () => random.default_rng(27);
  assert.deepEqual(rng().choice(10, 5, false).tolist(), [4, 2, 9, 1, 0]);
  assert.deepEqual(
    rng().choice(5000000000, 5, false).tolist(),
    [1569071360, 4656059326, 605985494, 1617957607, 3488681079],
  );
  assert.deepEqual(
    rng().choice(50000, 2000, false).slice(":5").tolist(),
    [11353, 4092, 36585, 20536, 14371],
  );
  assert.deepEqual(
    rng().poisson(3, 12).tolist(),
    [2, 3, 3, 3, 4, 2, 3, 2, 3, 2, 3, 7],
  );
  assert.deepEqual(
    rng().poisson(50, 12).tolist(),
    [54, 40, 63, 48, 46, 56, 56, 53, 56, 40, 72, 49],
  );
  assert.deepEqual(
    rng().binomial(10, 0.2, 12).tolist(),
    [3, 1, 1, 1, 4, 3, 0, 1, 1, 4, 2, 1],
  );
  assert.deepEqual(
    rng().binomial(500, 0.64, 12).tolist(),
    [330, 323, 342, 324, 330, 310, 317, 322, 326, 335, 313, 302],
  );
  const g = rng();
  assert.equal(g.poisson(0).item(), 0);
  assert.equal(g.binomial(15, 1).item(), 15);
  assert.equal(g.binomial(4, 0).item(), 0);
  assert.throws(() => g.poisson(Infinity));
  assert.throws(() => g.binomial(2, 1.2));
  for (const [a, b] of [
    [0.25, 0.75],
    [2, 5],
  ]) {
    const values = g.beta(a, b, 12000);
    assert.ok(values.min().item() >= 0 && values.max().item() <= 1);
    assert.ok(Math.abs(values.mean().item() - a / (a + b)) < 0.02);
  }
  assert.throws(() => g.beta(-2, 1));
  const unique = g.choice(4, 3, false, [0, 0.25, 0.5, 0.25]);
  assert.deepEqual(np.sort(unique).tolist(), [1, 2, 3]);
});

test("exact NPY integer mode round-trips signed and unsigned views, scalars and empty shapes", () => {
  const exact = { integers: "bigint" };
  for (const data of [
    BigInt64Array.of(
      7n,
      -(1n << 63n),
      -9007199254740993n,
      0n,
      (1n << 63n) - 1n,
      9n,
    ),
    BigUint64Array.of(
      7n,
      0n,
      9007199254740993n,
      1n << 63n,
      (1n << 64n) - 1n,
      9n,
    ),
  ]) {
    const view = data.subarray(1, 5);
    const bytes = np.saveNpy(new np.NpyIntegerArray(view, [2, 2]));
    const padded = new Uint8Array(bytes.length + 3);
    padded.set(bytes, 3);
    assert.throws(() => np.load(bytes), /exact/);
    const result = np.loadNpy(padded.subarray(3), exact);
    assert.ok(result instanceof np.NpyIntegerArray);
    assert.deepEqual(result.data, view);
    assert.deepEqual(result.shape, [2, 2]);
    assert.equal(
      result.dtype,
      data instanceof BigInt64Array ? "int64" : "uint64",
    );
    assert.deepEqual(np.save(result), bytes);
    result.data[0] = 4n;
    assert.deepEqual(padded.subarray(3), bytes);
    assert.deepEqual(np.load(np.save(view), exact).shape, [4]);
    assert.throws(() => np.load(bytes.subarray(0, -1), exact), /payload/);
  }
  for (const a of [
    new np.NpyIntegerArray(BigInt64Array.of(-1n), []),
    new np.NpyIntegerArray(new BigUint64Array(), [2, 0, 3]),
  ])
    assert.deepEqual(np.load(np.save(a), exact), a);
  assert.deepEqual(np.load(np.save(BigInt64Array.of(17n))).tolist(), [17]);
  assert.equal(np.load(np.save(np.array([2], "int32")), exact).dtype, "int32");
  assert.throws(
    () => new np.NpyIntegerArray(BigInt64Array.of(3n), [2]),
    /shape/,
  );
  assert.throws(() => new np.NpyIntegerArray(new Int32Array(1)), /bigint/);
  assert.throws(() => np.load(np.save([2]), { integers: "bad" }), /bigint/);
});

test("exact NPY integers convert big-endian Fortran storage to owned row-major data", () => {
  for (const ArrayType of [BigInt64Array, BigUint64Array]) {
    const raw = ArrayType.of(1n, 4n, 2n, 5n, 3n, 6n);
    const encoded = np.save(new np.NpyIntegerArray(raw, [2, 3]));
    const header = new TextDecoder()
      .decode(encoded.subarray(10, 128))
      .replace("False", "True ")
      .replace("<", ">");
    encoded.set(new TextEncoder().encode(header), 10);
    for (let i = 128; i < encoded.length; i += 8)
      encoded.subarray(i, i + 8).reverse();
    const a = np.load(encoded, { integers: "bigint" });
    assert.deepEqual(a.data, ArrayType.of(1n, 2n, 3n, 4n, 5n, 6n));
    assert.deepEqual(a.shape, [2, 3]);
  }
});
