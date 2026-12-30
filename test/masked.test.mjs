import assert from "node:assert/strict";
import test from "node:test";
import np from "../dist/index.js";

test("mask and data strides remain independent through views and reductions", () => {
  const data = np.array([
    [4, 2, 0],
    [1, 7, 9],
  ]).T;
  const mask = np.array([
    [false, true],
    [true, true],
    [false, false],
  ]);
  const m = new np.ma.MaskedArray(data, mask);
  assert.deepEqual(m.count(0).tolist(), [2, 1]);
  assert.deepEqual(m.count(1, true).tolist(), [[1], [0], [2]]);
  assert.deepEqual(m.sum(1).filled(-1).tolist(), [4, -1, 9]);
  assert.deepEqual(m.mean(1).filled(-1).tolist(), [4, -1, 4.5]);
  assert.equal(m.mean().get(), 13 / 3);
  const v = m.T.slice(":", "::-1");
  assert.deepEqual(v.filled(-1).tolist(), [
    [0, -1, 4],
    [9, -1, -1],
  ]);
  assert.equal(v.get(1, -1), null);
  assert.equal(v.get(0, 0), 0);
  assert.deepEqual(v.mean({ axis: -1, keepdims: true }).filled(0).tolist(), [
    [2],
    [9],
  ]);
  const b = np.ma.toArrowBuffers(v.slice(0));
  assert.equal(b.type, "float64");
  assert.deepEqual(b.data, Float64Array.of(0, 0, 4));
  assert.deepEqual(b.nullBitmap, Uint8Array.of(5));
  assert.equal(b.nullCount, 1);
  assert.equal(data.get(1, 0), 2);
});

test("valid NaNs and missing values have separate masks", () => {
  const data = Float32Array.of(NaN, -0, Infinity, 5, 4, 0);
  const mask = Uint8Array.of(0, 0, 1, 0, 1, 1);
  const m = np.ma.fromView({ data, shape: [2, 3], mask });
  assert.equal(m.data.data, data);
  assert.equal(m.mask.data, mask);
  assert.equal(m.get(0, 0), NaN);
  assert.equal(m.get(0, 2), null);
  assert.equal(m.get(0, 1), -0);
  assert.deepEqual(m.count(0).tolist(), [2, 1, 0]);
  assert.deepEqual(m.sum(0).mask.tolist(), [false, false, true]);
  assert.deepEqual(m.mean(0).mask.tolist(), [true, false, true]);
  assert.equal(m.mean().get(), NaN);
  assert.equal(np.ma.toArrowBuffers(m.slice(":", 2)).nullCount, 2);
  const empty = m.slice(":0");
  assert.deepEqual(empty.shape, [0, 3]);
  assert.equal(empty.sum().get(), null);
  assert.deepEqual(empty.mean(0).mask.tolist(), [true, true, true]);
  assert.deepEqual(empty.count(0).tolist(), [0, 0, 0]);
});

function primitive(data, type, invalid = [], offset = 0) {
  const missing = new Set(invalid);
  const length = data.length - offset;
  const validity = new Uint8Array(Math.ceil(data.length / 8)).fill(255);
  for (const i of missing) {
    const bit = i + offset;
    validity[bit >>> 3] &= ~(1 << (bit & 7));
  }
  return {
    type,
    offset,
    length,
    nullCount: missing.size,
    buffers: [
      validity,
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    ],
    children: [],
    isValid: (i) => !missing.has(i),
    get: (i) => (missing.has(i) ? null : data[offset + i]),
  };
}

test("Arrow slices combine list offsets, child offsets and both levels of validity", () => {
  const data = Int16Array.of(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21);
  const child = primitive(data.subarray(1), "int16", [3, 9], 1);
  const matrix = {
    type: { kind: "fixedSizeList", size: 2 },
    children: [child],
    length: 3,
    offset: 1,
    nullCount: 1,
    isValid: (i) => i !== 1,
    get() {
      throw new Error("Expected column buffers");
    },
  };
  const a = np.ma.fromArrow(matrix);
  assert.equal(a.data.data.buffer, data.buffer);
  assert.deepEqual(a.filled(-1).tolist(), [
    [14, -1],
    [-1, -1],
    [18, 19],
  ]);
  assert.throws(() => a.data.fill(1), /read-only/);
  const owned = np.ma.fromArrow(matrix, { copy: true });
  owned.data.fill(3);
  assert.deepEqual(owned.filled(-1).tolist(), [
    [3, -1],
    [-1, -1],
    [3, 3],
  ]);
  assert.equal(a.get(0, 0), 14);
  assert.throws(() => np.ma.fromArrow({ ...matrix, length: 6 }), /exceeds/);
  assert.throws(() => np.ma.fromArrow({ ...child, type: "int64" }), /dtype/);
  assert.throws(() => np.ma.toArrowBuffers(a), /one-dimensional/);
});

test("Arrow boolean packing spans bytes and misaligned numeric storage is copied", () => {
  const bool = np.ma.fromArrow(
    primitive(
      Uint8Array.of(1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1),
      "bool",
      [1, 4, 7],
      1,
    ),
  );
  const out = np.ma.toArrowBuffers(bool);
  assert.equal(out.nullCount, 3);
  assert.deepEqual(out.nullBitmap, Uint8Array.of(109, 3));
  assert.deepEqual(out.data, Uint8Array.of(65, 3));
  const raw = new Uint8Array(9);
  raw.set(new Uint8Array(Float32Array.of(1.5, -2).buffer), 1);
  const v = primitive(raw.subarray(1), "float32");
  v.length = 2;
  const numbers = np.ma.fromArrow(v);
  assert.deepEqual(numbers.data.tolist(), [1.5, -2]);
  assert.notEqual(numbers.data.data.buffer, raw.buffer);
  assert.throws(() => np.ma.fromArrow({ ...v, length: 3 }), /exceed/);
});

test("masked array views require compatible storage", () => {
  const a = {
    data: Float32Array.of(1, 2),
    shape: [2],
    mask: Uint8Array.of(0, 1),
  };
  assert.throws(
    () => np.ma.fromView({ ...a, mask: Uint8Array.of(0, 3) }),
    /zero or one/,
  );
  assert.throws(() => np.ma.fromView({ ...a, shape: [1] }), /one value/);
  assert.throws(
    () => np.ma.fromView({ ...a, mask: new Uint8Array(1) }),
    /one value/,
  );
  assert.throws(() => np.ma.fromView({ ...a, offset: 0 }), /packed/);
  assert.throws(
    () => new np.ma.MaskedArray(np.zeros([1]), np.zeros([1])),
    /boolean/,
  );
  assert.throws(
    () => new np.ma.MaskedArray(np.zeros([1]), np.zeros([2], "bool")),
    /shape/,
  );
});
