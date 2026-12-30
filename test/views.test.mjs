import assert from "node:assert/strict";
import { test } from "node:test";
import np, { fromView, packView, toView } from "numpy-typescript";

test("descriptors borrow a typed subarray in element coordinates or copy its logical values", () => {
  const storage = new Float32Array([11, 12, 0, 1, 2, 3, 4, 5, 13]);
  const shape = [2, 2],
    strides = [3, -1];
  const source = { data: storage.subarray(2, 8), shape, strides, offset: 2 };
  const borrowed = np.fromView(source);
  const copy = fromView(source, { copy: true });
  assert.equal(borrowed.data, source.data);
  assert.equal(borrowed.dtype, "float32");
  assert.equal(copy.dtype, "float32");
  assert.equal(copy.isContiguous, true);
  assert.equal(copy.offset, 0);
  assert.deepEqual(copy.strides, [2, 1]);
  shape[0] = 4;
  strides[1] = 2;
  assert.deepEqual(borrowed.tolist(), [
    [2, 1],
    [5, 4],
  ]);
  borrowed.set(1, 0, 42);
  assert.equal(storage[7], 42);
  assert.deepEqual(copy.tolist(), [
    [2, 1],
    [5, 4],
  ]);
  assert.deepEqual(
    np.fromView(borrowed, { copy: true }).tolist(),
    borrowed.tolist(),
  );
});

test("a shared descriptor carries the exact subarray and reversed transpose layout", () => {
  const storage = Float32Array.of(99, 10, 20, 0, 30, 40, 0, 88);
  const data = storage.subarray(1, 7);
  const view = fromView({ data, shape: [2, 2], strides: [3, 1] }).T.slice(
    "::-1",
    ":",
  );
  const shared = toView(view);
  assert.equal(Object.getPrototypeOf(shared), Object.prototype);
  assert.equal(shared.data, data);
  assert.equal(shared.shape, view.shape);
  assert.equal(shared.strides, view.strides);
  assert.deepEqual(shared, {
    data,
    shape: [2, 2],
    strides: [-1, 3],
    offset: 1,
    dtype: "float32",
    writable: true,
  });
  const restored = fromView(shared);
  assert.deepEqual(restored.tolist(), [
    [20, 40],
    [10, 30],
  ]);
  restored.set(0, 1, 42);
  assert.equal(storage[5], 42);
  assert.equal(view.get(0, 1), 42);
  view.set(1, 0, 9);
  assert.equal(restored.get(1, 0), 9);
});

test("shared views normalize defaults once and preserve broadcast write protection", () => {
  const data = Uint8Array.of(0, 1);
  let reads = 0;
  const shared = np.toView({
    get data() {
      reads++;
      return data;
    },
    shape: [2],
    dtype: "bool",
  });
  assert.equal(reads, 1);
  assert.deepEqual(shared, {
    data,
    shape: [2],
    strides: [1],
    offset: 0,
    dtype: "bool",
    writable: true,
  });
  const repeated = toView(np.broadcast_to(fromView(shared), [3, 2]));
  assert.equal(repeated.data, data);
  assert.deepEqual(repeated.strides, [0, 1]);
  assert.equal(repeated.writable, false);
  assert.equal(repeated.dtype, "bool");
  assert.throws(() => fromView(repeated).set(2, 1, false), /read-only/);
  data[0] = 1;
  assert.deepEqual(fromView(repeated).tolist(), [
    [true, true],
    [true, true],
    [true, true],
  ]);
});

test("transfer packs only visible features with an independent buffer", () => {
  const data = new Float64Array([99, 1, 2, 3, 4, 5, 6, 88]);
  const view = fromView({ data, shape: [2, 3], offset: 1 });
  const transpose = view.T.slice("::-1", ":");
  const packed = np.packView(transpose);
  assert.equal(packed.dtype, "float64");
  assert.deepEqual(packed.shape, [3, 2]);
  assert.deepEqual(packed.data, Float64Array.of(3, 6, 2, 5, 1, 4));
  assert.equal(
    packed.data.buffer.byteLength,
    6 * Float64Array.BYTES_PER_ELEMENT,
  );
  const received = structuredClone(packed, { transfer: [packed.data.buffer] });
  assert.equal(packed.data.byteLength, 0);
  assert.deepEqual(fromView(received).tolist(), transpose.tolist());
  assert.deepEqual(Array.from(data), [99, 1, 2, 3, 4, 5, 6, 88]);
  const plain = packView(view);
  assert.notEqual(plain.data.buffer, data.buffer);
  assert.equal(plain.data.length, 6);
});

test("read once from data getters, preserve booleans, and respect read-only views", () => {
  let reads = 0;
  const tensor = {
    shape: [2],
    dtype: "bool",
    get data() {
      reads++;
      return Uint8Array.of(0, 1);
    },
  };
  const packet = packView(tensor);
  assert.equal(reads, 1);
  assert.deepEqual(fromView(packet).tolist(), [false, true]);
  const source = { ...packet, shape: [3, 2], strides: [0, 1], writable: false };
  assert.throws(() => fromView(source).set(0, 1, false), /read-only/);
  const own = fromView(source, { copy: true });
  own.set(0, 1, false);
  assert.deepEqual(own.tolist(), [
    [false, false],
    [false, true],
    [false, true],
  ]);
  assert.deepEqual(packet.data, Uint8Array.of(0, 1));
});

test("all storage types, singleton and empty axes, reverse, and higher rank views pack in order", () => {
  for (const Type of [
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int8Array,
    Int16Array,
    Int32Array,
    Float32Array,
    Float64Array,
  ]) {
    const data = Type.from({ length: 30 }, (_, i) => i);
    const a = fromView({ data, shape: [5, 6] });
    const examples = [
      a.T,
      a.slice("::-2", "4:0:-1"),
      a.slice(1, "::-1"),
      a.slice(":", "1:2"),
      a.reshape(2, 3, 5).T,
      a.slice("0:0", ":"),
      a.slice(1, 2),
      np.broadcast_to(a.slice(0, 0), [3, 4]),
      np.broadcast_to(a.slice(0, 0), [4]),
    ];
    for (const view of examples) {
      const shared = toView(view);
      assert.equal(shared.data, data);
      assert.deepEqual(fromView(shared).tolist(), view.tolist());
      const packet = packView(shared);
      assert.equal(packet.data.constructor, Type);
      assert.deepEqual(Array.from(packet.data), [...view]);
      assert.deepEqual(fromView(packet).tolist(), view.tolist());
    }
  }
  assert.deepEqual(
    packView({ data: Buffer.from([1, 2, 3]), shape: [2], offset: 1 }).data,
    Uint8Array.of(2, 3),
  );
});

test("invalid metadata is rejected before accessing out-of-range storage", () => {
  const base = { data: new Float32Array(6), shape: [2, 3] };
  for (const bad of [
    { shape: undefined },
    { shape: [-1] },
    { shape: [3.5] },
    { shape: [0, Number.MAX_SAFE_INTEGER, 2] },
    { shape: [Number.MAX_SAFE_INTEGER, 2], strides: [0, 0] },
    { shape: [2, 4] },
    { offset: -1 },
    { offset: 1 },
    { offset: 0.5 },
    { shape: [0], offset: 7 },
    { strides: null },
    { strides: [2] },
    { strides: [3, -1] },
    { strides: [3, 1.25] },
    { data: [1, 2] },
    { data: new BigInt64Array(6) },
    { dtype: "int32" },
    { writable: 1 },
  ]) {
    assert.throws(() => fromView({ ...base, ...bad }));
    assert.throws(() => packView({ ...base, ...bad }));
    assert.throws(() => toView({ ...base, ...bad }));
  }
  assert.throws(() => fromView(base, { copy: "false" }), /copy/);
  assert.equal(fromView({ ...base, shape: [0], offset: 6 }).size, 0);
});
