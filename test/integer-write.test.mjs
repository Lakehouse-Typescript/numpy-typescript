import test from "node:test";
import assert from "node:assert/strict";
import np from "numpy-typescript";

const integers = ["int8", "uint8", "int16", "uint16", "int32", "uint32"];

for (const [name, update] of Object.entries({
  put: (view, values) => np.put(view, [0, 3], values),
  place: (view, values) =>
    np.place(
      view,
      [
        [1, 0],
        [0, 1],
      ],
      values,
    ),
  assign: (view, values) => view.assign(values),
  setAt: (view, values) =>
    view.setAt(
      [
        [0, 1],
        [0, 1],
      ],
      values,
    ),
  copyto: (view, values) => np.copyto(view, [values]),
})) {
  test(
    name + " validates an entire integer list before mutating shared storage",
    () => {
      for (const dtype of integers) {
        const { min, max } = np.iinfo(dtype);
        const array = np.array(
          [
            [1, 2, 3],
            [4, 5, 6],
          ],
          dtype,
        );
        const view = array.T.slice("::-2", "::-1");
        for (const bad of [min - 1, max + 1, NaN, -Infinity, Infinity]) {
          assert.throws(() => update(view, [42, bad]), RangeError);
          assert.deepEqual(array.tolist(), [
            [1, 2, 3],
            [4, 5, 6],
          ]);
        }
        update(view, [min, max]);
        assert.equal(view.get(0, 0), min);
        assert.equal(view.get(1, 1), max);
      }
    },
  );
}

test("where checks both scalar choices, including unselected and empty branches", () => {
  for (const dtype of integers) {
    const { min, max } = np.iinfo(dtype);
    const a = np.array([min, max], dtype);
    assert.throws(() => np.where([true, false], max + 1, a), RangeError);
    assert.throws(() => np.where(true, a, min - 1), RangeError);
    assert.throws(
      () => np.where(false, max + 1, np.zeros(0, dtype)),
      RangeError,
    );
    assert.deepEqual(np.where([false, true], min, a).tolist(), [min, min]);
    assert.equal(np.where([true, false], 1.5, a).item(0), 1.5);
  }
});

test("put checks unused values, typed sources and repeated indices before writing", () => {
  const a = np.array([1, 2, 3], "uint8");
  assert.throws(() => np.put(a, [1], [42, 999]), RangeError);
  assert.throws(() => np.put(a, [1, 1], Int16Array.of(42, 999)), RangeError);
  assert.throws(() => np.place(a, [true, true, false], [42, -1]), RangeError);
  assert.deepEqual(a.tolist(), [1, 2, 3]);
  np.put(a, [0, 0, -1], a.slice("::-1"));
  assert.deepEqual(a.tolist(), [2, 2, 1]);
  np.place(a, [true, false, true], a.slice("::-1"));
  assert.deepEqual(a.tolist(), [1, 2, 2]);
  np.put(a, [0, 1, 2], np.array([-2, 300]).astype("uint8"));
  assert.deepEqual(a.tolist(), [254, 44, 254]);
});

test("put and place preserve boolean truth, empty selections and read-only guards", () => {
  const a = np.array([true, false, false, true]);
  np.put(a, [0, 1, 2], [0, NaN, -1]);
  assert.deepEqual(a.tolist(), [false, true, true, true]);
  np.place(a, [1, 1, 1, 1], [NaN, 0]);
  assert.deepEqual(a.tolist(), [true, false, true, false]);
  np.place(a, [0, 0, 0, 0], []);
  assert.throws(() => np.place(a, [1, 0, 0, 0], []), RangeError);
  assert.throws(() => np.put(np.broadcast_to(a, [2, 4]), [0], [1]), TypeError);
});
