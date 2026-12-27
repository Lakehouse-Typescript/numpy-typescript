import { python } from "./python.mjs";
import np from "numpy-typescript";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
const view = np.arange(24).reshape(4, 6).slice("::-1", "1::2"),
  complex = np.complex(view, view.sub(1));
const arrays = {
  view,
  complex,
  scalar: np.array(7.25),
  empty: np.zeros([0, 3]),
  mask: view.gt(7),
};
for (const dt of [
  "float32",
  "float64",
  "int8",
  "uint8",
  "int16",
  "uint16",
  "int32",
  "uint32",
])
  arrays[dt] = view.astype(dt);
const to64 = (x) => Buffer.from(x).toString("base64");
const payload = Object.fromEntries(
  Object.entries(arrays).map(([k, a]) => [k, to64(np.save(a))]),
);
payload.archive = to64(np.savez(arrays));
payload.compressed = to64(await np.savez_compressed(arrays));
const proc = spawnSync(
  python,
  [fileURLToPath(new URL("exchange.py", import.meta.url))],
  { encoding: "utf8", input: JSON.stringify(payload) },
);
if (proc.error) throw proc.error;
if (proc.status !== 0) throw Error(proc.stderr);
const data = JSON.parse(proc.stdout),
  bytes = (name) => Buffer.from(data[name], "base64");
for (const major of [1, 2, 3])
  assert.ok(np.array_equal(np.load(bytes(major)), view));
for (const key of ["large", "objects"])
  assert.throws(() => np.load(bytes(key)));
const expected = {
  ...arrays,
  f: view,
  half: view,
  be: view,
  complex64: complex,
  i64: view,
  u64: view,
  i32: view.astype("int32"),
  u16: view.astype("uint16"),
};
for (const name of ["archive", "compressed"]) {
  const out = await np.loadz(bytes(name));
  assert.deepEqual(Object.keys(out).sort(), Object.keys(expected).sort());
  for (const [key, a] of Object.entries(expected)) {
    assert.equal(out[key].dtype, a.dtype, key);
    assert.deepEqual(out[key].shape, a.shape, key);
    assert.ok(np.array_equal(np.real(out[key]), np.real(a)), key);
    assert.ok(np.array_equal(np.imag(out[key]), np.imag(a)), key);
  }
}
console.log(
  "Python and TypeScript exchanged NPY v1–3, stored and compressed NPZ, including Fortran order, byte swaps and complex values.",
);
