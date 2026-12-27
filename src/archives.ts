import { type NDArray } from "./array.js";
import { type ComplexArray, type ComplexInput } from "./complex.js";
import { type Bytes, load, save } from "./io.js";
import { dim } from "./layout.js";
type Entry = {
  name: Uint8Array;
  raw: Uint8Array;
  payload: Uint8Array;
  method: number;
};
const table = Uint32Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let i = 0; i < 8; i++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  return c;
});
function crc32(bytes: Uint8Array) {
  let c = 0xffffffff;
  for (const x of bytes) c = table[(c ^ x) & 255] ^ (c >>> 8);
  return ~c >>> 0;
}
function entries(arrays: Readonly<Record<string, ComplexInput>>): Entry[] {
  return Object.entries(arrays).map(([key, a]) => {
    const name = new TextEncoder().encode(key + ".npy"),
      raw = save(a);
    if (!key || name.length >= 65536)
      throw new RangeError("Invalid array name");
    return { name, raw, payload: raw, method: 0 };
  });
}
function archive(entries: Entry[]) {
  const offset = entries.reduce(
    (n, e) => n + 30 + e.name.length + e.payload.length,
    0,
  );
  const size = entries.reduce((n, e) => n + 46 + e.name.length, 0);
  if (entries.length >= 65535 || offset + size + 22 >= 2 ** 32)
    throw new RangeError("Archive exceeds ZIP32 size");
  const out = new Uint8Array(offset + size + 22),
    v = new DataView(out.buffer);
  const u16 = (i: number, x: number) => v.setUint16(i, x, true),
    u32 = (i: number, x: number) => v.setUint32(i, x, true);
  let p = 0,
    q = offset;
  for (const { name, raw, payload, method } of entries) {
    const crc = crc32(raw);
    u32(p, 0x04034b50);
    u32(q, 0x02014b50);
    u16(q + 4, 20);
    for (const i of [p + 4, q + 6]) {
      u16(i, 20);
      u16(i + 2, 0x800);
      u16(i + 4, method);
      u16(i + 8, 33);
      u32(i + 10, crc);
      u32(i + 14, payload.length);
      u32(i + 18, raw.length);
      u16(i + 22, name.length);
    }
    u32(q + 42, p);
    out.set(name, q + 46);
    out.set(name, p + 30);
    out.set(payload, p + 30 + name.length);
    p += 30 + name.length + payload.length;
    q += 46 + name.length;
  }
  u32(q, 0x06054b50);
  u16(q + 8, entries.length);
  u16(q + 10, entries.length);
  u32(q + 12, size);
  u32(q + 16, offset);
  return out;
}
export function savez(arrays: Readonly<Record<string, ComplexInput>>) {
  return archive(entries(arrays));
}
async function transform(data: Uint8Array, inflate: boolean, max: number) {
  let stream: CompressionStream | DecompressionStream;
  try {
    stream = inflate
      ? new DecompressionStream("deflate-raw")
      : new CompressionStream("deflate-raw");
  } catch (error) {
    // Earlier Node 20 versions expose streams with only the wrapped DEFLATE format.
    if (!("process" in globalThis)) throw error;
    const builtin: string = "node:zlib";
    type Codec = (
      input: Uint8Array,
      options: { maxOutputLength: number },
      done: (error: Error | null, bytes: Uint8Array) => void,
    ) => void;
    const zlib: { inflateRaw: Codec; deflateRaw: Codec } = await import(
      builtin
    );
    const codec = inflate ? zlib.inflateRaw : zlib.deflateRaw;
    return new Promise<Uint8Array>((resolve, reject) => {
      codec(data, { maxOutputLength: Math.max(1, max) }, (err, output) =>
        err ? reject(err) : resolve(output),
      );
    });
  }
  const reader = new Blob([new Uint8Array(data)])
    .stream()
    .pipeThrough(stream)
    .getReader();
  let length = 0;
  const chunks: Uint8Array[] = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    length += value.length;
    if (length > max) {
      await reader.cancel();
      throw new RangeError("Unexpected archive entry size");
    }
    chunks.push(value);
  }
  const out = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}
export async function savez_compressed(
  arrays: Readonly<Record<string, ComplexInput>>,
) {
  const list = entries(arrays);
  for (const e of list) {
    e.method = 8;
    e.payload = await transform(e.raw, false, 2 ** 32 - 1);
  }
  return archive(list);
}
/** Read numerical .npy members directly into memory, with a total inflation bound. */
export async function loadz(input: Bytes, maxBytes = 256 * 1024 * 1024) {
  const data = input instanceof Uint8Array ? input : new Uint8Array(input),
    v = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const u16 = (i: number) => v.getUint16(i, true),
    u32 = (i: number) => v.getUint32(i, true);
  let end = data.length - 22;
  for (; end >= Math.max(0, data.length - 65557); end--)
    if (u32(end) === 0x06054b50 && end + 22 + u16(end + 20) === data.length)
      break;
  if (
    end < Math.max(0, data.length - 65557) ||
    u32(end + 4) !== 0 ||
    u16(end + 8) !== u16(end + 10)
  )
    throw new TypeError("Invalid NPZ directory");
  let q = u32(end + 16),
    remaining = dim(maxBytes);
  const directory = q,
    out: Record<string, NDArray | ComplexArray> = Object.create(null);
  if (q + u32(end + 12) !== end)
    throw new RangeError("NPZ directory length mismatch");
  for (let i = 0; i < u16(end + 10); i++) {
    if (q + 46 > end || u32(q) !== 0x02014b50 || u16(q + 8) & 1)
      throw new TypeError("Invalid archive member");
    const method = u16(q + 10),
      crc = u32(q + 16),
      length = u32(q + 20),
      expected = u32(q + 24),
      n = u16(q + 28),
      p = u32(q + 42);
    if (
      p + 30 > directory ||
      u32(p) !== 0x04034b50 ||
      u16(p + 8) !== method ||
      u16(p + 6) & 1 ||
      u16(p + 26) !== n
    )
      throw new TypeError("Invalid local file header");
    const start = p + 30 + n + u16(p + 28);
    if (q + 46 + n > end || start + length > directory || expected > remaining)
      throw new RangeError("Invalid archive bounds or size limit exceeded");
    const name = data.subarray(q + 46, q + 46 + n);
    if (!name.every((b, j) => b === data[p + 30 + j]))
      throw new TypeError("Archive name mismatch");
    q += 46 + n + u16(q + 30) + u16(q + 32);
    const path = new TextDecoder("utf-8", { fatal: true }).decode(name);
    if (!path.endsWith(".npy")) continue;
    const key = path.slice(0, -4);
    if (Object.hasOwn(out, key) || ![0, 8].includes(method))
      throw new TypeError("Duplicate array or unsupported compression method");
    remaining -= expected;
    const payload = data.subarray(start, start + length),
      raw = method === 0 ? payload : await transform(payload, true, expected);
    if (raw.length !== expected || crc32(raw) !== crc)
      throw new TypeError("Corrupt archive member");
    out[key] = load(raw);
  }
  if (q !== end) throw new RangeError("Incorrect NPZ directory size");
  return out;
}
