import np, {
  NDArray,
  ComplexArray,
  array,
  add,
  load,
  linalg,
  random,
  fft,
  type Input,
  type DType,
  type Shape,
  type List,
  type Index,
  type PCGState,
} from "../src/index.js";
function expect<T>(_x: T) {}
const source = [
  [1, 2],
  [3, 4],
] as const;
const shape: Shape = [2, 2] as const;
const dtype: DType = "float32";
const a = array(source, { dtype });
const mask = a.gt(1);
const indices: Index[] = [mask];
expect<NDArray>(a.index(...indices));
expect<NDArray>(add(a, [2, 3]));
expect<List>(a.tolist());
expect<number>(a.get(-1, 0));
expect<NDArray>(a.set([0, 1], 5).set(1, 1, true));
expect<NDArray>(np.arange(4).reshape(shape).T.slice("::-1", np.slice(0, 2)));
expect<NDArray>(np.asarray(new Float32Array([1, 2])).mul(2));
expect<NDArray>(a.mean({ axis: [0, 1], keepdims: true }));
expect<NDArray>(np.var(a, { axis: 0, ddof: 1 }));
expect<number>(a.sum().item());
expect<NDArray>(np.where(mask, a, 1));
expect<NDArray[]>(np.where(mask));
expect<NDArray>(np.hstack([source, source]));
expect<NDArray>(linalg.solve(source, [1, 2]));
expect<[NDArray, NDArray, number, NDArray]>(linalg.lstsq(source, [1, 2]));
expect<NDArray>(np.linalg.pinv(source));
expect<NDArray>(np.einsum("ji,jk->ik", a, a));
expect<ComplexArray>(fft.fftshift(fft.rfft(source)));
expect<NDArray>(fft.fftshift(a));
expect<NDArray>(np.abs(np.complex(a, a)));
expect<NDArray | ComplexArray>(load(np.save(a)));
expect<Promise<Record<string, NDArray | ComplexArray>>>(
  np.loadz(np.savez({ a })),
);
const rng = random.default_rng(1234n);
expect<PCGState>(rng.bit_generator.snapshot());
expect<NDArray>(rng.normal(0, 1, shape));
expect<Input>(a);
expect<NDArray>(np.polyfit([0, 1], [2, 3], 1));
// @ts-expect-error A dtype names a supported storage type.
np.zeros(2, "string");
// @ts-expect-error Array inputs use numeric or boolean values.
array([1, "x"]);
// @ts-expect-error Reduction axes use integer indices.
a.mean("rows");
// @ts-expect-error Real FFT accepts a real input.
fft.rfft(np.complex([1], [2]));
// @ts-expect-error Shapes use numeric dimensions.
np.ones([2, "3"]);
// @ts-expect-error Shapes are immutable.
a.shape[0] = 5;
const ids = new np.NpyIntegerArray(BigUint64Array.of(1n, 1n << 63n), [1, 2]);
const decoded = np.loadNpy(np.saveNpy(ids), { integers: "bigint" });
if (decoded instanceof np.NpyIntegerArray) {
  expect<bigint>(decoded.data[0]);
  expect<"int64" | "uint64">(decoded.dtype);
  expect<Uint8Array>(np.save(decoded));
}
expect<Uint8Array>(np.save(BigInt64Array.of(-1n)));
// @ts-expect-error Integer interchange uses bigint storage.
new np.NpyIntegerArray(new Int32Array());

const featureView = {
  data: new Float32Array(8),
  shape: [2, 2],
  strides: [4, 1],
  offset: 1,
} as const;
expect<np.ArrayView>(featureView);
expect<NDArray>(np.fromView(featureView, { copy: true }));
const shared = np.toView(np.fromView(featureView).T);
expect<Required<np.ArrayView>>(shared);
expect<readonly number[]>(shared.strides);
expect<number>(shared.offset);
expect<NDArray>(np.fromView(shared));
// @ts-expect-error The shared descriptor carries data and layout only.
shared.get(0, 1);
const packet = np.packView(shared);
expect<np.PackedView>(packet);
expect<ArrayBuffer>(packet.data.buffer);
expect<NDArray>(np.fromView(packet));
// @ts-expect-error Use a numeric typed buffer.
np.fromView({ shape: [1], data: [1] });
// @ts-expect-error A buffer descriptor always carries its shape.
np.fromView({ data: new Float32Array(8) });

const masked = np.ma.fromView({
  data: new Float64Array(6),
  shape: [2, 3],
  mask: new Uint8Array(6),
});
expect<np.ma.MaskedArray>(masked.T);
expect<number | null>(masked.get(1, 1));
expect<NDArray>(masked.mean(0).filled(NaN));
expect<NDArray>(masked.count({ axis: 1, keepdims: true }));
expect<DType>(np.ma.toArrowBuffers(masked.slice(":", 1)).type);
// @ts-expect-error A masked view requires one mask byte per value.
np.ma.fromView({ data: new Float32Array(3), shape: [3] });
