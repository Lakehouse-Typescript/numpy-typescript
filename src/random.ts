import { poissonSampler, binomialSampler } from "./discrete.js";
import { type Input, NDArray, asarray, zeros } from "./array.js";
import {
  type Shape,
  dim,
  dims,
  integer,
  product,
  axisIndex,
  range,
} from "./layout.js";
import { arange } from "./create.js";
import { take } from "./indexing.js";
import { cholesky } from "./linalg.js";
export type Seed = number | bigint | readonly (number | bigint)[];
function entropy() {
  const words = new Uint32Array(4);
  if (globalThis.crypto?.getRandomValues)
    return Array.from(globalThis.crypto.getRandomValues(words));
  return Array.from(words, () => Math.floor(Math.random() * 2 ** 32));
}
// SeedSequence mixes little-endian words into four 32-bit lanes before expansion.
function seedSequence(seed: Seed) {
  const words: number[] = [];
  const inputs = typeof seed === "object" ? seed : [seed];
  for (const x of inputs) {
    if (typeof x === "number") dim(x);
    if ((typeof x !== "number" && typeof x !== "bigint") || x < 0)
      throw new RangeError("Expected nonnegative integer seeds");
    let v = BigInt(x);
    do {
      words.push(Number(v & 0xffffffffn));
      v >>= 32n;
    } while (v);
  }
  let c = 0x43b0d7e5;
  function hash(x: number, mult = 0x931e8875) {
    const y = x ^ c;
    c = Math.imul(c, mult);
    const v = Math.imul(y, c);
    return (v ^ (v >>> 16)) >>> 0;
  }
  const pool = range(4).map((i) => hash(words[i] ?? 0));
  function mix(i: number, x: number) {
    const v = Math.imul(0xca01f9dd, pool[i]) - Math.imul(0x4973f715, hash(x));
    pool[i] = (v ^ (v >>> 16)) >>> 0;
  }
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) if (i !== j) mix(j, pool[i]);
  for (const x of words.slice(4)) for (let j = 0; j < 4; j++) mix(j, x);
  c = 0x8b51f9dd;
  const next = (i: number) => BigInt(hash(pool[i], 0x58f38ded));
  return range(4).map((i) => {
    const k = (i % 2) * 2;
    return next(k) | (next(k + 1) << 32n);
  });
}
const mask64 = (1n << 64n) - 1n,
  mask128 = (1n << 128n) - 1n;
const multiplier = 0x2360ed051fc65da44385df649fccf645n;
export interface PCGState {
  state: bigint;
  increment: bigint;
  cached: number | null;
}
export class PCG64 {
  private state: bigint;
  private increment: bigint;
  private cached: number | null = null;
  constructor(seed: Seed = entropy()) {
    const [a, b, c, d] = seedSequence(seed);
    this.increment = ((((c << 64n) | d) << 1n) | 1n) & mask128;
    this.state =
      ((((a << 64n) | b) + this.increment) * multiplier + this.increment) &
      mask128;
  }
  snapshot(): PCGState {
    return {
      state: this.state,
      increment: this.increment,
      cached: this.cached,
    };
  }
  restore({ state, increment, cached }: PCGState) {
    if (
      typeof state !== "bigint" ||
      typeof increment !== "bigint" ||
      state < 0n ||
      state > mask128 ||
      increment < 0n ||
      increment > mask128 ||
      !(increment & 1n) ||
      (cached !== null && dim(cached) > 0xffffffff)
    )
      throw new RangeError("Invalid PCG64 state");
    this.state = state;
    this.increment = increment;
    this.cached = cached;
  }
  random_raw() {
    this.state = (this.state * multiplier + this.increment) & mask128;
    const x = ((this.state >> 64n) ^ this.state) & mask64,
      rot = this.state >> 122n;
    return ((x >> rot) | (x << (64n - rot))) & mask64;
  }
  uint32() {
    if (this.cached !== null) {
      const x = this.cached;
      this.cached = null;
      return x;
    }
    const x = this.random_raw();
    this.cached = Number(x >> 32n);
    return Number(x & 0xffffffffn);
  }
  double() {
    return Number(this.random_raw() >> 11n) / 2 ** 53;
  }
}
const normalR = 3.654152885361009,
  exponentialR = 7.69711747013105;
function ziggurat(normal: boolean) {
  const r = normal ? normalR : exponentialR;
  const density = normal
    ? (x: number) => Math.exp((-x * x) / 2)
    : (x: number) => Math.exp(-x);
  const inverse = normal
    ? (x: number) => Math.sqrt(-2 * Math.log(x))
    : (x: number) => -Math.log(x);
  const area = normal ? 0.004928673233974655 : (r + 1) * density(r);
  const scale = normal ? 2 ** 52 : 2 ** 53;
  const x = new Float64Array(256),
    f = new Float64Array(256),
    limit = new Float64Array(256);
  x[255] = r;
  f[255] = density(r);
  f[0] = 1;
  for (let i = 254; i > 0; i--) {
    f[i] = f[i + 1] + area / x[i + 1];
    x[i] = inverse(f[i]);
  }
  for (let i = 1; i < 256; i++)
    limit[i] = Math.floor((scale * x[i - 1]) / x[i]);
  x[0] = area / f[255];
  limit[0] = Math.floor((scale * r) / x[0]);
  return { width: x.map((v) => v / scale), f, limit, density };
}
const gaussian = ziggurat(true),
  exponentialTable = ziggurat(false);
function sample(size: Shape | undefined, fn: () => number) {
  const out = zeros(size ?? []);
  for (let i = 0; i < out.size; i++) out.data[i] = fn();
  return out;
}
function scaleCheck(scale: number) {
  if (!(scale >= 0)) throw new RangeError("Expected a nonnegative scale");
}
export class Generator {
  readonly bit_generator: PCG64;
  constructor(seed?: Seed | PCG64) {
    this.bit_generator = seed instanceof PCG64 ? seed : new PCG64(seed);
  }
  random(size?: Shape) {
    return sample(size, () => this.bit_generator.double());
  }
  uniform(low = 0, high = 1, size?: Shape) {
    if (!Number.isFinite(high - low) || high < low)
      throw new RangeError("Invalid uniform interval");
    return sample(size, () => low + (high - low) * this.bit_generator.double());
  }
  private bounded(n: number) {
    if (n === 1) return 0;
    if (n === 2 ** 32) return this.bit_generator.uint32();
    const bits = n < 2 ** 32 ? 32n : 64n,
      limit = 1n << bits,
      bound = BigInt(n),
      threshold = limit % bound;
    for (;;) {
      const x =
          bits === 32n
            ? BigInt(this.bit_generator.uint32())
            : this.bit_generator.random_raw(),
        m = x * bound;
      if ((m & (limit - 1n)) >= threshold) return Number(m >> bits);
    }
  }
  integers(low: number, high?: number, size?: Shape, endpoint = false) {
    if (high === undefined) {
      high = low;
      low = 0;
    }
    const n = integer(integer(high) - integer(low) + Number(endpoint));
    if (n <= 0) throw new RangeError("Integer interval is empty");
    return sample(size, () => low + this.bounded(n));
  }
  private draw(normal: boolean): number {
    const gen = this.bit_generator,
      { width, f, limit, density } = normal ? gaussian : exponentialTable;
    for (;;) {
      const raw = gen.random_raw(),
        idx = Number((normal ? raw : raw >> 3n) & 255n);
      const magnitude = Number(
        normal ? (raw >> 9n) & 0xfffffffffffffn : raw >> 11n,
      );
      const x = magnitude * width[idx] * (normal && raw & 256n ? -1 : 1);
      if (magnitude < limit[idx]) return x;
      if (!idx) {
        if (!normal) return exponentialR - Math.log1p(-gen.double());
        for (;;) {
          const t = -Math.log1p(-gen.double()) / normalR;
          if (-2 * Math.log1p(-gen.double()) > t * t)
            return (magnitude & 256 ? -1 : 1) * (normalR + t);
        }
      }
      if (f[idx] + (f[idx - 1] - f[idx]) * gen.double() < density(x)) return x;
    }
  }
  standard_normal(size?: Shape) {
    return sample(size, () => this.draw(true));
  }
  normal(loc = 0, scale = 1, size?: Shape) {
    scaleCheck(scale);
    return sample(size, () => loc + scale * this.draw(true));
  }
  lognormal(mean = 0, sigma = 1, size?: Shape) {
    return this.normal(mean, sigma, size).map(Math.exp);
  }
  standard_exponential(size?: Shape) {
    return sample(size, () => this.draw(false));
  }
  exponential(scale = 1, size?: Shape) {
    scaleCheck(scale);
    return sample(size, () => scale * this.draw(false));
  }
  private gammaDraw(shape: number): number {
    if (shape === 0) return 0;
    if (shape === 1) return this.draw(false);
    if (shape < 1) {
      for (;;) {
        const u = this.bit_generator.double(),
          v = this.draw(false);
        if (u <= 1 - shape) {
          const x = u ** (1 / shape);
          if (x <= v) return x;
        } else {
          const y = -Math.log((1 - u) / shape),
            x = (1 - shape + shape * y) ** (1 / shape);
          if (x <= v + y) return x;
        }
      }
    }
    const d = shape - 1 / 3,
      c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = this.draw(true),
        v = (1 + c * x) ** 3;
      if (v <= 0) continue;
      const u = this.bit_generator.double();
      if (
        u < 1 - 0.0331 * x ** 4 ||
        Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))
      )
        return d * v;
    }
  }
  gamma(shape: number, scale = 1, size?: Shape) {
    if (!Number.isFinite(shape) || shape < 0)
      throw new RangeError("Expected finite nonnegative shape");
    scaleCheck(scale);
    return sample(size, () => scale * this.gammaDraw(shape));
  }
  chisquare(df: number, size?: Shape) {
    if (!(df > 0)) throw new RangeError("Expected positive degrees of freedom");
    return this.gamma(df / 2, 2, size);
  }
  standard_t(df: number, size?: Shape) {
    if (!(df > 0) || !Number.isFinite(df))
      throw new RangeError("Expected positive finite degrees of freedom");
    return sample(
      size,
      () =>
        (Math.sqrt(df / 2) * this.draw(true)) /
        Math.sqrt(this.gammaDraw(df / 2)),
    );
  }
  multivariate_normal(mean: Input, cov: Input, size: Shape = []) {
    const mu = asarray(mean),
      l = cholesky(cov);
    if (mu.ndim !== 1 || l.ndim !== 2 || l.shape[0] !== mu.size)
      throw new RangeError("Expected matching mean and covariance");
    return this.standard_normal([...dims(size), mu.size])
      .matmul(l.T)
      .add(mu);
  }
  poisson(lam = 1, size?: Shape) {
    return sample(
      size,
      poissonSampler(lam, () => this.bit_generator.double()),
    );
  }
  binomial(n: number, p: number, size?: Shape) {
    return sample(
      size,
      binomialSampler(dim(n), p, () => this.bit_generator.double()),
    );
  }
  beta(a: number, b: number, size?: Shape) {
    if (!(a > 0 && b > 0 && Number.isFinite(a) && Number.isFinite(b)))
      throw new RangeError("Expected positive finite beta parameters");
    return sample(size, () => {
      if (a <= 1 && b <= 1) {
        if (a < 3e-103 && b < 3e-103)
          return Number(this.bit_generator.double() < a / (a + b));
        for (;;) {
          const u = this.bit_generator.double(),
            v = this.bit_generator.double(),
            x = u ** (1 / a),
            y = v ** (1 / b);
          if (x + y > 1) continue;
          if (x + y > 0) return x / (x + y);
          const d = Math.log(u) / a - Math.log(v) / b;
          return 1 / (1 + Math.exp(-d));
        }
      }
      const x = this.gammaDraw(a),
        y = this.gammaDraw(b);
      return x / (x + y);
    });
  }
  private shuffleIndices(n: number) {
    const order = arange(n);
    for (let i = n - 1; i > 0; i--) {
      const mask = 2 ** (32 - Math.clz32(i)) - 1;
      let j: number;
      do {
        j = (this.bit_generator.uint32() & mask) >>> 0;
      } while (j > i);
      const x = order.data;
      [x[i], x[j]] = [x[j], x[i]];
    }
    return order;
  }
  permutation(value: Input, axis = 0) {
    const a = typeof value === "number" ? arange(dim(value)) : asarray(value),
      k = axisIndex(axis, a.ndim);
    return take(a, this.shuffleIndices(a.shape[k]), k);
  }
  shuffle(a: NDArray, axis = 0) {
    a.assertWritable();
    a.assign(this.permutation(a, axis));
  }
  private subset(n: number, count: number) {
    const tail = n > 10000 && count > Math.floor(n / 50);
    const order = tail ? arange(n) : zeros(count);
    if (!tail) {
      // Floyd's algorithm uses space proportional to the requested sample.
      const chosen = new Set<number>();
      for (let j = n - count; j < n; j++) {
        const draw = this.bounded(j + 1),
          k = chosen.has(draw) ? j : draw;
        chosen.add(k);
        order.data[j - (n - count)] = k;
      }
    }
    for (let i = order.size - 1; i >= Math.max(1, order.size - count); i--) {
      const j = this.bounded(i + 1),
        x = order.data;
      [x[i], x[j]] = [x[j], x[i]];
    }
    return tail ? order.slice({ start: n - count }).copy() : order;
  }
  choice(value: Input, size: Shape = [], replace = true, p?: Input, axis = 0) {
    const a = typeof value === "number" ? null : asarray(value),
      k = axisIndex(axis, a?.ndim ?? 1);
    const n = a ? a.shape[k] : dim(value as number),
      s = dims(size),
      count = product(s);
    if ((!replace && count > n) || (count && !n))
      throw new RangeError("Sample exceeds population");
    let ix: NDArray;
    if (p !== undefined) {
      const w = asarray(p);
      if (
        w.ndim !== 1 ||
        w.size !== n ||
        w.lt(0).any().item() ||
        !(Math.abs(w.sum().item() - 1) < 1.5e-8) ||
        (!replace && w.gt(0).sum().item() < count)
      )
        throw new RangeError("Invalid probabilities");
      const weights = Float64Array.from(w),
        cdf = new Float64Array(n);
      ix = zeros(s);
      let found = 0;
      while (found < count) {
        let total = 0;
        for (let j = 0; j < n; j++) cdf[j] = total += weights[j];
        const needed = count - found;
        for (let i = 0; i < needed; i++) {
          const r = this.bit_generator.double() * total;
          let l = 0,
            h = n;
          while (l < h) {
            const m = Math.floor((l + h) / 2);
            if (cdf[m] <= r) l = m + 1;
            else h = m;
          }
          if (l === n || !weights[l]) continue;
          ix.data[found++] = l;
          if (!replace) weights[l] = 0;
        }
      }
    } else if (replace) ix = count ? this.integers(0, n, s) : zeros(s);
    else ix = this.subset(n, count).reshape(s);
    return a ? take(a, ix, k) : ix;
  }
}
export function default_rng(seed?: Seed | PCG64 | Generator) {
  return seed instanceof Generator ? seed : new Generator(seed);
}
