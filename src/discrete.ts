// Stirling expansion with a separate small-k path. Near the mean, log1p
// preserves the likelihood difference used by the rejection tests.
function logPoisson(k: number, mean: number) {
  if (k < 16) {
    let result = -mean;
    for (let i = 1; i <= k; i++) result += Math.log(mean / i);
    return result;
  }
  const z = 1 / (k * k),
    error = (1 / 12 - z * (1 / 360 - z * (1 / 1260 - z / 1680))) / k;
  const d = mean - k;
  const ratio = Math.abs(d) < k * 0.5 ? Math.log1p(d / k) : Math.log(mean / k);
  return k * ratio - d - 0.5 * Math.log(2 * Math.PI * k) - error;
}
export function poissonSampler(lam: number, uniform: () => number) {
  if (!(
    lam >= 0 &&
    lam <= Number.MAX_SAFE_INTEGER - 10 * Math.sqrt(Number.MAX_SAFE_INTEGER)
  ))
    throw new RangeError("Invalid Poisson mean");
  if (lam === 0) return () => 0;
  if (lam < 10) {
    const threshold = Math.exp(-lam);
    return () => {
      let product = 1,
        n = 0;
      while ((product *= uniform()) > threshold) n++;
      return n;
    };
  }
  // Hörmann's transformed rejection method for larger means.
  const b = 0.931 + 2.53 * Math.sqrt(lam),
    a = 0.02483 * b - 0.059,
    alpha = 1.1239 + 1.1328 / (b - 3.4),
    squeeze = 0.9277 - 3.6224 / (b - 2);
  return () => {
    for (;;) {
      const u = uniform() - 0.5,
        v = uniform(),
        w = 0.5 - Math.abs(u);
      if (w === 0) continue;
      const k = Math.floor(((2 * a) / w + b) * u + lam + 0.43);
      if (w >= 0.07 && v <= squeeze) return k;
      if (
        k >= 0 &&
        (w >= 0.013 || v <= w) &&
        Math.log((v * alpha) / (a / (w * w) + b)) <= logPoisson(k, lam)
      )
        return k;
    }
  };
}
export function binomialSampler(n: number, p: number, uniform: () => number) {
  if (!(p >= 0 && p <= 1))
    throw new RangeError("Expected a probability in [0,1]");
  if (n === 0 || p === 0) return () => 0;
  const r = Math.min(p, 1 - p),
    q = 1 - r,
    mu = n * r,
    reflect = (k: number) => (p > 0.5 ? n - k : k);
  if (mu <= 30) {
    const first = Math.exp(n * Math.log1p(-r)),
      bound = Math.min(n, Math.floor(mu + 10 * Math.sqrt(mu * q + 1)));
    return () => {
      for (;;) {
        let u = uniform(),
          prob = first;
        for (let k = 0; k <= bound; k++) {
          if (u <= prob) return reflect(k);
          u -= prob;
          prob *= ((n - k) * r) / ((k + 1) * q);
        }
      }
    };
  }
  // BTPE proposals. The ratio of the two binomial masses factors into
  // independent Poisson mass ratios, avoiding large factorials.
  const mode = Math.floor(mu + r),
    center = mode + 0.5,
    radius = Math.floor(2.195 * Math.sqrt(mu * q) - 4.6 * q) + 0.5;
  const lo = center - radius,
    hi = center + radius,
    c = 0.134 + 20.5 / (15.3 + mode);
  const slope = (x: number) => x * (1 + x / 2),
    l = slope((mu + r - lo) / (mu + r - lo * r)),
    h = slope((hi - mu - r) / (hi * q));
  const box = radius * (1 + 2 * c),
    left = box + c / l,
    total = left + c / h;
  const likelihood = (k: number) =>
    logPoisson(k, mu) + logPoisson(n - k, n * q);
  const peak = likelihood(mode);
  return () => {
    for (;;) {
      const u = uniform() * total;
      let v = uniform(),
        k: number;
      if (u <= radius) return reflect(Math.floor(center - radius * v + u));
      if (u <= box) {
        const x = lo + (u - radius) / c;
        v = v * c + 1 - Math.abs(center - x) / radius;
        if (v > 1) continue;
        k = Math.floor(x);
      } else if (u <= left) {
        k = Math.floor(lo + Math.log(v) / l);
        v *= (u - box) * l;
      } else {
        k = Math.floor(hi - Math.log(v) / h);
        v *= (u - left) * h;
      }
      if (k >= 0 && k <= n && Math.log(v) <= likelihood(k) - peak)
        return reflect(k);
    }
  };
}
