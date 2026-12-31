import assert from "node:assert/strict";
import test from "node:test";
import np from "numpy-typescript";

const { complex } = np;
const big = Number.MAX_VALUE,
  tiny = Number.MIN_VALUE;

test("complex division keeps finite quotients across the float64 range", () => {
  const values = [tiny, 1e-300, 1, 1e300, big];
  const z = complex(values, values);
  const identity = z.div(z);
  assert.deepEqual(identity.real.tolist(), [1, 1, 1, 1, 1]);
  assert.deepEqual(identity.imag.tolist(), [0, 0, 0, 0, 0]);
  assert.deepEqual(z.div(complex(1, 1)).real.tolist(), values);
  assert.deepEqual(z.div(z.conj()).imag.tolist(), [1, 1, 1, 1, 1]);
  assert.deepEqual(complex(1, 1).div(complex(1e308, 1e308)).item(), {
    re: 1e-308,
    im: 0,
  });
  assert.deepEqual(complex(big, big).div(complex(tiny, tiny)).item(), {
    re: Infinity,
    im: 0,
  });
});

test("rounded products do not erase a small difference", () => {
  // (1 + e) * (1 - e) rounds to 1, leaving a gap of e^2.
  const e = 2 ** -27;
  const expected = e ** 2 / (1 + (1 - e) ** 2);
  for (const scale of [2 ** -600, 1, 2 ** 600]) {
    const z = complex((1 + e) * scale, scale);
    const w = complex(scale, (1 - e) * scale);
    assert.equal(z.div(w).imag.item(), expected);
    assert.equal(
      complex(scale, -(1 + e) * scale)
        .div(w)
        .real.item(),
      expected,
    );
  }
});

test("products of very different sizes retain each component independently", () => {
  // Scaling both numerator components by 2^900 would erase the imaginary part.
  const large = 2 ** 900,
    small = 2 ** -900;
  const z = complex(large, small);
  assert.deepEqual(z.div(complex(1, 0)).item(), z.item());
  assert.deepEqual(complex(big, tiny).div(complex(3, 0)).item(), {
    re: big / 3,
    im: tiny / 3,
  });
  assert.deepEqual(complex(tiny, big).div(complex(0, 3)).item(), {
    re: big / 3,
    im: -tiny / 3,
  });
  // The ratio of the two divisor components underflows, but its contribution
  // to the imaginary part of the quotient is still representable.
  assert.deepEqual(
    complex(large, 0)
      .div(complex(2 ** 200, small))
      .item(),
    {
      re: 2 ** 700,
      im: -(2 ** -400),
    },
  );
  assert.deepEqual(complex(small, large).div(complex(small, 0)).item(), {
    re: 1,
    im: Infinity,
  });
});

test("zero and nonfinite complex divisors follow NumPy component semantics", () => {
  const x = complex([1, 0, 0], [-2, 1, 0]).div(complex(0, 0));
  assert.deepEqual(x.real.tolist(), [Infinity, NaN, NaN]);
  assert.deepEqual(x.imag.tolist(), [-Infinity, Infinity, NaN]);
  const z = complex(1, -2);
  assert.deepEqual(z.div(complex(Infinity, 0)).item(), { re: 0, im: -0 });
  assert.deepEqual(z.div(complex(0, Infinity)).item(), { re: -0, im: -0 });
  for (const divisor of [complex(Infinity, Infinity), complex(1, NaN)]) {
    assert.deepEqual(z.div(divisor).item(), { re: NaN, im: NaN });
  }
  assert.deepEqual(complex(Infinity, 2).div(complex(1, 1)).item(), {
    re: Infinity,
    im: -Infinity,
  });
});

test("complex division broadcasts four independently strided component views", () => {
  const a = np.arange(12).reshape(3, 4);
  const x = complex(a.slice("1:", "3:0:-1"), a.slice(":2", ":3"));
  const y = complex(np.arange(5).slice("3:0:-1"), np.broadcast_to(2, [3]));
  const q = x.div(y);
  assert.deepEqual(q.shape, [2, 3]);
  const restored = q.mul(y);
  assert.ok(np.allclose(restored.real, x.real));
  assert.ok(np.allclose(restored.imag, x.imag));
  q.real.fill(0);
  assert.deepEqual(a.tolist(), [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
  ]);
  assert.deepEqual(y.real.tolist(), [3, 2, 1]);
  assert.deepEqual(complex(np.zeros([2, 0])).div(complex(2, 3)).shape, [2, 0]);
  assert.throws(() => x.div(complex([1, 2])), RangeError);
});
