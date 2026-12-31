import { createServer } from "node:http";
import { once } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const page = `<!DOCTYPE html><meta charset=utf-8><body>
<script type="importmap">{"imports":{"numpy-typescript":"/dist/index.js"}}</script>
<script type="module">
  try {
    const {np} = await import("numpy-typescript");
    const masked=np.ma.fromView({shape:[2], data:Float32Array.of(1,9), mask:Uint8Array.of(0,1)});
    if (masked.mean().get()!==1) throw Error("masked mean");
    const a=np.arange(15).reshape(3,5).slice("::-1",":");
    const cov=a.matmul(a.T).add(np.eye(3));
    const coeff=np.linalg.solve(cov,[1,2,3]);
    if (!np.allclose(cov.matmul(coeff),[1,2,3])) throw Error("solve");
    const z=np.fft.rfft2(a), restored=np.fft.irfft2(z,a.shape);
    if (!np.allclose(a,restored)) throw Error("fft");
    if (np.random.default_rng(42).integers(100).item()!==8) throw Error("PCG64");
    const archive=await np.savez_compressed({signal:a,frequency:z});
    const result=await np.loadz(archive);
    if (!np.array_equal(a,result.signal)||!np.array_equal(z.imag,result.frequency.imag)) throw Error("NPZ");
    await import("/examples/fit.mjs");
    await import("/examples/spectrum.mjs");
    document.body.dataset.test="passed";
  } catch (error) { document.body.innerText=error.stack??String(error); }
</script>`;
const server = createServer(async (req, res) => {
  if (req.url === "/") {
    res
      .writeHead(200, { "Content-Type": "text/html; charset=utf-8" })
      .end(page);
    return;
  }
  if (/^\/(dist\/(?:(?:ma|linalg)\/)?[a-z]+\.js|examples\/(fit|spectrum)\.mjs)$/.test(req.url)) {
    try {
      const file = await readFile(new URL(".." + req.url, import.meta.url));
      res.writeHead(200, { "Content-Type": "text/javascript" }).end(file);
      return;
    } catch {
      res.writeHead(404).end();
      return;
    }
  }
  res.writeHead(404).end();
});
const profile = await mkdtemp(join(tmpdir(), "numpy-browser-"));
try {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const { stdout } = await promisify(execFile)(
    process.env.CHROME ?? "google-chrome",
    [
      "--headless",
      "--disable-gpu",
      "--no-first-run",
      "--disable-background-networking",
      "--disable-default-apps",
      "--user-data-dir=" + profile,
      "--dump-dom",
      "--virtual-time-budget=15000",
      "http://127.0.0.1:" + server.address().port + "/",
    ],
    { timeout: 40000 },
  );
  if (!stdout.includes('data-test="passed"'))
    throw Error("Browser check failed. " + stdout);
  console.log(
    "Browser ES modules, both examples, solve, FFT, seeded draws and compressed NPZ passed.",
  );
} finally {
  server.close();
  await rm(profile, { force: true, recursive: true, maxRetries: 4 });
}
