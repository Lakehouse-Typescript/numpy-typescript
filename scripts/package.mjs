import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
const cwd = mkdtempSync(join(tmpdir(), "numpy-consumer-"));
function run(cmd, args, dir = cwd) {
  return execFileSync(cmd, args, {
    cwd: dir,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  }).trim();
}
try {
  const archive = run(
    "npm",
    ["pack", "--silent", "--pack-destination", cwd],
    process.cwd(),
  )
    .split("\n")
    .at(-1);
  writeFileSync(
    join(cwd, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  run("npm", [
    "install",
    "--offline",
    "--no-audit",
    "--no-fund",
    "--ignore-scripts",
    join(cwd, archive),
  ]);
  const base = join(cwd, "node_modules", "numpy-typescript");
  const pkg = JSON.parse(readFileSync(join(base, "package.json"), "utf8"));
  assert.equal(Object.keys(pkg.dependencies ?? {}).length, 0);
  for (const name of [
    "README.md",
    "LICENSE",
    "NOTICE",
    "FEATURES.md",
    "dist/index.d.ts",
  ])
    assert.ok(readFileSync(join(base, name)).length);
  const types = readFileSync("test/types.ts", "utf8").replace(
    "../src/index.js",
    "numpy-typescript",
  );
  writeFileSync(join(cwd, "check.ts"), types);
  run(resolve("node_modules/.bin/tsc"), [
    "--noEmit",
    "--module",
    "NodeNext",
    "--target",
    "ES2022",
    "--strict",
    "check.ts",
  ]);
  const fit = run(process.execPath, [join(base, "examples/fit.mjs")]);
  assert.equal(
    fit,
    "Fee 3.00, rate 2.00/km\nEstimated fare for 12 km: 27.00\nRank 2, squared error 0.06",
  );
  const spectrum = run(process.execPath, [join(base, "examples/spectrum.mjs")]);
  assert.equal(spectrum, "Peak frequency: 37 Hz\nSignal recovered: true");
  run(process.execPath, [
    "--input-type=module",
    "-e",
    `
   import np, {linalg} from "numpy-typescript";
   const z = np.fft.rfft([1,2,3,4]);
   const archive = np.savez({ A: np.eye(2), z });
   const { A, z: stored } = await np.loadz(archive);
   if (!np.array_equal(linalg.solve(A,[3,4]),[3,4]) || !np.array_equal(stored.real, z.real)) throw Error("consumer import");
 `,
  ]);
  console.log(
    "Installed " +
      archive +
      " offline. Public types, consumer imports, file exchange and both examples passed.",
  );
} finally {
  rmSync(cwd, { force: true, recursive: true });
}
