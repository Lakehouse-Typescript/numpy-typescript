import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
const local = fileURLToPath(
  new URL(
    process.platform === "win32"
      ? "../.venv/Scripts/python.exe"
      : "../.venv/bin/python",
    import.meta.url,
  ),
);
export const python =
  process.env.PYTHON ?? (existsSync(local) ? local : "python3");
