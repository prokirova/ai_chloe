import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const windows = process.platform === "win32";
const root = fileURLToPath(new URL("../../", import.meta.url));
const venv = root + (windows ? ".venv/Scripts/python.exe" : ".venv/bin/python");
const python = existsSync(venv) ? venv : (windows ? "python" : "python3");

function run(bin, args) {
  const result = spawnSync(bin, args, { stdio: "inherit" });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}

run(python, ["scripts/freeze.py"]);
const bundle = windows ? "nsis" : "app,dmg";
const resources = { "../../build/desktop/dist/chloe-runtime/": "runtime/" };
run(process.execPath, ["node_modules/@tauri-apps/cli/tauri.js", "build",
  "--config", JSON.stringify({ bundle: { resources } }), "--bundles", bundle,
  ...process.argv.slice(2)]);
