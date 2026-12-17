import { spawnSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

if (process.platform !== "darwin") {
  console.log(`Skipping macOS ScreenCaptureKit helper build on ${process.platform}.`);
  process.exit(0);
}

const scriptDir = dirname(fileURLToPath(import.meta.url));
const shPath = resolve(scriptDir, "build-macos-helpers.sh");
const res = spawnSync("bash", [shPath], { stdio: "inherit" });
process.exit(res.status ?? 1);
