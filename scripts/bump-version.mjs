#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const nextVersion = process.argv[2];
if (!nextVersion || !/^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$/.test(nextVersion)) {
  console.error("Usage: node scripts/bump-version.mjs <major.minor.patch>");
  process.exit(1);
}

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function replaceFile(relPath, replacer) {
  const fullPath = resolve(repoRoot, relPath);
  const raw = readFileSync(fullPath, "utf8");
  const updated = replacer(raw);
  if (raw === updated) {
    console.warn(`No change in ${relPath}`);
  } else {
    writeFileSync(fullPath, updated, "utf8");
    console.log(`Updated ${relPath} -> ${nextVersion}`);
  }
}

replaceFile("pyproject.toml", (raw) =>
  raw.replace(/^version\s*=\s*"[^"]+"/m, `version = "${nextVersion}"`)
);

replaceFile("desktop/package.json", (raw) => {
  const data = JSON.parse(raw);
  data.version = nextVersion;
  return JSON.stringify(data, null, 2) + "\n";
});

replaceFile("desktop/package-lock.json", (raw) => {
  const data = JSON.parse(raw);
  data.version = nextVersion;
  if (data.packages?.[""]) {
    data.packages[""].version = nextVersion;
  }
  return JSON.stringify(data, null, 2) + "\n";
});

replaceFile("desktop/src-tauri/tauri.conf.json", (raw) => {
  const data = JSON.parse(raw);
  data.version = nextVersion;
  return JSON.stringify(data, null, 2) + "\n";
});

replaceFile("desktop/src-tauri/Cargo.toml", (raw) =>
  raw.replace(
    /(\[package\][\s\S]*?^version\s*=\s*)"[^"]+"/m,
    `$1"${nextVersion}"`
  )
);

console.log(
  `\nDone! Run 'cd desktop/src-tauri && cargo check' to refresh Cargo.lock for ${nextVersion}.`
);
