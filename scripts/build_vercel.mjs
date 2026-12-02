import fs from "node:fs";
import path from "node:path";

const rootDir = process.cwd();
const distDir = path.join(rootDir, "dist");
const staticSrcDir = path.join(rootDir, "static");
const staticDestDir = path.join(distDir, "static");
const indexSrc = path.join(rootDir, "templates", "index.html");
const indexDest = path.join(distDir, "index.html");

function copyRecursive(src, dest, skipDirNames = new Set()) {
  if (!fs.existsSync(src)) return;
  const stat = fs.statSync(src);
  if (stat.isDirectory()) {
    const base = path.basename(src);
    if (skipDirNames.has(base)) return;
    fs.mkdirSync(dest, { recursive: true });
    for (const entry of fs.readdirSync(src)) {
      copyRecursive(path.join(src, entry), path.join(dest, entry), skipDirNames);
    }
  } else {
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(src, dest);
  }
}

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distDir, { recursive: true });

if (!fs.existsSync(indexSrc)) {
  throw new Error(`Missing source file: ${indexSrc}`);
}
fs.copyFileSync(indexSrc, indexDest);

copyRecursive(staticSrcDir, staticDestDir, new Set(["audio"]));
console.log("Built Vercel static bundle into dist/");
