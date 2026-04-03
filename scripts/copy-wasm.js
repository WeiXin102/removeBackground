/**
 * Copy WASM files from @xenova/transformers dist to public/wasm/
 * This ensures they are included in the production build output.
 * Run automatically before `npm run build`.
 */
const fs = require('fs');
const path = require('path');

const src = path.resolve(__dirname, '../node_modules/@xenova/transformers/dist');
const dest = path.resolve(__dirname, '../public/wasm');

if (!fs.existsSync(dest)) {
  fs.mkdirSync(dest, { recursive: true });
}

const wasmFiles = fs.readdirSync(src).filter((f) => f.endsWith('.wasm'));

if (wasmFiles.length === 0) {
  console.warn('Warning: No WASM files found in', src);
  process.exit(0);
}

wasmFiles.forEach((file) => {
  const srcFile = path.join(src, file);
  const destFile = path.join(dest, file);
  fs.copyFileSync(srcFile, destFile);
  const size = (fs.statSync(destFile).size / 1024).toFixed(1);
  console.log(`✓ Copied ${file} (${size} KB)`);
});

console.log(`\nTotal ${wasmFiles.length} WASM file(s) copied to public/wasm/`);
