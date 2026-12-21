// Run the test suite inside Pyodide, the CPython-on-WebAssembly runtime that
// marimo uses for browser (WASM) notebooks.
//
// Usage (from the repository root, after building a wheel into dist/):
//   npm install --no-save --prefix tests/wasm pyodide@314.0.0
//   node tests/wasm/run_pyodide_tests.mjs
//
// Set PYODIDE_INDEX_URL to a local, fully downloaded Pyodide distribution to
// run offline; otherwise packages are fetched from the Pyodide CDN.
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "../..");
const indexURL = process.env.PYODIDE_INDEX_URL;

const { loadPyodide } = indexURL
  ? await import(pathToFileURL(path.join(indexURL, "pyodide.mjs")).href)
  : await import(pathToFileURL(path.join(here, "node_modules/pyodide/pyodide.mjs")).href);
const pyodide = await loadPyodide(indexURL ? { indexURL } : {});

pyodide.FS.mkdirTree("/repo");
pyodide.FS.mount(pyodide.FS.filesystems.NODEFS, { root: repo }, "/repo");
await pyodide.loadPackage("micropip");

const wheel = fs
  .readdirSync(path.join(repo, "dist"))
  .find((f) => f.startsWith("picasso-") && f.endsWith(".whl"));
if (!wheel) throw new Error("No picasso wheel in dist/; run `uv build --wheel` first.");
pyodide.globals.set("WHEEL", `emfs:/repo/dist/${wheel}`);

// Build a valid minimal uncompressed 4D (Z=2, C=2, Y=64, X=64) uint16 TIFF buffer
// so we can exercise download_file_async (pyfetch) and skimage.io.imread offline.
function makeSyntheticTiffBytes(z = 2, c = 2, y = 64, x = 64) {
  const numIfds = z * c;
  const pixelsPerPage = y * x;
  const pageBytes = pixelsPerPage * 2;
  const entriesPerIfd = 9;
  const ifdSize = 2 + entriesPerIfd * 12 + 4;
  const headerSize = 8;
  const dataStart = headerSize + numIfds * ifdSize;
  const totalSize = dataStart + numIfds * pageBytes;

  const buf = Buffer.alloc(totalSize);
  // Little-endian TIFF header
  buf.write("II", 0, "ascii");
  buf.writeUInt16LE(42, 2);
  buf.writeUInt32LE(headerSize, 4);

  for (let i = 0; i < numIfds; i++) {
    const ifdOff = headerSize + i * ifdSize;
    const dataOff = dataStart + i * pageBytes;
    buf.writeUInt16LE(entriesPerIfd, ifdOff);
    let e = ifdOff + 2;
    const writeTag = (tag, type, count, value) => {
      buf.writeUInt16LE(tag, e);
      buf.writeUInt16LE(type, e + 2);
      buf.writeUInt32LE(count, e + 4);
      if (type === 3 && count === 1) {
        buf.writeUInt16LE(value, e + 8);
      } else {
        buf.writeUInt32LE(value, e + 8);
      }
      e += 12;
    };
    writeTag(256, 4, 1, x); // ImageWidth
    writeTag(257, 4, 1, y); // ImageLength
    writeTag(258, 3, 1, 16); // BitsPerSample
    writeTag(259, 3, 1, 1); // Compression = None
    writeTag(262, 3, 1, 1); // PhotometricInterpretation = BlackIsZero
    writeTag(273, 4, 1, dataOff); // StripOffsets
    writeTag(277, 3, 1, 1); // SamplesPerPixel
    writeTag(278, 4, 1, y); // RowsPerStrip
    writeTag(279, 4, 1, pageBytes); // StripByteCounts
    const nextIfd = i + 1 < numIfds ? ifdOff + ifdSize : 0;
    buf.writeUInt32LE(nextIfd, e);

    // Distinct spatial patterns per channel so unmixing has real signal
    const ch = i % c;
    for (let row = 0; row < y; row++) {
      for (let col = 0; col < x; col++) {
        let val = 0;
        if (ch === 0) {
          val = (row > 8 && row < 36 && col > 8 && col < 36) ? 40000 : 1000;
        } else {
          val = (row > 28 && row < 56 && col > 28 && col < 56) ? 45000 : 1200;
        }
        buf.writeUInt16LE(val, dataOff + (row * x + col) * 2);
      }
    }
  }
  return buf;
}

const tiffBytes = makeSyntheticTiffBytes(2, 2, 64, 64);
const server = http.createServer((req, res) => {
  if (req.url === "/cells3d.tif") {
    res.writeHead(200, {
      "Content-Type": "image/tiff",
      "Access-Control-Allow-Origin": "*",
    });
    res.end(tiffBytes);
  } else {
    res.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
pyodide.globals.set("TIFF_URL", `http://127.0.0.1:${server.address().port}/cells3d.tif`);

const rc = await pyodide.runPythonAsync(
  fs.readFileSync(path.join(here, "pyodide_pytest.py"), "utf8"),
);
server.close();
process.exit(Number(rc));
