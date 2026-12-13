// script_runner.mjs - the sandbox process for script cells (engine/script_sandbox.py).
//
// One persistent Pyodide interpreter per run, under Deno, speaking JSON lines
// with the kernel over a SYNCHRONOUS bridge:
//
//   fd 0  frames from the kernel: init, cell, reply
//   fd 1  frames to the kernel:   ready, inited, then per cell call/select/
//         describe/answer/skill/note/ping requests and one done
//   fd 2  loader chatter and anything Pyodide writes at the C level
//
// Nothing is async after start-up: a request from Python writes one line and
// blocks on `Deno.stdin.readSync` for its reply, so a tactic call in the
// middle of a cell is an ordinary function call. No worker, no JSPI.
//
// The kernel launches this with `--quiet --no-prompt --cached-only
// --deny-import --allow-read=<the cached pyodide package>` and NOTHING else
// (the one denial is there because Deno grants remote import() by default;
// the npm: specifier below is not governed by it): no network,
// no write, no environment, no subprocess. Those flags are the boundary for
// the model's code too (Pyodide's `js` module reaches every Deno API), and
// hiding host objects is not one - measured, `process.stdout.write` still
// reached the pipe with `Deno` deleted. So the kernel treats every line on
// fd 1 as a hostile request.
//
// The sandbox-side Python library is NOT a file this process reads: it has
// no read access outside the Pyodide package, so the kernel sends the library
// source in the `init` frame.
//
// The Pyodide version must match PYODIDE_VERSION in script_sandbox.py and
// the specifier pyodide_runner.mjs pins (one cached package for both).
import { loadPyodide } from "npm:pyodide@0.28.3";

const enc = new TextEncoder();
const dec = new TextDecoder();
const chunk = new Uint8Array(1 << 16);
let pending = new Uint8Array(0);

function readLine() {
  for (;;) {
    const i = pending.indexOf(10);
    if (i >= 0) {
      const line = dec.decode(pending.subarray(0, i));
      pending = pending.slice(i + 1);
      return line;
    }
    const n = Deno.stdin.readSync(chunk);
    if (n === null) return null;
    const next = new Uint8Array(pending.length + n);
    next.set(pending);
    next.set(chunk.subarray(0, n), pending.length);
    pending = next;
  }
}

function writeLine(text) {
  const bytes = enc.encode(text + "\n");
  let off = 0;
  while (off < bytes.length) off += Deno.stdout.writeSync(bytes.subarray(off));
}

const started = performance.now();
const pyodide = await loadPyodide({
  stdout: (s) => console.error(s),
  stderr: (s) => console.error(s),
  // input() must never read the kernel's frames off fd 0: it sees EOF
  stdin: () => null,
});
// Emscripten seeds the interpreter's environment with `_`, the path of this
// runner: it names the user's home and checkout and is of no use to a cell.
// (The kernel also redacts host paths from everything a cell's reply shows.)
pyodide.runPython("import os as _os\n_os.environ.pop('_', None)\ndel _os");
pyodide.registerJsModule("toymath_host", {
  // one request out, one reply back; the library checks the reply's seq
  call(frame) {
    writeLine(frame);
    const reply = readLine();
    if (reply === null) throw new Error("the kernel closed the bridge");
    return reply;
  },
});
writeLine(JSON.stringify({
  t: "ready",
  load_ms: Math.round(performance.now() - started),
  pyodide: pyodide.version,
}));

// Installs the library as the module `toymath_script` and builds the cell
// namespace from the manifest. The two globals are removed again at once.
const BOOTSTRAP = `
import sys as _sys, types as _types
_m = _types.ModuleType("toymath_script")
exec(compile(_TOYMATH_LIBRARY, "<toymath_script>", "exec"), _m.__dict__)
_sys.modules["toymath_script"] = _m
_m._install(_TOYMATH_MANIFEST)
_toymath_run_cell = _m._run_cell
del _sys, _types, _m, _TOYMATH_LIBRARY, _TOYMATH_MANIFEST
`;

let runCell = null;
for (;;) {
  const line = readLine();
  if (line === null) break;                 // the kernel closed the bridge
  let frame;
  try {
    frame = JSON.parse(line);
  } catch {
    continue;
  }
  if (frame.t === "init" && runCell === null) {
    try {
      pyodide.globals.set("_TOYMATH_LIBRARY", String(frame.library));
      pyodide.globals.set("_TOYMATH_MANIFEST", JSON.stringify(frame.manifest));
      pyodide.runPython(BOOTSTRAP);
      runCell = pyodide.globals.get("_toymath_run_cell");
      writeLine(JSON.stringify({ t: "inited" }));
    } catch (e) {
      writeLine(JSON.stringify({
        t: "init_failed",
        error: String((e && e.message) || e).slice(-800),
      }));
    }
  } else if (frame.t === "cell" && runCell !== null) {
    // _run_cell catches everything the cell raises and returns the `done`
    // frame; an exception escaping it means the interpreter itself is gone
    let out;
    try {
      out = runCell(String(frame.code), Number(frame.n) || 0);
    } catch (e) {
      console.error("script runner: " + String((e && e.message) || e));
      Deno.exit(70);
    }
    writeLine(String(out));
  }
}
