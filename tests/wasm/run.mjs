// Runs an Emscripten-built CWUA test program in node, with Dawn's `webgpu`
// npm package standing in for a browser's navigator.gpu.
//   node --experimental-wasm-jspi run.mjs prog.mjs [args...]
// The program's environment is node's (CWUA_* variables reach getenv).
// CWUA_NODE_MODULES names the node_modules directory holding `webgpu`.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const require = createRequire(path.join(process.env.CWUA_NODE_MODULES || '.', 'x.js'));
const { create, globals } = require('webgpu');

Object.assign(globalThis, globals);
Object.defineProperty(globalThis, 'navigator', { value: { gpu: create([]) }, configurable: true });

const { default: factory } = await import(pathToFileURL(path.resolve(process.argv[2])).href);

// Exit when the program does: right after main, or later if main left a main
// loop running. Uncaught errors (aborts, traps) exit with status 1.
let exited = null;
process.on('uncaughtException', (e) => { console.error(e); process.exit(1); });
try {
  await factory({
    arguments: process.argv.slice(3),
    preRun: [(m) => { Object.assign(m.ENV, process.env); }],
    onExit: (c) => { exited = c; process.exit(c); },
  });
} catch (e) {
  if (e && e.name === 'ExitStatus') process.exit(e.status);
  console.error(e);
  process.exit(1);
}
if (exited !== null) process.exit(exited);
