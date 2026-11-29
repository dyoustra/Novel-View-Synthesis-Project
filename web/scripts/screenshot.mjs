// Headless check of the viewer: load a URL, wait until the splat has finished loading, optionally
// run a snippet in the page, then screenshot. Uses the Chrome DevTools Protocol directly
// (Node >= 22 has a global WebSocket), with real time: --virtual-time-budget stalls the
// splat download and Spark's workers.
//
// Usage: node scripts/screenshot.mjs <url> <out.png> [js-to-eval-after-load] [width] [height]
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, js = "", width = "1280", height = "800"] = process.argv.slice(2);
if (!url || !out) {
  console.error("usage: node scripts/screenshot.mjs <url> <out.png> [js] [width] [height]");
  process.exit(2);
}
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9333 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "nvs-shot-"))}`,
  `--window-size=${width},${height}`, ...(process.env.SWIFTSHADER ? ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] : ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]),
  "--no-first-run", "--no-default-browser-check", "about:blank",
], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { target = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === "page"); }
    catch { await sleep(200); }
  }
  if (!target) throw new Error("Chrome did not start");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  const problems = [];
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === "Runtime.exceptionThrown") problems.push("exception: " + msg.params.exceptionDetails.exception?.description);
    if (msg.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(msg.params.type))
      problems.push(`${msg.params.type}: ` + msg.params.args.map((a) => a.value ?? a.description).join(" "));
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const evaluate = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Page.navigate", { url });
  const t0 = Date.now();
  let loaded = false;
  while (Date.now() - t0 < 120_000) {
    loaded = await evaluate("!!document.querySelector('#loading.done')");
    if (loaded) break;
    await sleep(500);
  }
  console.log(loaded ? `splat loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s` : "TIMEOUT waiting for splat");
  await sleep(2500); // let the fly-to / splat sort settle
  if (js) { console.log("eval:", JSON.stringify(await evaluate(js))); await sleep(800); }
  const shot = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(out, Buffer.from(shot.result.data, "base64"));
  console.log("wrote", out);
  for (const p of problems) console.log(p);
  ws.close();
} finally {
  chrome.kill();
}
