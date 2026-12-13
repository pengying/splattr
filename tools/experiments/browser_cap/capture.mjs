// usage: node capture.mjs jobs.json   (jobs: {width,height,base,runs:[{world,query,shots:[{out,pos,quat,fovy}]}]})
import puppeteer from "puppeteer-core";
import fs from "fs";
const jobs = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const browser = await puppeteer.launch({
  executablePath: "/usr/bin/google-chrome",
  headless: "new",
  args: ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu-rasterization", "--enable-unsafe-webgpu"],
  protocolTimeout: 600000,
});
const page = await browser.newPage();
page.on("console", (m) => { if (m.type() === "error") console.log("[page error]", m.text()); });
await page.setViewport({ width: jobs.width, height: jobs.height, deviceScaleFactor: 1 });
for (const run of jobs.runs) {
  const url = `${jobs.base}/?world=${run.world}&capture=1${run.query ?? ""}`;
  const t0 = Date.now();
  await page.goto(url, { waitUntil: "domcontentloaded" });
  await page.waitForFunction((w) => window.__splattrReady === w, { timeout: 600000, polling: 500 }, run.world);
  const gl = await page.evaluate(() => {
    const c = document.createElement("canvas").getContext("webgl2");
    const e = c && c.getExtension("WEBGL_debug_renderer_info");
    return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : "unknown";
  });
  console.log(`[cap] ${run.world}${run.query ?? ""} loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s (GPU: ${gl})`);
  for (const s of run.shots) {
    await page.evaluate((s) => window.__splattr.setPose(s.pos, s.quat, s.fovy), s);
    const f0 = await page.evaluate(() => window.__splattr.frame());
    await page.waitForFunction((f0) => window.__splattr.frame() > f0 + 90, { timeout: 120000, polling: 100 }, f0);
    await new Promise((r) => setTimeout(r, run.settle_ms ?? 2500));
    await page.screenshot({ path: s.out, type: "png" });
    const act = await page.evaluate(() => window.__splattr.activeSplats());
    console.log(`[cap]   ${s.out} (active splats ${act})`);
  }
}
await browser.close();
