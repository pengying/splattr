import puppeteer from "puppeteer-core";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new",
  args: ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--disable-gpu-vsync", "--disable-frame-rate-limit"], protocolTimeout: 600000 });
const page = await browser.newPage(); await page.setViewport({ width: Number(process.env.W || 1920), height: Number(process.env.H || 1080), deviceScaleFactor: 1 });
for (const q of process.argv.slice(3)) {
  await page.goto(`http://localhost:5173/?world=${process.argv[2]}&capture=1${q}`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction((w) => window.__splattrReady === w, { timeout: 600000, polling: 500 }, process.argv[2]);
  await new Promise((r) => setTimeout(r, 4000));
  const f0 = await page.evaluate(() => window.__splattr.frame()); const t0 = Date.now();
  await new Promise((r) => setTimeout(r, 5000));
  const f1 = await page.evaluate(() => window.__splattr.frame());
  const act = await page.evaluate(() => [window.__splattr.activeSplats(), window.__splattr.lodBudget()]); console.log(`active=${JSON.stringify(act)} ${q || "(default)"}: ${((f1 - f0) / ((Date.now() - t0) / 1000)).toFixed(1)} fps @1920x1080 (headless, uncapped?)`);
}
await browser.close();
