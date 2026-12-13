import puppeteer from "puppeteer-core";
const [world, out, base] = [process.argv[2], process.argv[3], process.argv[4] || "http://localhost:5173/"];
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new",
  args: ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"], protocolTimeout: 600000 });
const page = await browser.newPage();
await page.emulate({ viewport: { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true, isLandscape: false },
  userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1" });
page.on("console", (m) => { if (m.type() === "error") console.log("console:", m.text()); });
await page.goto(`${base}?world=${world}`, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => document.getElementById("loading")?.classList.contains("hidden"), { timeout: 600000, polling: 500 });
await new Promise((r) => setTimeout(r, 6000));
await page.screenshot({ path: out + "_portrait.png" });
await page.setViewport({ width: 844, height: 390, deviceScaleFactor: 2, isMobile: true, hasTouch: true, isLandscape: true });
await new Promise((r) => setTimeout(r, 3000));
await page.screenshot({ path: out + "_landscape.png" });
console.log(await page.evaluate(() => document.getElementById("world-stats")?.textContent));
await browser.close();
