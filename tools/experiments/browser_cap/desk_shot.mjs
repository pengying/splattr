import puppeteer from "puppeteer-core";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new",
  args: ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"], protocolTimeout: 600000 });
const page = await browser.newPage(); await page.setViewport({ width: 1600, height: 900 });
page.on("pageerror", (e) => console.log("pageerror:", e.message));
await page.goto(process.argv[2], { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => document.getElementById("loading")?.classList.contains("hidden"), { timeout: 600000, polling: 500 });
await new Promise((r) => setTimeout(r, 6000));
await page.screenshot({ path: process.argv[3] });
console.log(await page.evaluate(() => [document.getElementById("btn-quality")?.textContent?.trim(), document.getElementById("btn-cas")?.textContent?.trim(), document.getElementById("world-stats")?.textContent]));
await browser.close();
