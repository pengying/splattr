import puppeteer from "puppeteer-core";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new",
  args: ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"], protocolTimeout: 600000 });
const page = await browser.newPage();
await page.emulate({ viewport: { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
  userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1" });
page.on("pageerror", (e) => console.log("pageerror:", e.message));
await page.goto(`http://localhost:5173/?world=exp_full099_RM`, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => document.getElementById("loading")?.classList.contains("hidden"), { timeout: 600000, polling: 500 });
await new Promise((r) => setTimeout(r, 5000));
const shot = async (n) => page.screenshot({ path: `/home/pengying/src/splattr/data/eval_samples/touch_${n}.png` });
await shot("0");
const cdp = await page.createCDPSession();
const box = await page.evaluate(() => { const r = document.getElementById("joystick").getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; });
const t = (type, pts) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: pts });
// joystick push forward + simultaneous look drag with a second finger
await t("touchStart", [{ x: box.x, y: box.y, id: 1 }]);
for (let i = 1; i <= 10; i++) { await t("touchMove", [{ x: box.x, y: box.y - 4 * i, id: 1 }]); await new Promise((r) => setTimeout(r, 30)); }
await t("touchStart", [{ x: box.x, y: box.y - 40, id: 1 }, { x: 250, y: 400, id: 2 }]);
for (let i = 1; i <= 15; i++) { await t("touchMove", [{ x: box.x, y: box.y - 40, id: 1 }, { x: 250 - 6 * i, y: 400, id: 2 }]); await new Promise((r) => setTimeout(r, 60)); }
await t("touchEnd", []);
await new Promise((r) => setTimeout(r, 500));
await shot("1");
await browser.close();
