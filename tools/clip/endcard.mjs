// End card: the last frame of the climax, blurred, under the game's wordmark.
import { chromium } from 'playwright';
import { readFileSync } from 'fs';
const [bg, out, gen] = process.argv.slice(2);
const b64 = readFileSync(bg).toString('base64');
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
await page.setContent(`<!doctype html><html><body style="margin:0;background:#05070b;overflow:hidden">
<div style="position:absolute;inset:-40px;background:url(data:image/jpeg;base64,${b64}) center/cover;filter:blur(18px) brightness(0.32) saturate(1.1)"></div>
<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,Inter,sans-serif">
  <div style="font-size:200px;font-weight:900;letter-spacing:-0.05em;line-height:0.9;background:linear-gradient(180deg,#fff 30%,#9fb0cc 100%);-webkit-background-clip:text;background-clip:text;color:transparent">BUMP<span style="-webkit-text-fill-color:#ffe14d">.</span></div>
  <div style="margin-top:34px;color:#c9d2e3;font-size:30px;font-weight:700;letter-spacing:0.14em;text-transform:uppercase">bumper-car crews that evolve to rob each other</div>
  <div style="margin-top:16px;color:#8a94a8;font-size:24px;font-weight:600;letter-spacing:0.06em">${gen} generations of neuroevolution · every match replays in your browser</div>
</div></body></html>`);
await page.waitForTimeout(300);
await page.screenshot({ path: out });
await browser.close();
