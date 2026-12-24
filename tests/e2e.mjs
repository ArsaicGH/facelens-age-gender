/**
 * FaceLens E2E smoke test — Playwright Core + a locally installed Edge/Chrome.
 *
 * Usage:
 *   npm install
 *   npm run test:e2e
 *   BASE_URL=https://arsaic-facelens.hf.space npm run test:e2e
 *
 * Optional env:
 *   BROWSER_PATH=/path/to/chrome-or-edge   (auto-detected when omitted)
 *   E2E_SHOTS=/path/to/folder              (save screenshots of key states)
 *   E2E_READY_TIMEOUT_MS=180000            (cold-start tolerance for Spaces)
 */

import { existsSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const BASE_URL = (process.env.BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const READY_TIMEOUT = Number(process.env.E2E_READY_TIMEOUT_MS || 180000);
const SHOTS_DIR = process.env.E2E_SHOTS ? path.resolve(process.env.E2E_SHOTS) : '';

const BROWSER_CANDIDATES = [
  process.env.BROWSER_PATH,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/usr/bin/microsoft-edge',
].filter(Boolean);

function findBrowser() {
  for (const candidate of BROWSER_CANDIDATES) {
    if (existsSync(candidate)) return candidate;
  }
  throw new Error(
    'No Edge/Chrome executable found. Set BROWSER_PATH to a Chromium-based browser.'
  );
}

const failures = [];
let passed = 0;

function check(condition, label, detail = '') {
  if (condition) {
    passed += 1;
    console.log(`  PASS  ${label}`);
  } else {
    failures.push(`${label}${detail ? ` — ${detail}` : ''}`);
    console.log(`  FAIL  ${label}${detail ? ` — ${detail}` : ''}`);
  }
}

async function waitForModelReady(page) {
  await page.waitForFunction(
    () => {
      const el = document.querySelector('#modelStatus');
      return el && (el.dataset.state === 'ready' || el.dataset.state === 'error');
    },
    null,
    { timeout: READY_TIMEOUT }
  );
  const state = await page.locator('#modelStatus').getAttribute('data-state');
  if (state !== 'ready') {
    const detail = await page.locator('#modelStatus').getAttribute('title');
    throw new Error(`Model is not ready: ${detail || state}`);
  }
}

async function waitForLoading(page) {
  await page.waitForFunction(
    () => document.querySelector('#resultPanel').dataset.state === 'loading',
    null,
    { timeout: 20000 }
  );
}

async function waitForSettledResult(page, timeout = 120000) {
  await page.waitForFunction(
    () => ['success', 'noface', 'error'].includes(document.querySelector('#resultPanel').dataset.state),
    null,
    { timeout }
  );
  return page.locator('#resultPanel').getAttribute('data-state');
}

async function clickAndSettle(page, locator, timeout = 120000) {
  await locator.click();
  await waitForLoading(page);
  return waitForSettledResult(page, timeout);
}

async function shot(page, name) {
  if (!SHOTS_DIR) return;
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, `${name}.png`) });
}

async function scrollWorkspace(page) {
  await page.evaluate(() => {
    const el = document.querySelector('#workspace');
    if (el) el.scrollIntoView({ block: 'start' });
  });
  await page.waitForTimeout(250);
}

const browser = await chromium.launch({ executablePath: findBrowser(), headless: true });
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  locale: 'vi-VN',
});
const page = await context.newPage();
const pageErrors = [];
const consoleErrors = [];
page.on('pageerror', (error) => pageErrors.push(error.message));
page.on('console', (message) => {
  if (message.type() === 'error') consoleErrors.push(message.text());
});

try {
  console.log(`FaceLens E2E — ${BASE_URL}`);
  await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForSelector('#dropzone');
  await waitForModelReady(page);
  check(true, 'Trang tải được và mô hình ở trạng thái sẵn sàng');

  check((await page.locator('#resultPanel').getAttribute('data-state')) === 'empty', 'Trạng thái ban đầu là empty');
  check((await page.title()).includes('FaceLens'), 'Tiêu đề trang chứa FaceLens');
  await shot(page, '01-empty');

  // --- Invalid file -> toast, no analysis ---------------------------------
  await page.locator('#fileInput').setInputFiles({
    name: 'not-an-image.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('hello'),
  });
  await page.waitForSelector('#toast.is-visible', { timeout: 5000 });
  const toastText = await page.locator('#toastText').innerText();
  check(toastText.includes('JPG'), 'Tệp không phải ảnh bị từ chối với thông báo rõ ràng', toastText);
  check((await page.locator('#resultPanel').getAttribute('data-state')) === 'empty', 'Tệp lỗi không làm thay đổi kết quả');

  // --- Real file upload ---------------------------------------------------
  await page.locator('#fileInput').setInputFiles(path.join(ROOT, 'samples', 'sample-portrait.jpg'));
  await waitForLoading(page);
  let state = await waitForSettledResult(page);
  check(state === 'success', 'Tải ảnh chân dung từ máy cho ra kết quả thành công', state);
  const portraitCards = await page.locator('.result-success .face-card').count();
  check(portraitCards === 1, 'Ảnh chân dung có đúng 1 khuôn mặt', String(portraitCards));
  const portraitText = await page.locator('.result-success').innerText();
  check(/tuổi/i.test(portraitText), 'Kết quả hiển thị tuổi');
  check(/(Nam|Nữ)/.test(portraitText) && portraitText.includes('%'), 'Kết quả hiển thị giới tính kèm độ tin cậy');
  const hasAnnotated = await page.locator('.annotated-image').evaluate((img) => img.src.startsWith('data:image/jpeg;base64,'));
  check(hasAnnotated, 'Ảnh đã gắn khung và nhãn được hiển thị');
  const download = await page.locator('.result-actions a[download]').first().evaluate((a) => ({
    download: a.download,
    data: a.href.startsWith('data:image/jpeg;base64,'),
  }));
  check(download.data && download.download === 'facelens-annotated.jpg', 'Có nút tải ảnh đã gắn nhãn');
  await scrollWorkspace(page);
  await shot(page, '02-portrait-result');

  // --- No face ------------------------------------------------------------
  state = await clickAndSettle(page, page.locator('.sample-card[data-sample="sample-stilllife.jpg"]'));
  check(state === 'noface', 'Ảnh tĩnh vật trả về trạng thái không có khuôn mặt', state);
  const nofaceText = await page.locator('.result-message').innerText();
  check(nofaceText.includes('Không tìm thấy khuôn mặt'), 'Thông báo không có khuôn mặt rõ ràng');
  check(nofaceText.includes('không đoán tuổi hay giới tính trên toàn ảnh'), 'Không fallback đoán toàn ảnh');
  check((await page.locator('.face-card').count()) === 0, 'Không có thẻ khuôn mặt khi ảnh không có mặt');
  await scrollWorkspace(page);
  await shot(page, '03-no-face');

  // --- Multi-face sample --------------------------------------------------
  state = await clickAndSettle(page, page.locator('.sample-card[data-sample="sample-group.jpg"]'));
  check(state === 'success', 'Ảnh nhóm cho ra kết quả thành công', state);
  const groupCards = await page.locator('.result-success .face-card').count();
  check(groupCards >= 2, 'Ảnh nhóm phát hiện nhiều khuôn mặt', String(groupCards));
  await scrollWorkspace(page);
  await shot(page, '04-group-result');

  // --- Error state + retry -------------------------------------------------
  let failNext = true;
  await page.route('**/api/analyze', async (route) => {
    if (failNext) {
      failNext = false;
      await route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({
          error: { code: 'inference_failed', message: 'Đã xảy ra lỗi khi phân tích ảnh. Vui lòng thử lại.' },
        }),
      });
    } else {
      await route.continue();
    }
  });
  state = await clickAndSettle(page, page.locator('.sample-card[data-sample="sample-portrait.jpg"]'));
  check(state === 'error', 'Lỗi máy chủ hiển thị trạng thái lỗi thân thiện', state);
  const retryVisible = await page.locator('.result-message [data-action="retry"]').isVisible();
  check(retryVisible, 'Có nút Thử lại khi lỗi');
  if (retryVisible) {
    await page.locator('.result-message [data-action="retry"]').click();
    state = await waitForSettledResult(page);
    check(state === 'success', 'Bấm Thử lại phân tích thành công', state);
  }
  await page.unroute('**/api/analyze');

  // --- Mobile layout --------------------------------------------------------
  const mobile = await context.newPage();
  await mobile.setViewportSize({ width: 390, height: 844 });
  await mobile.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await mobile.waitForSelector('#dropzone');
  await waitForModelReady(mobile);
  const mobileOverflow = await mobile.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  );
  check(mobileOverflow <= 0, 'Bố cục mobile 390px không tràn ngang', `${mobileOverflow}px`);
  state = await clickAndSettle(mobile, mobile.locator('.sample-card[data-sample="sample-portrait.jpg"]'));
  const mobileOverflowAfter = await mobile.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  );
  check(mobileOverflowAfter <= 0, 'Kết quả trên mobile không tràn ngang', `${mobileOverflowAfter}px`);
  await shot(mobile, '05-mobile-result');
  await mobile.close();

  check(pageErrors.length === 0, 'Không có lỗi JavaScript trên trang', pageErrors.join(' | '));
  const unexpectedConsole = consoleErrors.filter((line) => !/status of (400|500)/i.test(line));
  check(unexpectedConsole.length === 0, 'Không có lỗi console ngoài dự kiến', unexpectedConsole.join(' | '));
} catch (error) {
  failures.push(`Ngoại lệ: ${error.message}`);
  console.error(error);
} finally {
  await browser.close();
}

console.log(`\nKết quả: ${passed} pass, ${failures.length} fail`);
if (failures.length) {
  for (const failure of failures) console.error(` - ${failure}`);
  process.exit(1);
}
