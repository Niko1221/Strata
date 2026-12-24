import assert from 'node:assert/strict';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';
import {testBrowserExecutable} from '../helpers/browser-executable.mjs';

const result = await build({
  stdin: {resolveDir: import.meta.dirname, loader: 'tsx', contents: `
    import {createRoot} from 'react-dom/client';
    import {CameraCapture} from '../../src/components/CameraCapture';
    const root = createRoot(document.querySelector('#root'));
    root.render(<CameraCapture onClose={() => root.unmount()} onShot={async file => {
      const image = await createImageBitmap(file);
      window.shot = [file.type, image.width, image.height];
      image.close();
    }}/>);
  `},
  jsx: 'automatic', bundle: true, write: false, format: 'esm', outfile: 'test.js',
  define: {'process.env.NODE_ENV': '"production"'}, external: ['/fonts/*'],
});
const browser = await chromium.launch({executablePath: testBrowserExecutable()});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('http://localhost/**', route => route.fulfill({
    contentType: 'text/html', body: '<div id="root"></div>',
  }));
  await page.goto('http://localhost/');
  await page.evaluate(() => {
    let first = true;
    navigator.mediaDevices.getUserMedia = async () => {
      if (first) {
        first = false;
        throw new DOMException('No camera', 'NotFoundError');
      }
      const canvas = document.createElement('canvas');
      canvas.width = 320;
      canvas.height = 240;
      const context = canvas.getContext('2d');
      window.stream = canvas.captureStream();
      context.fillRect(0, 0, 320, 240);
      return window.stream;
    };
  });
  await page.addScriptTag({type: 'module', content: result.outputFiles.find(f => f.path.endsWith('.js')).text});
  await page.getByRole('alert').waitFor();
  const capture = page.getByRole('button', {name: 'Capture', exact: true});
  assert.equal(await capture.isDisabled(), true);
  await page.getByRole('button', {name: 'Flip camera'}).click();
  await capture.click();
  await page.waitForFunction(() => window.shot);
  assert.deepEqual(await page.evaluate(() => window.shot), ['image/jpeg', 320, 240]);
  assert.equal(await page.evaluate(() => window.stream.getVideoTracks()[0].readyState), 'ended');
  assert.deepEqual(errors, []);
  console.log('PASS camera retry, JPEG 320x240, stream ended');
} finally {
  await browser.close();
}
