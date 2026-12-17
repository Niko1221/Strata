"""Offline full-shell smoke test. Pass a freshly built host dist directory."""
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

root = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
size = dict(id='qwen:test', model='test', title='Test', files_on_disk=True, gb=10)
family = dict(family='qwen', title='Qwen3.8', images=False, sizes=[size])
installed = dict(model=size['id'], ready=True, context=32768, kv='int8')
state = dict(available=True, instances=[], jobs=[], installed=dict(models=[installed]),
             catalog=dict(families=[family]), hardware=dict(ram_gb=64, gpus=[]))
effective = dict(applied=True, preset=dict(id='test', name='QA-Tuned'),
                 changed=[dict(flag='--kv', was='int8', now='q4_0')])
version = json.loads((Path(__file__).parents[1] / 'package.json').read_text(encoding='utf8'))['version']
fixtures = {'/api/native/models/qwen:test/settings': dict(values=dict(kv='int8'), mcp={}, tuned=effective),
            '/api/app/build': dict(host=version, shell=None), '/api/native': state, '/api/native/tune/effective': effective}


def intercept(route):
    url = urlsplit(route.request.url)
    if url.netloc != 'hakua.invalid':
        return route.abort()
    if url.path.startswith('/api/'):
        return route.fulfill(json=fixtures[url.path]) if url.path in fixtures else route.fulfill(status=404, json={})
    asset = (root / (url.path.lstrip('/') or 'index.html')).resolve()
    if asset.is_relative_to(root) and asset.is_file():
        return route.fulfill(path=asset)
    route.abort()


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(locale='ja-JP', service_workers='block', viewport={'width': 1366, 'height': 850})
    page.route('**/*', intercept)
    page.route_web_socket('**/*', lambda ws: ws.close())
    errors = []
    page.on('pageerror', lambda error: errors.append(error))
    page.set_default_timeout(10000)
    page.goto('https://hakua.invalid/')
    page.locator('.enginechip').click()
    toggle = page.locator('[aria-controls="native-expert-settings"]')
    expect(toggle).to_have_count(1)
    expect(toggle).to_have_text('上級モード')
    expect(page.locator('.st-toast')).to_have_count(0, timeout=10000)
    page.screenshot(path=out/'closed.png')
    toggle.click()
    panel = page.locator('#native-expert-settings')
    expect(panel).to_contain_text('QA-Tuned')
    expect(toggle).to_have_text('上級モードを閉じる')
    expect(toggle).to_have_attribute('aria-expanded', 'true')
    expect(panel.get_by_text('上級設定', exact=True)).to_be_in_viewport()
    kv = panel.get_by_text('Q4', exact=True).first
    expect(kv).to_be_in_viewport()
    multiple = panel.get_by_role('switch', name='複数のモデルを実行')
    multiple.click()
    expect(multiple).to_have_attribute('aria-checked', 'true')
    page.screenshot(path=out/'open.png')
    toggle.click()
    expect(panel).to_have_count(0)
    expect(toggle).to_have_attribute('aria-expanded', 'false')
    expect(page.locator('.served-models')).to_contain_text('ローカルサーブ')
    expect(page.locator('.safe-constellations')).to_contain_text('SafeConstellations')
    toggle.click()
    expect(multiple).to_have_attribute('aria-checked', 'false')
    expect(kv).to_be_in_viewport()
    assert not errors, errors
    print('PASS', browser.version, page.url)
    browser.close()

