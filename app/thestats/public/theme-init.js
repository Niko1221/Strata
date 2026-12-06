// Paint the saved appearance before the first frame, as Strata does.
// External file (not inline) so the host's Content-Security-Policy can keep
// script-src 'self' with no 'unsafe-inline'.
try {
  const saved = JSON.parse(localStorage.getItem('thestats.prefs.v1') || '{}');
  const choice = saved.theme ?? 'system';
  const theme = choice === 'dark' || (choice === 'system' && matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#0e1113' : '#f9fafb';
} catch { document.documentElement.dataset.theme = 'light'; }
