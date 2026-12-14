/* All the interface strings of one language (fa), the same shape as the other catalog-*.ts files: base file plus add-on
 files, merged in order (a later file wins). Persian has no locale JSON files yet, so this catalog starts empty: `tr()` falls
 back to the English key string by string (see i18n.ts), and the interface still reads right to left because the page direction
 comes from store.ts. Add locales/fa.json and the add-on files here as translations land. */
import base from '../locales/fa.json';
const catalog: Record<string, string> = { ...base };
export default catalog;