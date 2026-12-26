/* All the interface strings of one language (ar): the base file. Add-on catalogs fall back to English per key (see tr in i18n.ts).
 Loaded the first time the language is used (see loadCatalog in i18n.ts); English stays in the main file because the English text is the key. */
import base from '../locales/ar.json';
export default { ...base } as Record<string,string>;
