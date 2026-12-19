/* All the interface strings of one language (pl): the base file and the 15 add-on files, merged in the order the app has always used (a later file wins).
 Loaded the first time the language is used (see loadCatalog in i18n.ts); English stays in the main file because the English text is the key. */
import base from '../locales/pl.json';
import tune from '../locales/tune-pl.json';
import tools from '../locales/tools-pl.json';
import fix from '../locales/fix-pl.json';
import gh from '../locales/gh-pl.json';
import ui from '../locales/ui-pl.json';
import engine from '../locales/engine-pl.json';
import pick from '../locales/pick-pl.json';
import df2 from '../locales/df2-pl.json';
import upd from '../locales/upd-pl.json';
import r3 from '../locales/r3-pl.json';
import pic from '../locales/pic-pl.json';
import gui from '../locales/gui-pl.json';
import sav from '../locales/sav-pl.json';
import net from '../locales/net-pl.json';
export default {...base,...tune,...tools,...fix,...gh,...ui,...engine,...pick,...df2,...upd,...r3,...pic,...gui,...sav,...net,...dmg,...guic,...fixa,...gtui,...files} as Record<string,string>;
import dmg from '../locales/dmg-pl.json';
import guic from '../locales/guic-pl.json';
import fixa from '../locales/fixa-pl.json';
import gtui from '../locales/gtui-pl.json';
import files from '../locales/files-pl.json';
