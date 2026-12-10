/* All the interface strings of one language (tr): the base file and the 15 add-on files, merged in the order the app has always used (a later file wins).
 Loaded the first time the language is used (see loadCatalog in i18n.ts); English stays in the main file because the English text is the key. */
import base from '../locales/tr.json';
import tune from '../locales/tune-tr.json';
import tools from '../locales/tools-tr.json';
import fix from '../locales/fix-tr.json';
import gh from '../locales/gh-tr.json';
import ui from '../locales/ui-tr.json';
import engine from '../locales/engine-tr.json';
import pick from '../locales/pick-tr.json';
import df2 from '../locales/df2-tr.json';
import upd from '../locales/upd-tr.json';
import r3 from '../locales/r3-tr.json';
import pic from '../locales/pic-tr.json';
import gui from '../locales/gui-tr.json';
import sav from '../locales/sav-tr.json';
import net from '../locales/net-tr.json';
export default {...base,...tune,...tools,...fix,...gh,...ui,...engine,...pick,...df2,...upd,...r3,...pic,...gui,...sav,...net,...dmg,...guic,...fixa,...gtui,...files} as Record<string,string>;
import dmg from '../locales/dmg-tr.json';
import guic from '../locales/guic-tr.json';
import fixa from '../locales/fixa-tr.json';
import gtui from '../locales/gtui-tr.json';
import files from '../locales/files-tr.json';
