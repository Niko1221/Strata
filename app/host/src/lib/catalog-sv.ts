/* All the interface strings of one language (sv): the base file and the 19 add-on files, merged in the order the app uses (a later file wins).
   Loaded the first time Swedish is selected; English stays in the main file because the English text is the key. */
import base from '../locales/sv.json';
import tune from '../locales/tune-sv.json';
import tools from '../locales/tools-sv.json';
import fix from '../locales/fix-sv.json';
import gh from '../locales/gh-sv.json';
import ui from '../locales/ui-sv.json';
import engine from '../locales/engine-sv.json';
import pick from '../locales/pick-sv.json';
import df2 from '../locales/df2-sv.json';
import upd from '../locales/upd-sv.json';
import r3 from '../locales/r3-sv.json';
import pic from '../locales/pic-sv.json';
import gui from '../locales/gui-sv.json';
import sav from '../locales/sav-sv.json';
import net from '../locales/net-sv.json';
import dmg from '../locales/dmg-sv.json';
import guic from '../locales/guic-sv.json';
import fixa from '../locales/fixa-sv.json';
import gtui from '../locales/gtui-sv.json';
import files from '../locales/files-sv.json';

export default {...base,...tune,...tools,...fix,...gh,...ui,...engine,...pick,...df2,...upd,...r3,...pic,...gui,...sav,...net,...dmg,...guic,...fixa,...gtui,...files} as Record<string,string>;
