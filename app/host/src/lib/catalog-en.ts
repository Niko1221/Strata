/* All the English interface strings merged into one chunk so switching to a non-English language fetches 1 chunk instead of 20. */
import base from '../locales/en.json';
import tune from '../locales/tune-en.json';
import tools from '../locales/tools-en.json';
import fix from '../locales/fix-en.json';
import gh from '../locales/gh-en.json';
import ui from '../locales/ui-en.json';
import engine from '../locales/engine-en.json';
import pick from '../locales/pick-en.json';
import df2 from '../locales/df2-en.json';
import upd from '../locales/upd-en.json';
import r3 from '../locales/r3-en.json';
import pic from '../locales/pic-en.json';
import gui from '../locales/gui-en.json';
import sav from '../locales/sav-en.json';
import net from '../locales/net-en.json';
import dmg from '../locales/dmg-en.json';
import guic from '../locales/guic-en.json';
import fixa from '../locales/fixa-en.json';
import gtui from '../locales/gtui-en.json';
import files from '../locales/files-en.json';

export default { ...base, ...tune, ...tools, ...fix, ...gh, ...ui, ...engine, ...pick, ...df2, ...upd, ...r3, ...pic, ...gui, ...sav, ...net, ...dmg, ...guic, ...fixa, ...gtui, ...files } as Record<string, string>;
