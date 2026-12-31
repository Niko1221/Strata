export const LANGUAGES=[{value:'en',label:'English'},{value:'zh',label:'中文（简体）'},{value:'ja',label:'日本語'},{value:'de',label:'Deutsch'},{value:'fr',label:'Français'},{value:'es',label:'Español'},{value:'it',label:'Italiano'},{value:'sv',label:'Svenska'},{value:'ru',label:'Русский'},{value:'pt',label:'Português'},{value:'ko',label:'한국어'},{value:'he',label:'עברית'},{value:'ar',label:'العربية'}] as const;
export type Language=typeof LANGUAGES[number]['value'];
type Catalog=Record<string,string>;
const entities:Record<string,string>={amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:'\u00a0'};
const decode=(text:string)=>text.replace(/&(#x[\da-f]+|#\d+|amp|lt|gt|quot|apos|nbsp);/gi,(whole,key:string)=>key[0]==='#'?String.fromCodePoint(key[1].toLowerCase()==='x'?parseInt(key.slice(2),16):parseInt(key.slice(1),10)):entities[key]??whole);
const escape=(value:string)=>value.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
interface PatternEntry {id:string;slots:number[];pattern:RegExp;specificity:number}
/* English is the source text of every tr() call: when language === 'en', tr() needs no dictionary at all. The English reverse-index
   (en.json + *-en.json, grouped into one chunk) is fetched only when a non-English language is loaded. */
let english:Catalog|null=null;
let ids:Map<string,string>|null=null;
let patterns:PatternEntry[]|null=null;
let englishLoading:Promise<void>|null=null;
function ensureEnglish():Promise<void>{
 if(english)return Promise.resolve();
 englishLoading??=import('./catalog-en').then(({default:merged})=>{
  english=merged;
  ids=new Map(Object.entries(merged).map(([id,value])=>[decode(value),id]));
  patterns=Object.entries(merged).filter(([,value])=>/\{\d+\}/.test(value)).map(([id,value])=>{
   const slots:number[]=[];let expression='',at=0;
   for(const match of value.matchAll(/\{(\d+)\}/g)){const slot=Number(match[1]);const capture=numericTemplateSlots[id]?.includes(slot)?'(\\d(?:[\\d,.\'\\u00a0\\u202f\\-\\u2013]| (?=\\d))*)':'([\\s\\S]*?)';expression+=escape(value.slice(at,match.index))+capture;slots.push(slot);at=match.index!+match[0].length;}
   expression+=escape(value.slice(at));
   return{id,slots,pattern:new RegExp('^'+expression+'$'),specificity:value.replace(/\{\d+\}/g,'').length};
  }).sort((a,b)=>b.specificity-a.specificity);
 },()=>{englishLoading=null;});
 return englishLoading;
}
const loaders:Record<Exclude<Language,'en'>,()=>Promise<{default:Catalog}>>={zh:()=>import('./catalog-zh'),ja:()=>import('./catalog-ja'),de:()=>import('./catalog-de'),fr:()=>import('./catalog-fr'),es:()=>import('./catalog-es'),it:()=>import('./catalog-it'),sv:()=>import('./catalog-sv'),ru:()=>import('./catalog-ru'),pt:()=>import('./catalog-pt'),ko:()=>import('./catalog-ko'),he:()=>import('./catalog-he'),ar:()=>import('./catalog-ar')};
const catalogs:Partial<Record<Language,Catalog>>={};
const loading=new Map<Language,Promise<void>>();
export const catalogLoaded=(value:Language)=>value==='en'||(!!english&&!!catalogs[value]);
/** Fetch the strings of a language (once). Resolves when they are in; a failed fetch also resolves, the text then stays English and the next call tries again. */
export function loadCatalog(value:Language):Promise<void>{
 if(value==='en'||catalogLoaded(value))return Promise.resolve();
 let request=loading.get(value);
 if(!request){request=Promise.all([ensureEnglish(),loaders[value]().then(module=>{catalogs[value]=module.default;},()=>undefined)]).then(()=>undefined).finally(()=>{loading.delete(value);});loading.set(value,request);}
 return request;
}
let language:Language='en';
export const validLanguage=(value:unknown):value is Language=>LANGUAGES.some(item=>item.value===value);
export const currentLanguage=()=>language;
export const localeTag=()=>language==='zh'?'zh-CN':language;
/** Switch the language `tr` answers in. The strings of a language that is not loaded yet come in a moment later (English until then): wait on the result before drawing, or use `loadCatalog` first. */
export function setTranslationLanguage(value:Language):Promise<void>{language=value;return loadCatalog(value);}
/** Resolves when the current language's strings are in. */
export const translationsReady=()=>loadCatalog(language);
const localizedTemplateSlots:Record<string,number[]>={s1242:[0],s2473:[1,2],s0825:[0,1],s2455:[0],s2456:[0],s7400:[1],goalcheck1:[0],goal085:[0],modes08:[0],word089:[0]};
/** Count-unit templates whose regex fallback should only capture numeric counts, not arbitrary English prose (e.g. "Getting the model files" -> "Getting the model 个文件"). */
const numericTemplateSlots:Record<string,number[]>={gf06:[0],r3_06:[0],s2462:[0],s2951:[0],s3081:[0],s8202:[0],s8203:[0],s8204:[0],s8225:[0]};
/** These hold numbers and names. Words in a slot say that the text is another sentence ("The rest of the file is gone"). */
const bareSlots=new Set(['fl40','goalrun18','goalcheck9']);
const words=(id:string,slot:string)=>/[a-z] [a-z]/i.test(slot)&&!(id==='goalcheck9'&&/^(?!The |A |No ).*[\\/]/.test(slot));   // "my tools/run.exe was not found."

/** Whole sentences the host put one after another, each with an entry of its own. Null when one of them has none: that is somebody's text. */
function sentences(key:string):string|null{
 const parts=key.length<900?key.split(/(?<=[.!?…]) (?=\S)/):[];
 if(parts.length<2||parts.length>8)return null;
 const said:string[]=[];
 for(let at=0;at<parts.length;){
  let end=parts.length-(at?0:1),text='';
  for(;end>at;end--){const part=parts.slice(at,end).join(' ');text=ids!.has(part)||patterns!.some(p=>p.specificity>11&&p.pattern.test(part))?tr(part):part;if(text!==part)break;}
  if(end===at)return null;
  said.push(text);at=end;
 }
 return said.join(language==='zh'||language==='ja'?'':' ');
}
/** Translate interface copy only. Non-string React children pass through unchanged. */
export function tr<T>(value:T,values?:readonly unknown[]):T{
 if(typeof value!=='string')return value;
 if(language==='en'||!english||!ids||!catalogs[language]){
  if(!values)return decode(value) as T;
  const leading=value.match(/^\s*/)?.[0]??'',trailing=value.match(/\s*$/)?.[0]??'';
  const text=decode(value.trim()).replace(/\{(\d+)\}/g,(_,index)=>String(values[Number(index)]??''));
  return (leading+text+trailing) as T;
 }
 const leading=value.match(/^\s*/)?.[0]??'',trailing=value.match(/\s*$/)?.[0]??'',key=decode(value.trim());
 const dictionary=catalogs[language]??english;
 let id=ids.get(key),slots=values;
 if(!id&&patterns)for(const candidate of patterns){const match=candidate.pattern.exec(key);if(match&&!(bareSlots.has(candidate.id)&&match.slice(1).some(slot=>words(candidate.id,slot)))){id=candidate.id;const found:unknown[]=[];candidate.slots.forEach((slot,index)=>{const captured=match[index+1];found[slot]=localizedTemplateSlots[candidate.id]?.includes(slot)?tr(captured):captured;});slots=found;break;}}
 if(patterns&&!values&&(!id||slots?.some(slot=>/[.!?…] \S/.test(String(slot))))){const said=sentences(key);if(said)return (leading+said+trailing) as T;}
 let text=decode(id?(dictionary[id]??english[id]):key);
 if(slots)text=text.replace(/\{(\d+)\}/g,(_,index)=>String(slots![Number(index)]??''));
 if(!id&&!values)return decode(value) as T;
 return (leading+text+trailing) as T;
}
