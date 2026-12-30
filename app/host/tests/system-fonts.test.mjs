import assert from 'node:assert/strict';
import {test} from 'node:test';
import {systemFonts} from '../server/fonts.mjs';
test('macOS font families are collected across files and deduplicated',async()=>{
 const result=await systemFonts({platform:'darwin',run:async(cmd,args)=>{assert.equal(cmd,'/usr/sbin/system_profiler');assert(args.includes('SPFontsDataType'));return{stdout:JSON.stringify({SPFontsDataType:[{typefaces:[{family:'Arial'},{family:'Arial'},{family:'Helvetica'}]}]})};}});
 assert.deepEqual(result,{fonts:['Arial','Helvetica'],available:true});
});
test('Windows uses DirectWrite via the native shell bridge and falls back to the Fonts registry key without PowerShell',async()=>{
 assert.deepEqual(await systemFonts({platform:'win32',bridge:async()=>({ok:true,fonts:['Segoe UI','Arial']})}),{fonts:['Arial','Segoe UI'],available:true});
 assert.deepEqual(await systemFonts({platform:'win32',bridge:async()=>null,run:async(cmd)=>{assert.equal(cmd,'reg.exe');return{stdout:'    Arial (TrueType)    REG_SZ    arial.ttf\r\n    Segoe UI Bold (TrueType)    REG_SZ    segoeuib.ttf\r\n'};}}),{fonts:['Arial','Segoe UI'],available:true});
});
test('Linux fontconfig aliases are normalized without listing font file paths',async()=>{
 const result=await systemFonts({platform:'linux',run:async(cmd,args)=>{assert.equal(cmd,'fc-list');assert.deepEqual(args,['-f','%{family}\n']);return{stdout:'Noto Sans,Noto Sans UI\nDejaVu Sans\nNoto Sans\n'};}});
 assert.deepEqual(result,{fonts:['DejaVu Sans','Noto Sans','Noto Sans UI'],available:true});
});
test('font discovery failure keeps manual installed-font selection usable',async()=>{
 assert.deepEqual(await systemFonts({platform:'linux',run:async()=>{throw new Error('fontconfig unavailable');}}),{fonts:[],available:false});
});
