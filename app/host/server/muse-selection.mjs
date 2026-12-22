import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
const run = promisify(execFile);
const pci = value => /^(?:0000)?([\da-f]{4}:[\da-f]{2}:[01][\da-f]\.[0-7])$/i.exec(value?.trim())?.[1].toLowerCase();

// Only the host resolves physical devices. No paths or raw engine flags come from HTTP.
export async function museSelection(options, env = process.env, query = run) {
  const { cards, qsa, vramOnly, ram, vram, ctx } = options;
  if (!Array.isArray(cards) || ![1, 2].includes(cards.length) ||
      typeof qsa !== 'boolean' || typeof vramOnly !== 'boolean') throw Error('Invalid options');
  if (ctx != null && (!Number.isSafeInteger(ctx) || ctx < 1024 || ctx > 1048576)) throw Error('Invalid context');
  const { stdout } = await query('nvidia-smi', ['--query-gpu=index,pci.bus_id,name', '--format=csv,noheader,nounits'],
    { windowsHide:true, timeout:5000 });
  const inventory = stdout.trim().split(/\r?\n/).map(row => {
    const [index, bus, ...name] = row.split(',').map(v => v.trim());
    return { index:Number(index), bus:pci(bus), name:name.join(', ') };
  });
  const chosen = cards.map(card => {
    const matches = inventory.filter(g => g.index === card.index && g.name === card.name);
    const gpu = matches[0];
    if (matches.length !== 1 || !gpu.bus || (card.bus && pci(card.bus) !== gpu.bus)
        || inventory.filter(g => g.bus === gpu.bus).length !== 1) throw Error('GPU identity changed');
    return gpu;
  });
  if (new Set(chosen.map(c => c.bus)).size !== cards.length) throw Error('Duplicate GPU');
  const local = {...env, STRATA_MUSE_GPUS:chosen.map(c => c.bus).join(',')};
  delete local.STRATA_MUSE_DEVICE;
  if (!qsa) local.STRATA_MUSE_QSA_INDEX = 'off';
  else if (local.STRATA_MUSE_QSA_INDEX === 'off') delete local.STRATA_MUSE_QSA_INDEX;
  if (vramOnly) {
    local.STRATA_MUSE_VRAM_ONLY = '1';
    delete local.STRATA_MUSE_RAM_BUDGET_MIB;
    delete local.STRATA_MUSE_NVME_DIR;
  } else delete local.STRATA_MUSE_VRAM_ONLY;
  for (const [key, value] of [['VRAM',vram],['RAM',vramOnly ? null : ram]]) {
    if (value == null) continue;
    if (!Number.isSafeInteger(value) || value < 1 || value > 1048576) throw Error('Invalid budget');
    local['STRATA_MUSE_'+key+'_BUDGET_MIB'] = String(value);
  }
  const resolvedCtx = ctx ?? (Number.isSafeInteger(Number(local.STRATA_MUSE_CTX)) && Number(local.STRATA_MUSE_CTX) >= 1024 ? Number(local.STRATA_MUSE_CTX) : 8224);
  if (ctx != null) local.STRATA_MUSE_CTX = String(ctx);
  return { local, chosen, qsa, ctx: resolvedCtx };
}
