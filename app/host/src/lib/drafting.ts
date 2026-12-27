/**
 * The Drafting choice the Models screen offers for a model. It exists only where there is something to choose: DFlash2 is for Qwen3.8-Flash-Next
 * only (the qwen, gyro and unsloth families: Qwen3.8-Flash-Next, its Gyro build and Unsloth's quantizations of the same weights), and only while this computer's engine can run it: strata_control/drafting.py hardware_support (Control reports it as
 * `capabilities.dflash2`; Metal and Intel engines and PCs without a supported card have none). Every other model has no dropdown at all: the other families have the MTP and
 * nothing to pick against it (Settings > Draft layer turns it off).
 */
export const DRAFTING_FAMILIES = ['qwen', 'gyro', 'unsloth'];
/** The families DFlash2 runs on only when chosen by name (strata_control/drafting.py NAMED_ONLY_FAMILIES, #5240). */
export const DFLASH2_NAMED_FAMILIES = ['coder'];

/** The drafter a choice means for a family (one per run; strata_control/drafting.py choice_of): Auto is DFlash2 where the engine has it (`served`) and the family is one it was made for, else the MTP. */
export function resolveDrafter(choice: string | null | undefined, family: string | null | undefined, served: boolean | null | undefined, split?: boolean | null): 'dflash2' | 'mtp' | 'off' {
  const c = String(choice ?? 'auto').toLowerCase();
  if (c === 'off' || c === 'mtp') return c;
  // #5240: the Coder runs DFlash2 when it is chosen by name (strata_control/drafting.py NAMED_ONLY_FAMILIES); under Auto, Control decides per card at the start (AUTO_DFLASH2_NAMED),
  // so the screen's own guess for the Coder's Auto stays the MTP (the safe sizes) and the start says which drafter ran
  if (!(served === true && (DRAFTING_FAMILIES.includes(String(family)) || (c === 'dflash2' && DFLASH2_NAMED_FAMILIES.includes(String(family)))))) return 'mtp';
  // `split`: Control's plan says the all-cards split engine takes this start; it runs the MTP, so Auto is the MTP there (a DFlash2 the person chose stays)
  return split === true && c !== 'dflash2' ? 'mtp' : 'dflash2';
}

/** What was measured on this kind of card (Control's words): tested = faster on some text and slower on others, slower = slower on every prompt. */
export interface Dflash2Support { level: 'tested' | 'slower' | 'untested'; line: string }

/** The choices for a model, or null when there is nothing to choose (no dropdown). The Coder has the dropdown too (owner 2026-12-15, 0.2.32: "Auto = DFlash2 + menu"):
 * its Auto is Control's (strata_control/drafting.py AUTO_DFLASH2_NAMED: DFlash2 on the cards it was measured faster on, the MTP elsewhere), and DFlash2 can be chosen by name. */
export function draftingChoices(family: string | null | undefined, dflash2Served: boolean | null | undefined): string[] | null {
  return (DRAFTING_FAMILIES.includes(String(family)) || DFLASH2_NAMED_FAMILIES.includes(String(family))) && dflash2Served === true ? ['auto', 'mtp', 'dflash2', 'off'] : null;
}

/** Order the engine's validated inventory without capping the number of methods.
 * A previously saved selection stays visible if compatibility changes. The
 * picker marks it unavailable until the person chooses a replacement. */
export function inventoryChoices(fallback: string[] | null, rows: {id:string}[] | undefined, saved: string) {
  if (!fallback || !rows?.length) return fallback;
  const methods = new Set(rows.map(row => row.id).filter(id => id && id !== 'off' && id !== 'auto'));
  if (saved && saved !== 'auto' && saved !== 'off') methods.add(saved);
  return ['auto', ...methods, 'off'];
}
