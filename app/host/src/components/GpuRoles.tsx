import '../styles/gpu-roles.css';
import { tr } from '../lib/i18n';
import { useId, useState } from 'react';
import { Btn, Icon, Seg } from './ui';
import { sharesMemory } from '../lib/native-fit';
import {
  OFF_AT_OR_BELOW_GB, gpuLabel, noteText, order, recommend, rows, sameRoles, setRole, shortName, vramOn, warnings,
  type Role, type RoleCard, type Roles, type RoleWarning,
} from '../lib/gpu-roles';

const ROLE_WORD: Record<Role, string> = { main: 'Main', helper: 'Helper', off: 'Off' };
const HINT: Record<Role, string> = { main: 'Does the main work', helper: 'Holds part of the model', off: 'Not used' };

/** The one plain line above the cards, built from translated pieces. */
export function recommendationLine(cards: RoleCard[], vendor?: string | null, memoryGb?: number | null, selection?: Roles): string {
  const sorted = rows(cards, vendor);
  const rec = recommend(sorted, vendor, { modelMemoryGb: memoryGb });
  if (rec.main === null) return tr('No graphics card that Strata can use was found.');
  const byi = new Map(sorted.map(c => [c.index, c]));
  // A saved choice or a card occupied by a running model can change the default.
  if (selection && !sameRoles(selection, rec.roles)) {
    const active = order(selection, sorted);
    const main = active.pop();
    if (main === undefined) return '';
    const helpers = active.map(id => shortName(byi.get(id)!));
    return tr('Strata will use your {0}.', [shortName(byi.get(main)!)]) +
      (helpers.length ? ' ' + tr(helpers.length > 1 ? '{0} help.' : '{0} helps.', [helpers.join(', ')]) : '');
  }
  const m = byi.get(rec.main)!;
  if (sorted.filter(c => c.usable !== false).length === 1) return tr('Strata will use your {0}.', [shortName(m)]);
  const why = { same: 'the cards are alike', memory: 'it has more memory', faster: 'it is faster', only: 'it is the only card', none: '' }[rec.why];
  const helpers = Object.keys(rec.roles).map(Number).filter(i => rec.roles[i] === 'helper').map(i => shortName(byi.get(i)!));
  let s: string;
  if (helpers.length && rec.why === 'same' && helpers.every(h => h === shortName(m))) {
    // 0217 item 12: alike cards are said once (the same words as the Terminal's sentence)
    s = helpers.length === 1 ? tr('Both cards are {0}, so they are alike: one is Main and the other helps.', [shortName(m)])
      : tr('All {0} cards are {1}, so they are alike: one is Main and the others help.', [helpers.length + 1, shortName(m)]);
  } else {
    s = tr('{0} is Main: {1}.', [shortName(m), tr(why)]);
    if (helpers.length) s += ' ' + tr(helpers.length > 1 ? '{0} help.' : '{0} helps.', [helpers.join(', ')]);
  }
  for (const i of Object.keys(rec.roles).map(Number)) if (rec.roles[i] === 'off') {
    const code = rec.reasons[i], c = byi.get(i)!;
    s += ' ' + tr('{0} starts Off: {1}', [shortName(c), code === 'cannot_run' ? tr('Strata cannot run it.') : code === 'igpu' ? tr('built-in graphics.') : code === 'separate' ? `${tr('Not used')}.` : tr('{0} GB or less.', [OFF_AT_OR_BELOW_GB])]);
  }
  return s;
}

function warningText(w: RoleWarning, cards: RoleCard[]): string {
  const c = w.card !== null ? cards.find(x => x.index === w.card) : undefined;
  if (w.code === 'cannot_run') return tr('{0} cannot run Strata.', [c ? shortName(c) : '']);
  if (w.code === 'igpu_main') return tr('{0} is built-in graphics; it is slow as Main.', [c ? shortName(c) : '']);
  if (w.code === 'no_gpu') return tr(w.text);
  return tr('Not enough memory for this setup: about {0} GB is read from the drive.', [w.text.match(/about (\d+) GB/)?.[1] ?? '']);
}

export function noteLine(code: string | null, cards: RoleCard[]): string {
  if (!code) return '';
  const kind = code.split(':')[0], c = cards.find(x => x.index === Number(code.split(':')[1]));
  if (kind === 'old_main_helper') return tr('{0} is now a Helper.', [c ? shortName(c) : '']);
  if (kind === 'promoted') return tr('{0} is now Main.', [c ? shortName(c) : '']);
  if (kind === 'only_main') return tr('The only card that is on has to be Main.');
  return noteText(code, cards);
}

/**
 * Main / Helper / Off for every graphics card (the mockup GpuRoles-mockup.html). One click changes a role; "Back to recommended" restores the
 * recommendation. Every usable selection needs exactly one Main GPU.
 */
export function GpuRoles({ cards, roles, custom, savedConflict = false, recommendedRoles, vendor, onChange, onBack, memoryGb, ramGb, vramGb, spillGb = 0, disabled = false, usedBy }: {
  cards: RoleCard[];
  roles: Roles;
  /** The person changed a role: "Your choice", and "Back to recommended" is offered. */
  custom: boolean;
  /** The saved card list overrides different saved roles until a new choice is loaded. */
  savedConflict?: boolean;
  /** The roles Strata recommends (the tags and "Back to recommended" use them); the pure recommendation when not given. */
  recommendedRoles?: Roles;
  vendor?: string | null;
  onChange: (next: Roles) => void;
  onBack: () => void;
  memoryGb?: number | null;
  ramGb?: number | null;
  /** VRAM already adjusted for any models that remain loaded. */
  vramGb?: number | null;
  /** About how many GB of the model are read from the drive with these cards (0 when everything fits or it is unknown). */
  spillGb?: number;
  disabled?: boolean;
  /** Names of the loaded models that already use a card ("In use by ..."). */
  usedBy?: (card: number) => string[];
}) {
  const titleId = useId();
  const [note, setNote] = useState('');
  const rec = recommendedRoles ?? recommend(cards, vendor, { modelMemoryGb: memoryGb }).roles;
  const single = cards.filter(c => c.usable !== false).length === 1;
  const warns = warnings(roles, cards, { spillGb });
  const cardWarn = (i: number) => warns.filter(w => w.card === i);
  const globalWarn = warns.filter(w => w.card === null);
  const lst = order(roles, cards);
  const change = (idx: number, role: Role) => {
    const out = setRole(roles, cards, idx, role);
    setNote(noteLine(out.note, cards));
    onChange(out.roles);
  };
  const back = () => { setNote(''); onBack(); };
  const fix = (w: RoleWarning) => w.fix && change(w.fix.card, w.fix.role);
  const fixLabel = (w: RoleWarning) => {
    if (!w.fix) return '';
    const target = cards.find(c => c.index === w.fix!.card);
    return w.fix.role === 'off' ? tr('Turn it off') : tr('Make {0} Main', [target ? shortName(target) : '']);
  };
  const have = (vramGb ?? vramOn(roles, cards)) + Math.max(0, (ramGb ?? 0) - 10);
  return <div className="gpuroles" aria-labelledby={titleId} data-custom={custom}>
    <div className="gpuroles__head">
      <span className="native-choice__label" id={titleId}>{tr('Graphics cards')}</span>
      {custom || savedConflict ? <button type="button" className="gpuroles__link" disabled={disabled} onClick={back}>{tr('Back to recommended')}</button> : null}
    </div>
    {savedConflict ? <div className="gpuroles__note gpuroles__note--warn" role="status">
      <Icon name="warning" size={16}/>
      <p><strong>{tr('Saved settings')} · <code>gpu ≠ gpu_roles</code></strong><br/>
        {tr('Strata will use your {0}.', [cards.filter(c => lst.includes(c.index)).map(gpuLabel).join(', ')])}</p>
    </div> : lst.length > 0 && <div className="gpuroles__reco" data-custom={custom}>
      <Icon name="bolt" size={18}/>
      <p><strong>{tr(custom ? 'Your choice.' : 'Recommended.')}</strong> {recommendationLine(cards, vendor, memoryGb, roles)}</p>
    </div>}
    <div className="gpuroles__rows" role="list">
      {cards.map(c => {
        const usable = c.usable !== false;
        const role = usable ? roles[c.index] ?? 'off' : 'off', isRec = rec[c.index] === role, w = cardWarn(c.index), other = usedBy?.(c.index) ?? [];
        const shared = sharesMemory(c);
        const onlyMain = role === 'main' && lst.length === 1;
        const options: Role[] = ['main', 'helper', 'off'];
        return <div className="gpuroles__row" role="listitem" key={c.index}>
          <div className="gpuroles__top">
            <span className="gpuroles__ico"><Icon name="gpu" size={20}/></span>
            <span className="gpuroles__name">
              <strong>{gpuLabel(c)} · {c.name}{usable && !isRec && <span className="gpuroles__tag">{tr('Recommended: {0}', [tr(ROLE_WORD[rec[c.index] ?? 'off'])])}</span>}</strong>
              <small>{!usable ? c.problem || tr('Strata cannot run it.') : <>
                {shared ? tr("Uses your computer's memory (built-in graphics)") : c.vram_gb > 0 ? tr('{0} GB memory', [Math.round(c.vram_gb)]) : tr('Memory unknown')} · {tr(HINT[role])}
              </>}</small>
            </span>
            {usable && single && <span className="gpuroles__tag">{tr(ROLE_WORD.main)}</span>}
            {usable && !single && <Seg value={role} ariaLabel={tr('Role of {0}', [gpuLabel(c)])}
              options={options.map(value => ({
                value, label: ROLE_WORD[value], disabled: disabled || (onlyMain && value !== 'main'),
                title: onlyMain && value !== 'main' ? 'The only card that is on has to be Main.' : HINT[value],
              }))}
              onChange={value => change(c.index, value)}/>}
          </div>
          {other.length ? <div className="gpuroles__note gpuroles__note--info"><Icon name="info" size={16}/><p>{tr('In use by {0}', [other.join(', ')])}</p></div> : null}
          {w.map(x => <div className="gpuroles__note gpuroles__note--warn" key={x.code}><Icon name="warning" size={16}/><p>{warningText(x, cards)}</p>{x.fix ? <Btn size="sm" disabled={disabled} onClick={() => fix(x)}>{fixLabel(x)}</Btn> : null}</div>)}
        </div>;
      })}
    </div>
    <div className="gpuroles__toast" role="status" aria-live="polite">{note ? <div className="gpuroles__note gpuroles__note--info"><Icon name="info" size={16}/><p>{note}</p></div> : null}</div>
    {globalWarn.map(x => <div className="gpuroles__note gpuroles__note--warn" role="status" key={x.code}><Icon name="warning" size={16}/><p>{warningText(x, cards)}</p></div>)}
    <details className="gpuroles__details">
      <summary>{tr('Details')}</summary>
      <div className="gpuroles__body">
        <dl>
          <dt>{tr('Main')}</dt><dd>{tr('The card that does the final steps of every answer: it writes the next words, runs the draft-ahead step and checks it, and keeps your conversation. Pick your fastest card with plenty of memory. There is only ever one.')}</dd>
          <dt>{tr('Helper')}</dt><dd>{tr(HINT.helper)}</dd>
          <dt>{tr('Off')}</dt><dd>{tr('Strata does not touch this card. Good for a card you use for something else, such as a game or your screen.')}</dd>
        </dl>
        {memoryGb && ramGb && lst.length ? <div className="gpuroles__fit" data-state={spillGb >= 1 ? 'bad' : 'ok'}>
          {spillGb >= 1 ? tr('The model needs about {0} GB. These cards and your memory give about {1} GB, so about {2} GB would be read from your drive.', [Math.round(memoryGb), Math.round(have), Math.round(spillGb)])
            : memoryGb <= have ? tr('The model needs about {0} GB. These cards and your memory give about {1} GB. It fits.', [Math.round(memoryGb), Math.round(have)]) : tr('Fit unknown')}
        </div> : null}
        <div className="gpuroles__expert xs muted">{lst.length ? tr('For experts: the engine starts on cards {0} (Main last).', [lst.join(',')]) : null} {custom ? '' : tr('Not saved while you keep the recommendation: Strata picks again if you add or remove a card.')}</div>
      </div>
    </details>
  </div>;
}
