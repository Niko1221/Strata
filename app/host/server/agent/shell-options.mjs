/**
 * The programs that only look and the options they may take: one table for both questions about a command, whether it may run without a card
 * (plugins/strata-gate.mjs) and which places it opens (closed-places.mjs). At the end: wildcards.
 *
 * A command is on the list WITH the options that are known to only look (#3975); every other one, long or short, abbreviated or attached, makes the command ask. So
 * an option that writes (`sort -o`), runs a program (`rg --pre`), sets something (`date -s`) or never ends (`tail -f`) cannot slip in.
 *   f   short options without a value (letters, so `-la` is `-l -a`)       v   short options that need a value (`-k2`, `-k 2`)
 *   vn  the same, and the value must be a number                          o   short options with an optional value that must be attached (`-Iseconds`)
 *   n   a bare `-5` is allowed                                            l   long options (`--name`, `--name=value`), spelled in full
 *   lv  long options that need a value (`--name=value`, `--name value`)   ps  PowerShell parameter names, lower case, spelled in full
 *   max how many operands (files, patterns) are allowed                   op  a check for each operand
 *   post a last check from the options seen and the operand count
 */
export const words = (text) => (text ? text.trim().split(/\s+/) : []);
/** Parameters every cmdlet has that only change how errors and warnings show. (-Debug asks a question and -OutVariable sets one: not listed.) */
const PS_COMMON = ['erroraction', 'ea', 'warningaction', 'wa', 'informationaction', 'ia', 'verbose', 'vb'];
const spec = ({ f = '', v = '', vn = '', o = '', n = false, l, lv, ps, max = Infinity, op, post }) =>
  ({ f, v, vn, o, n, l: new Set(words(l)), lv: new Set(words(lv)), ps: ps ? new Set([...words(ps), ...PS_COMMON]) : null, max, op, post });

/** Matched against the first word of every pipeline segment. */
export const SPECS = new Map();
const add = (names, s) => { for (const name of words(names)) SPECS.set(name, spec(s)); };
/** The aliases that are also programs of a Unix shell take the options of both. (Get-Content -Wait never ends, so it is not here.) */
const LS = 'path literalpath filter include exclude recurse depth name force file directory hidden readonly system attributes';
const CAT = 'path literalpath totalcount tail head raw encoding readcount force filter include exclude delimiter stream asbytestream';
const PWD = 'psprovider psdrive stack stackname', ECHO = 'inputobject noenumerate';
add('ls dir', { ps: LS, f: 'aAbBcdDFgGhHiklLmnNopqQrRsStuUvxX1CZ', v: 'ITw',
  l: 'all almost-all human-readable recursive directory classify reverse size inode dereference color group-directories-first sort time time-style block-size indicator-style si numeric-uid-gid no-group literal hide ignore quote-name escape author file-type full-time width tabsize' });
add('cat type', { ps: CAT, f: 'AbeEnstTuv', l: 'show-all number-nonblank show-ends number squeeze-blank show-tabs show-nonprinting' });
add('pwd', { ps: PWD, f: 'LP' });
add('echo', { ps: ECHO, f: 'neE' });
for (const [names, ps] of Object.entries({
  'get-childitem gci': LS, 'get-content gc': CAT, 'get-location gl': PWD, 'write-output': ECHO,
  'get-item gi get-itemproperty': 'path literalpath name filter include exclude force stream',
  'select-string sls': 'pattern path literalpath simplematch casesensitive context list notmatch quiet allmatches include exclude encoding raw inputobject culture noemphasis',
  'measure-object measure': 'property sum average maximum minimum line word character ignorewhitespace inputobject standarddeviation allstats',
  'select-object select': 'first last skip skiplast property expandproperty unique index excludeproperty inputobject',
  'where-object where': 'property value inputobject eq ne gt lt ge le like notlike match notmatch contains notcontains in notin is isnot ceq cne cgt clt cge cle clike cnotlike cmatch cnotmatch ccontains cnotcontains cin cnotin',
  'sort-object': 'property descending unique top bottom casesensitive culture stable inputobject',
  'format-table ft': 'property autosize wrap hidetableheaders groupby view force expand repeatheader displayerror showerror inputobject',
  'format-list fl': 'property view groupby expand force displayerror showerror inputobject',
  'out-string': 'stream width inputobject',
  'test-path': 'path literalpath pathtype isvalid filter include exclude olderthan newerthan',
  'resolve-path': 'path literalpath relative relativebasepath force',
  'get-filehash': 'path literalpath algorithm',
  'get-date': 'format uformat date asutc displayhint year month day hour minute second millisecond',
  'get-command': 'name commandtype module all syntax listimported totalcount noun verb fullyqualifiedmodule parametername parametertype',
  'get-process': 'name id includeusername module fileversioninfo inputobject',
  'get-host': '',
  'get-psdrive': 'name psprovider scope literalname',
  'get-help': 'name full detailed examples parameter category component functionality role',
  'group-object group': 'property noelement ashashtable asstring casesensitive inputobject culture',
  'convertto-json': 'depth compress enumsasstrings inputobject asarray escapehandling',
  'convertfrom-json': 'ashashtable depth inputobject noenumerate',
  'select-xml': 'xml path literalpath xpath content namespace',
  'compare-object': 'referenceobject differenceobject property includeequal excludedifferent passthru syncwindow casesensitive culture',
  'get-unique': 'inputobject asstring caseinsensitive onetype',
})) add(names, { ps });
// POSIX. `sort` and `date` take no PowerShell names: a real sort or date must not read a `-Second` or `-Top` as one of its own options.
add('head tail', { f: 'qvz', vn: 'nc', n: true, l: 'quiet silent verbose zero-terminated lines bytes' }); // tail: no -f, -F, --follow, --retry, --pid, -s: those never end
add('wc', { f: 'lwcmL', l: 'lines words bytes chars max-line-length' });
add('grep egrep fgrep', { f: 'aiIlLcnvwHhEFGPqrRsTUyzZbxo', v: 'efdD', vn: 'ABCm', n: true,
  l: 'extended-regexp fixed-strings basic-regexp perl-regexp ignore-case no-ignore-case word-regexp line-regexp invert-match count color colour files-with-matches files-without-match max-count only-matching quiet silent no-messages byte-offset with-filename no-filename label line-buffered initial-tab null after-context before-context context text recursive dereference-recursive include exclude exclude-dir binary-files line-number null-data no-group-separator group-separator regexp file directories devices binary' });
add('rg', { // no --pre, --pre-glob, --hostname-bin (they run a program) and no -z/--search-zip (it runs decompressors)
  f: 'iIsSnNHlcwFxvUoLaquhVpbP', v: 'efgtTr', vn: 'ABCjdMm',
  l: 'ignore-case no-ignore-case smart-case case-sensitive fixed-strings word-regexp line-regexp invert-match count count-matches files-with-matches files-without-match files type-list hidden no-ignore no-ignore-vcs no-ignore-parent no-ignore-dot no-ignore-global no-ignore-messages follow line-number no-line-number with-filename no-filename column heading no-heading null only-matching quiet text multiline multiline-dotall pcre2 no-messages json stats trim unrestricted binary no-config vimgrep pretty byte-offset passthru crlf one-file-system no-unicode regexp file glob iglob type type-not max-count max-depth maxdepth context after-context before-context color replace threads sort sortr max-filesize max-columns path-separator encoding engine ignore-file glob-case-insensitive no-glob-case-insensitive' });
add('stat', { f: 'LtxlnqrsFf', v: 'c', l: 'dereference file-system terse format printf' });
add('file', { f: 'bhikLnNrvI', l: 'brief dereference no-dereference mime mime-type mime-encoding keep-going no-pad no-buffer raw' }); // no -C, -m, -f, -P (they write or read other files), no -z/-s/-p (they run decompressors, read devices, reset times)
add('du', { f: 'abchHklmsxLPSD0', v: 'tB', vn: 'd', l: 'all apparent-size bytes total dereference-args human-readable si summarize one-file-system dereference no-dereference separate-dirs count-links inodes null max-depth threshold block-size time time-style exclude' });
add('df', { f: 'ahHiklmPTv', v: 'txB', l: 'all human-readable si inodes local portability print-type total sync no-sync output block-size type exclude-type' });
add('uname', { f: 'asnrvmpio', max: 0, l: 'all kernel-name nodename kernel-release kernel-version machine processor hardware-platform operating-system' });
add('which', { f: 'as', l: 'all' });
add('basename', { f: 'az', v: 's', l: 'multiple zero suffix' });
add('dirname', { f: 'z', l: 'zero' });
add('realpath', { f: 'emsqzLP', l: 'canonicalize-existing canonicalize-missing no-symlinks quiet zero strip logical physical relative-to relative-base' });
add('readlink', { f: 'femnqsvz', l: 'canonicalize canonicalize-existing canonicalize-missing no-newline quiet silent verbose zero' });
add('sort', { f: 'bdfghiMnRrsuVzmcC', v: 'kt', l: 'ignore-leading-blanks dictionary-order ignore-case general-numeric-sort human-numeric-sort ignore-nonprinting month-sort numeric-sort random-sort reverse stable unique version-sort zero-terminated check merge sort field-separator key' });
// uniq's second operand is its OUTPUT file, so it takes at most one.
add('uniq', { f: 'cdDuiz', vn: 'fsw', max: 1, l: 'count repeated all-repeated unique ignore-case skip-fields skip-chars check-chars zero-terminated group' });
add('cut', { f: 'snz', v: 'bcfd', l: 'complement only-delimited zero-terminated bytes characters fields delimiter output-delimiter' });
add('tr', { f: 'cCdst', max: 2 });
add('date', { f: 'uR', o: 'I', v: 'dr', lv: 'date reference', l: 'utc universal rfc-email rfc-2822 iso-8601 rfc-3339',
  op: (word) => word.startsWith('+') }); // a bare operand like 1026120026 SETS the clock; only +FORMAT is a format
add('id', { f: 'ugGnrazZ', l: 'user group groups name real context zero' });
add('hostname', { f: 'sfiIdaAyv', max: 0 }); // `hostname NAME` renames the machine
add('whoami', { l: 'help version', op: (word) => /^\/(all|user|groups|priv|upn|fqdn|logonid|nh)$/i.test(word) });
add('tree', { f: 'adfilpsugDFqNQrtvxCnASUchJX', v: 'LPIHT', l: 'help version filelimit charset sort timefmt noreport dirsfirst filesfirst prune du si gitignore matchdirs ignore-case inodes device nolinks' }); // no -o, no -R
// `less` and `more` are not here: they wait for keys, and `less` can run commands.

/** Long options that take the next word as their value ("--max-count 3"). The others take one only behind "=". */
const TAKES = new Set(words('max-count after-context before-context context label binary-files include exclude exclude-dir regexp file directories devices group-separator glob iglob type type-not max-depth maxdepth replace threads sort sortr max-filesize max-columns path-separator encoding engine ignore-file filelimit charset timefmt block-size threshold time time-style indicator-style hide ignore width tabsize grep author committer since until after before date'));
/** What an option of a program is: 'flag', 'value' (it takes the next word), or null: not known. */
export function optionOf(sp, name) {
  if (name.length === 1) return (sp.v + sp.vn).includes(name) ? 'value' : (sp.f + sp.o).includes(name) || (sp.n && /\d/.test(name)) ? 'flag' : null;
  return !sp.l.has(name) ? null : TAKES.has(name) || (name === 'color' && sp === SPECS.get('rg')) ? 'value' : 'flag';
}

/** git subcommands that only read, with the options they may take. */
const GIT_VIEW = 'oneline graph decorate no-decorate all branches tags remotes stat shortstat numstat dirstat name-only name-status patch no-patch raw summary compact-summary abbrev-commit no-abbrev-commit abbrev reverse follow no-merges merges first-parent full-history simplify-by-decoration simplify-merges ancestry-path left-right left-only right-only cherry-pick cherry-mark cherry topo-order date-order author-date-order relative-date all-match invert-grep regexp-ignore-case extended-regexp fixed-strings perl-regexp no-color color color-words word-diff word-diff-regex minimal patience histogram diff-algorithm check exit-code quiet cached staged merge-base no-index no-ext-diff no-textconv find-renames find-copies find-copies-harder no-renames ignore-space-change ignore-all-space ignore-space-at-eol ignore-blank-lines ignore-cr-at-eol function-context show-function unified inter-hunk-context src-prefix dst-prefix no-prefix full-index binary text source use-mailmap mailmap no-mailmap log-size notes no-notes show-signature diff-merges boundary children parents no-walk sparse date format pretty author committer grep since until after before max-count skip min-parents max-parents diff-filter encoding stat-width stat-name-width stat-graph-width stat-count count';
const VIEW = spec({ f: 'pswbMCizuacmrtqEFPR', vn: 'nU', v: 'SGL', n: true, l: GIT_VIEW });
const LISTING = ['l', 'list', 'contains', 'no-contains', 'merged', 'no-merged', 'points-at'], listed = (seen, count) => count === 0 || LISTING.some(name => seen.has(name));
export const GIT = new Map(Object.entries({
  status: spec({ f: 'sbvz', o: 'u', l: 'short branch porcelain long ignored untracked-files ignore-submodules renames no-renames find-renames show-stash ahead-behind no-ahead-behind column no-column verbose null' }),
  log: VIEW, diff: VIEW, show: VIEW, 'rev-list': VIEW,
  shortlog: spec({ f: 'sneciw', l: `${GIT_VIEW} summary numbered email committer group` }),
  // Listing forms only. A name with no list option would CREATE a branch or a tag, and the options that change things are not here.
  branch: spec({ f: 'avri', l: 'list all remotes verbose show-current ignore-case contains no-contains merged no-merged points-at sort format abbrev no-abbrev color no-color column no-column omit-empty', post: listed }),
  tag: spec({ f: 'li', o: 'n', l: 'list sort contains no-contains merged no-merged points-at format column no-column ignore-case omit-empty color no-color', post: listed }),
  remote: spec({ f: 'v', l: 'verbose', max: 0 }),
  // `git config KEY` reads and `git config KEY VALUE` writes, so a key is only taken with --get; no --edit, --add, --unset, --file.
  config: spec({ f: 'lz', l: 'list get get-all get-regexp show-origin show-scope local global system worktree bool int bool-or-int path expiry-date type null name-only includes no-includes', lv: 'default',
    post: (seen, count) => (count > 0 ? ['get', 'get-all', 'get-regexp'].some(name => seen.has(name)) : seen.has('list') || seen.has('l')) }),
  'rev-parse': spec({ f: 'q', l: 'show-toplevel git-dir git-common-dir absolute-git-dir abbrev-ref symbolic symbolic-full-name short verify is-inside-work-tree is-inside-git-dir is-bare-repository is-shallow-repository show-prefix show-cdup show-superproject-working-tree all branches tags remotes quiet revs-only no-revs flags no-flags local-env-vars show-object-format path-format', lv: 'default git-path' }),
  'ls-files': spec({ f: 'cdmoiskuzvtfD', l: 'cached deleted modified others ignored stage directory unmerged killed no-empty-directory error-unmatch exclude-standard exclude full-name eol deduplicate recurse-submodules sparse abbrev resolve-undo format' }),
  'ls-tree': spec({ f: 'rtdlz', l: 'name-only name-status long full-name full-tree object-only abbrev format' }),
  blame: spec({ f: 'wMCespltbfnc', v: 'L', l: 'porcelain line-porcelain incremental show-email show-name show-number date root abbrev' }),
  describe: spec({ l: 'all tags always long dirty broken contains abbrev match exclude first-parent exact-match candidates' }),
  'cat-file': spec({ f: 'tsep', l: 'batch batch-check batch-all-objects allow-unknown-type buffer unordered follow-symlinks mailmap use-mailmap' }), // no --textconv, --filters
  // No -O / --open-files-in-pager: they run a program on the matches.
  grep: spec({ f: 'aiIlLcnvwHhEFGPqpWrzUo', v: 'e', vn: 'ABCm', n: true, l: 'no-index untracked cached no-exclude-standard exclude-standard recurse-submodules text ignore-case word-regexp invert-match full-name extended-regexp basic-regexp perl-regexp fixed-strings line-number column files-with-matches name-only files-without-match count null only-matching quiet no-color color break heading show-function function-context all-match and or not max-depth max-count threads after-context before-context context recursive no-recursive' }),
}));

/** Parameters of the PowerShell commands that take places: without a value, and with one. The start of a name can mean another one, so it is not known. */
export const POWER = ['r s la recurse force file directory name hidden readonly system raw quiet list simplematch casesensitive allmatches notmatch noemphasis verbose vb whatif confirm passthru container asbytestream followsymlink',
  'ea wa ia depth filter include exclude attributes totalcount tail head first last readcount encoding delimiter stream context culture erroraction warningaction informationaction outvariable ov pattern property algorithm xpath value itemtype destination dest newname'].map(t => new Set(words(t)));
/** findstr is no program that runs without a card, so it is not in SPECS. */
export const FINDSTR = spec({ f: 'bcefgilmnoprsvx' });
/** The options that go into the folders below, and those that go through links there. */
export const DEEPER = { grep: /^(?:[dRr]|recursive|directories|dereference-recursive)$/, findstr: /^s$/, ls: /^(?:R|recursive)$/ };
export const THROUGH = { grep: /^(?:R|dereference-recursive)$/, findstr: /^s$/, rg: /^(?:L|follow)$/, tree: /^l$/ };

/** These hand on what they get. */
export const PASS = /^(?:where|where-object|\?|sort|sort-object|select|select-object|get-unique)$/i;
/** These run a block for each of them. */
export const EACH = /^(?:%|foreach|foreach-object)$/;
/** Words in front of a program: "$x = gci", "$x = . gci", "foreach ($f in gci)", "LC_ALL=C grep", "timeout 5 grep". */
export const FRONT = /^(?:(?:\[[\w.]+(?:\[\])?\])*\$[\w:]+|\.|[-+]?=|return|in|if|elif|while|until|then|do|else|!|sudo|env|time|timeout|nohup|exec|command|\d+[smh]?|\w+=.*)$/i;

/** closed-places.mjs: what a program does with the places it takes. Of a program that is not here nothing is understood. */
export const KINDS = new Map(Object.entries({
  list: 'get-childitem gci ls dir', item: 'get-item gi get-itemproperty gp resolve-path rvpa convert-path get-location gl pwd', read: 'get-content gc cat type get-filehash select-xml test-path',
  search: 'select-string sls grep egrep fgrep rg findstr', below: 'tree du find', write: 'set-content sc add-content ac clear-content clc out-file tee-object tee new-item ni', open: 'invoke-item ii head tail wc stat df file sort uniq cut nl tac less more realpath readlink',
  remove: 'remove-item ri rm rmdir rd del erase', move: 'move-item mi mv move rename-item rni ren', copy: 'copy-item cpi cp copy xcopy robocopy',
  script: 'get-command gcm get-help help', cd: 'cd chdir sl set-location pushd push-location popd pop-location',
}).flatMap(([kind, names]) => words(names).map(name => [name, kind])));
/** These are programs also in PowerShell. */
export const EXTERNAL = /^(?:[ef]?grep|rg|findstr|tree|du|df|find|head|tail|wc|stat|file|uniq|cut|nl|tac|less|more|realpath|readlink|xcopy|robocopy|git)$/;

export const WILD = /(?<!`)[*?[]/;
/** The signs of a name with wildcards. "[ab]" counts as any one sign. Behind the last "]" a "[" is a sign like others: to look for its end took seconds. */
export const partsOf = name => {
  const end = name.lastIndexOf(']') + 1, all = [name.slice(0, end).match(/`[^]|\[[!^]?\]?(?:\[[:=.]\w+[:=.]\]|[^\]])*\]|[^]/g), name.slice(end).match(/`[^]|[^]/g)];
  return all.flatMap(x => x ?? []).map(t => (t.length < 2 ? t : t[0] === '`' ? { sign: t[1] } : '?'));
};
/** Whether a name fits a part with wildcards. It goes back to the last star only, so many stars cost no time. */
export function fits(name, part) {
  let n = 0, p = 0, star = -1, from = 0;
  while (n < name.length) {
    if (part[p] === '*') { star = p++; from = n; }
    else if (part[p] === '?' || (part[p]?.sign ?? part[p]) === name[n]) { p++; n++; }
    else if (star >= 0) { p = star + 1; n = ++from; } else return false;
  }
  while (part[p] === '*') p++;
  return p === part.length;
}
