/** Select which host test files to run.

    test.mjs used to append process.argv to the full file list, so `npm test -- tests/foo.test.mjs`
    still ran every test.  File arguments are an opt-in replacement: with none, the caller gets the
    exact full list; with one or more, only those files run.  Other arguments pass through to
    node --test unchanged. */

/** @param {string[]} args command-line arguments after `npm test --`
 *  @param {string[]} discovered sorted `tests/<name>.test.mjs` paths from the tests directory
 *  @returns {{passthrough: string[], files: string[]}} */
export function selectTestFiles(args,discovered){
  const selected=[];
  const passthrough=[];
  for(const arg of args){
    if(!arg.endsWith('.test.mjs')){
      passthrough.push(arg);
      continue;
    }
    // Accept both tests/foo.test.mjs and foo.test.mjs, on either separator, but
    // nothing outside the flat tests directory: a typo must fail loudly rather
    // than silently widen the run back to all files.
    let name=arg.replace(/\\/g,'/');
    if(name.startsWith('tests/'))name=name.slice('tests/'.length);
    if(!name||name.includes('/'))throw new Error('test files must be directly in tests/: '+arg);
    const rel='tests/'+name;
    if(!discovered.includes(rel))throw new Error('unknown test file: '+arg);
    if(!selected.includes(rel))selected.push(rel);
  }
  return {passthrough,files:selected.length?selected:[...discovered]};
}
