/** Keep test processes separate from the owner's live Strata and Harness settings. */
export function isolatedTestEnvironment(inherited, profile) {
 const env=Object.fromEntries(Object.entries(inherited).filter(([name])=>!/^(STRATA_|DSH_)/i.test(name)));
 // The test runner needs the explicitly selected tools even with an isolated profile.
 for (const key of ['STRATA_HARNESS_DIR', 'STRATA_TEST_CHROME', 'STRATA_TEST_BROWSER_EXE']) {
   const value = Object.entries(inherited).find(([name]) => name.toUpperCase() === key)?.[1];
   if (value) env[key] = value;
 }
 return {...env,...profile};
}
