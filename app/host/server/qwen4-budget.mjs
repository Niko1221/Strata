// Fresh-install staging estimates in decimal GB. GGUF_QUANTS[*].extra_gb
// covers the split weights, expert pack and draft runtime in Control 0.2.38.
// For .strata, main_disk_need_bytes includes the local conversion and readers.
const preparation = {
  Compact: 4.73, Balanced: 4.73, Ultra: 6.83,
  'UD-Q4_K_XL': 27, 'UD-IQ4_XS': 23, 'UD-IQ3_XXS': 19.5, 'UD-Q5_K_XL': 30,
  'UD-Q6_K_XL': 32.5, 'UD-Q8_K_XL': 44.5, 'UD-Q4_K_M': 26,
  'UD-IQ1_S': 11.0, 'UD-IQ1_M': 12.0, 'UD-IQ2_XXS': 13.5, 'UD-IQ2_XS': 14.5,
  'UD-IQ2_S': 15.5, 'UD-IQ2_M': 16.5, 'UD-Q2_K_XL': 17.5, 'UD-IQ3_S': 19.5,
  'UD-Q3_K_XL': 21.0, 'UD-IQ4_NL': 23.0, 'UD-Q4_K_S': 24.0, 'UD-Q5_K_S': 27.5,
  'UD-Q5_K_M': 28.5, 'UD-Q6_K': 31.0, 'Q8_0': 40.5,
  'GSQ-RCO-IQ2_S': 15.5, 'GSQ-RCO-Q2_K_XL': 16.5, 'GSQ-RCO-IQ3_XXS': 17.5, 'GSQ-RCO-IQ3_S': 19.5,
  'GSQ-RCO-Q3_K_XXS': 16.5, 'GSQ-RCO-Q3_K': 19.5, 'GSQ-RCO-Q3_K_XL': 21.5, 'GSQ-RCO-Q4_K_S': 23.5,
  'AD-Uncensored-IQ2_XXS': 14.6, 'AD-Uncensored-IQ2_XS': 15.7, 'AD-Uncensored-IQ3_S': 22.6,
  'AD-Uncensored-IQ4_XS': 25.6, 'AD-Uncensored-Q4_K_M': 27.5, 'AD-Uncensored-Q5_K_M': 31.3,
  'AD-Uncensored-Q6_K': 35.4, 'AD-Uncensored-Q8_0': 41.2,
};

/** Free space to allow on one drive, with Control's 5 GB preparation margin.
 * The installer still performs the final check. An unfamiliar build keeps
 * the generic 8 GB allowance until Control reports a more specific figure. */
export function qwen4BudgetGb(model, downloadGb) {
  const key = model.replace(/^UkisAI-/, '').replace(/-abliterated$/, '');
  const extra = Object.hasOwn(preparation, key) ? preparation[key] + 5 : 8;
  return Math.ceil(downloadGb + extra);
}
