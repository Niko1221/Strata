import '../styles/model-logo.css';

// Keep asset paths local and independent of user-entered names or catalog URLs.
const marks: [RegExp, string][] = [
  [/^qwen(?=\d|\b)/i, 'qwen-color'],
  [/^(?:tencent[ /-])?(?:hy4|hunyuan)\b/i, 'hunyuan-color'],
  [/^(?:inclusionai[ /-])?ling(?=\d|\b)/i, 'ling-color'],
  [/^(?:inkling|thinking[ -]?machines)\b/i, 'thinkingmachines'],
  [/^(?:nemochonk|mistral)\b/i, 'mistral-color'],
  [/^(?:meta\b|muse[- ]?glimmer|glimmer\b)/i, 'meta-color'],
  [/^(?:openai|gpt)\b/i, 'openai'],
  [/^(?:anthropic|claude)\b/i, 'anthropic'],
  [/^deepseek\b/i, 'deepseek-color'],
  [/^openrouter\b/i, 'openrouter'],
  [/^baseten\b/i, 'baseten'],
  [/^cerebras\b/i, 'cerebras-color'],
  [/^fireworks\b/i, 'fireworks-color'],
  [/^(?:google(?: gemini)?$|gemini\b)/i, 'gemini-color'],
  [/^groq\b/i, 'groq'],
  [/^hugging ?face\b/i, 'huggingface-color'],
  [/^minimax\b/i, 'minimax-color'],
  [/^(?:moonshot ?ai|kimi)\b/i, 'kimi-color'],
  [/^nvidia\b/i, 'nvidia-color'],
  [/^amd\b/i, 'amd-color'],
  [/^intel\b/i, 'intel-color'],
  [/^apple\b/i, 'apple'],
  [/^together(?: ai)?$/i, 'together-color'],
  [/^vercel\b/i, 'vercel'],
  [/^(?:xai|grok)\b/i, 'xai'],
  [/^z\.?ai\b/i, 'zai'],
];

function markFor(name?: string) {
  return name && marks.find(([pattern]) => pattern.test(name.trim()))?.[1];
}

/** Decorative only. The adjacent family or provider name supplies the label. */
export function ModelLogo({ family, title, size = 34 }: { family?: string; title?: string; size?: number }) {
  const mark = markFor(family) || markFor(title);
  const initial = (title || family || '').match(/[\p{L}\p{N}]/u)?.[0] ?? '?';
  return (
    <span className="model-logo" aria-hidden="true" style={{ width: size, height: size, fontSize: size / 2 }}>
      {mark ? <img src={`/icons/models/${mark}.svg`} alt="" draggable={false}/> : initial}
    </span>
  );
}
