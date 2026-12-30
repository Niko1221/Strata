/** The UI must never confuse an HTTP error body with a model configuration. */
export function nativeSettingsValues(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Native settings must be an object.');
  }
  return value as Record<string, unknown>;
}
export function nativeSettingsResponse(input: unknown) {
  const response = nativeSettingsValues(input);
  if (typeof response.error === 'string') throw new Error(response.error);
  return {
    values: nativeSettingsValues(response.values),
    mcp: response.mcp === undefined ? {} : nativeSettingsValues(response.mcp),
  };
}

/** A missing or mismatched response must not enable an external file action. */
export function validSettingsFile(value: unknown, model: string): boolean {
  if (!value || typeof value !== 'object') return false;
  const file = value as { model?: unknown; issues?: unknown };
  return file.model === model && Array.isArray(file.issues) && file.issues.every(issue =>
    !!issue && typeof issue.code === 'string' && ['warning', 'error'].includes(issue.level) &&
    !!issue.params && typeof issue.params === 'object' && !Array.isArray(issue.params));
}
