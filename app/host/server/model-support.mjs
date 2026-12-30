import { engineCards, vendorName } from './model-devices.mjs';
// Pure policy shared with Models. A CPU image reader or CPU expert offload still requires a GPU.
export const GPU_REQUIRED = 'Local models require a supported GPU. Check your graphics driver or use an API connection.';

export function gpuReason(hardware) {
  // A probe that hasn't returned differs from a completed probe with no adapters.
  if (!Array.isArray(hardware?.gpus)) return null;
  const cards = engineCards(hardware.gpus, hardware.engine_vendor);
  if (cards.some(g => g.usable !== false)) return null;
  return cards.find(g => g.problem)?.problem || GPU_REQUIRED;
}

export function backendReason(hardware, family, model, version) {
  const absent = gpuReason(hardware);
  if (absent) return absent;
  const vendor = vendorName(hardware?.engine_vendor) || vendorName(engineCards(hardware?.gpus).find(g => g.usable !== false)?.vendor);
  const q = version?.qwen4;
  const backend = q?.backend ?? version?.ling32?.backend ?? version?.nemochonk?.backend ?? version?.glimmer?.backend ?? version?.dsv41?.backend;
  if (backend && vendor && vendorName(backend) !== vendor) return 'This build requires a different GPU.';
  const needsNvidia = family === 'nvfp4' || /^nvfp4(?:-|$)/i.test(model) ||
    (family === 'hy4-flash' && /^Q4_K_M_MTP_/i.test(model));
  if (needsNvidia && vendor && vendor !== 'nvidia') return 'Requires an NVIDIA GPU.';
  if (version?.gpu_vendor && vendor && version.gpu_vendor !== vendor) return 'This build requires a different GPU.';
  if (family === 'qwen4-35b-a3b' && /^(?:UkisAI-)?GSQ-RCO-Q2_K_XL$/i.test(model) && vendor && vendor !== 'intel')
    return 'This version requires Intel Arc.';
  if (family === 'qwen4-35b-a3b' && vendor === 'apple' && /GSQ-RCO-(IQ|Q2)/i.test(model)) {
    // Older Control versions did not ship Metal kernels for IQ3. Require an
    // explicit catalog match before enabling either of the newer builds.
    const supported = /^GSQ-RCO-IQ3_(XXS|S)$/.test(model) && q?.build === model &&
      q.backend === 'metal' && q.engine_exists === true;
    if (!supported) return 'This version is unavailable on Metal.';
  }
  if (version?.glimmer?.shipped === false || version?.dsv41?.shipped === false ||
      version?.nemochonk?.shipped === false || version?.nemochonk?.engine_exists === false ||
      version?.qwen4?.engine_exists === false || version?.ling32?.engine_exists === false ||
      (version?.offered === false && (family === 'nemochonk' || version.offered_note))) {
    return version.offered_note || version.glimmer?.backend_words || version.dsv41?.backend_words || version.nemochonk?.backend_words || 'Not available here yet';
  }
  return null;
}
