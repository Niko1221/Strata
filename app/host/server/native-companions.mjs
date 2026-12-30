/** Companion GGUF files for the two engines that take --mmproj and --vision-mode. */
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { flagValue, setFlag } from './native-user-args.mjs';
import { isGlimmer, GLIMMER_FAMILY, GLIMMER_ARCH, GLIMMER_DRAFT_KEY, GLIMMER_DFLASH_FILE,
  GLIMMER_VISION_KEY, GLIMMER_VISION_DEVICE_KEY, glimmerPicturesCard, glimmerVisionDevice,
  glimmerVisionShard, glimmerPictureArgs, withoutGlimmerVision, glimmerMtpPatch, glimmerMtpChoice,
  glimmerEffortChoice, glimmerEffortPatch } from './glimmer.mjs';
import { isDsv41, DSV41_FAMILY, DSV41_ARCH, DSV41_DSPARK_KEY, DSV41_DSPARK_FILE,
  DSV41_VISION_KEY, DSV41_VISION_DEVICE_KEY, dsv41PicturesCard, dsv41VisionDevice,
  dsv41VisionShard, dsv41PictureArgs, withoutDsv41Vision, dsv41MtpPatch, dsv41MtpChoice,
  dsv41EffortChoice, dsv41EffortPatch, dsv41ClampParallel } from './dsv41.mjs';

const glimmer = {
  family: GLIMMER_FAMILY, arch: GLIMMER_ARCH, draft: GLIMMER_DRAFT_KEY, file: GLIMMER_DFLASH_FILE,
  flag: '--draft', vision: GLIMMER_VISION_KEY, device: GLIMMER_VISION_DEVICE_KEY,
  card: glimmerPicturesCard, placement: glimmerVisionDevice, shard: glimmerVisionShard,
  pictureArgs: glimmerPictureArgs, strip: withoutGlimmerVision, mtp: glimmerMtpPatch, choice: glimmerMtpChoice,
  effort: 'glimmer_effort', effortChoice: glimmerEffortChoice, effortPatch: glimmerEffortPatch,
};
const dsv41 = {
  family: DSV41_FAMILY, arch: DSV41_ARCH, draft: DSV41_DSPARK_KEY, file: DSV41_DSPARK_FILE,
  flag: '--dspark-gguf', vision: DSV41_VISION_KEY, device: DSV41_VISION_DEVICE_KEY,
  card: dsv41PicturesCard, placement: dsv41VisionDevice, shard: dsv41VisionShard,
  pictureArgs: dsv41PictureArgs, strip: withoutDsv41Vision, mtp: dsv41MtpPatch, choice: dsv41MtpChoice,
  effort: 'dsv41_effort', effortChoice: dsv41EffortChoice, effortPatch: dsv41EffortPatch,
};
export const companionEngine = cfg => isGlimmer(cfg) ? glimmer : isDsv41(cfg) ? dsv41 : null;
export const companionFamily = family => family === GLIMMER_FAMILY || family === DSV41_FAMILY;

function placement(cfg, hardware) {
  const ids = Array.isArray(cfg.gpu) ? cfg.gpu : cfg.gpu == null ? [] : [cfg.gpu];
  const gpus = (hardware?.gpus ?? []).filter(card => card.usable !== false && (!ids.length || ids.includes(card.index)));
  return { gpus };
}

export function companionPicturePatch(cfg, file, word, hardware) {
  const e = companionEngine(cfg);
  const choice = word ?? cfg.ui_vision_device ?? cfg[e.device] ?? flagValue(cfg.args, '--vision-mode');
  const device = e.placement(e.card(placement(cfg, hardware)), choice);
  const args = [...e.strip(cfg.args), ...e.pictureArgs(file, device)];
  return { [e.vision]: file, [e.device]: device, args };
}

/** Apply per-start overrides only to the launch copy. Control keeps the prepared files for the next load. */
export function applyCompanionOptions(cfg, word, hardware, repo) {
  const e = companionEngine(cfg);
  if (!e) return;
  if (word === 'no' || (word == null && cfg.ui_vision_enabled === false)) {
    delete cfg[e.vision];
    delete cfg[e.device];
    cfg.ui_vision_enabled = false;
    cfg.args = e.strip(cfg.args);
  } else if (e.shard(cfg)) {
    Object.assign(cfg, companionPicturePatch(cfg, e.shard(cfg), word, hardware));
  }
  if (cfg.ling_mtp != null) {
    for (const [k,v] of Object.entries(e.mtp(cfg.ling_mtp))) {
      if (v == null) delete cfg[k];
      else cfg[k] = v;
    }
  }
  delete cfg.ling_mtp;
  if (e === glimmer && cfg.drafting === 'off') {
    // Legacy Glimmer configs written by setup.py set "drafting": "off" to mean "no Qwen Flash-Next draft pack".
    // Never let that strip Glimmer's DFlash-2 drafter (--draft); only explicit cfg.mtp === false disables it (#12263).
    delete cfg.drafting;
  } else if (e === dsv41 && cfg.mtp === true && cfg.drafting === 'off') {
    delete cfg.drafting;
  }
  const draftOff = e === glimmer ? cfg.mtp === false : (cfg.mtp === false || cfg.drafting === 'off');
  if (draftOff) {
    delete cfg[e.draft];
    cfg.args = setFlag(cfg.args, e.flag, null);
    if (e === dsv41) cfg.args = setFlag(cfg.args, '--dspark', 'off');
  } else if (cfg.mtp === true) {
    const model = flagValue(cfg.args, '--model');
    const file = flagValue(cfg.args, e.flag) || cfg[e.draft] || (model && join(dirname(resolve(repo, model)), e.file));
    if (file && existsSync(resolve(repo, file))) {
      cfg[e.draft] = file;
      cfg.args = setFlag(cfg.args, e.flag, file);
      if (e === dsv41 && flagValue(cfg.args, '--dspark') === 'off') cfg.args = setFlag(cfg.args, '--dspark', null);
    }
  }
  if (cfg.parallel != null) {
    const cards = placement(cfg, hardware);
    if (e === dsv41) cfg.parallel = dsv41ClampParallel(cfg.parallel, e.card(cards), cards.gpus.length);
    cfg.args = setFlag(cfg.args, '--parallel', cfg.parallel);
  }
}
