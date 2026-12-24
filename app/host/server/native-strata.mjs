/**
 * The one test the app's code asks wherever the question is "is this a native `.strata` program": Hy4-Flash (both forms), Inkling-2-Mini, Ling-3.2-Air, Qwen4-35B-A3B or NemoChonk-Nano-95B-A7B. All five run on
 * their own engine program, take none of the Flash-Next memory options (--vram-reserve-mib, --pool-workers, --resident-budget-gib, --batch, --spec ...), read pictures inside
 * their own runner from a `--vision <shard>` file and are installed by their own installer (setup.py). Code that differs by family still asks isHy4 / isInkling / isLing32.
 */
import { isHy4, isHy4Family, hy4VisionShard, withoutHy4Vision } from './hy4.mjs';
import { isInkling, isInklingFamily, inklingVisionShard, withoutInklingVision } from './inkling.mjs';
import { isLing32, isLing32Family, ling32VisionShard, withoutLing32Vision } from './ling32.mjs';
import { isQwen4, isQwen4Family, qwen4VisionShard, withoutQwen4Vision } from './qwen4.mjs';
import { isNemochonk, isNemochonkFamily, nemochonkVisionShard, withoutNemochonkVision } from './nemochonk.mjs';
import { isGlimmer, isGlimmerFamily, glimmerVisionShard, withoutGlimmerVision } from './glimmer.mjs';
import { isDsv41, isDsv41Family, dsv41VisionShard, withoutDsv41Vision } from './dsv41.mjs';

export const isNativeStrata = config => isHy4(config) || isInkling(config) || isLing32(config) || isQwen4(config) || isNemochonk(config) || isGlimmer(config) || isDsv41(config);
export const isNativeStrataFamily = family => isHy4Family(family) || isInklingFamily(family) || isLing32Family(family) || isQwen4Family(family) || isNemochonkFamily(family) || isGlimmerFamily(family) || isDsv41Family(family);
/** The picture reader file named in a native-strata run config (its args, or NemoChonk's `nemochonk_vision` / Glimmer's `glimmer_mmproj` / DeepSeek's `dsv41_mmproj` key), or null. */
export const nativeStrataVisionShard = config => isDsv41(config) ? dsv41VisionShard(config) : isGlimmer(config) ? glimmerVisionShard(config) : isNemochonk(config) ? nemochonkVisionShard(config) : isQwen4(config) ? qwen4VisionShard(config) : isLing32(config) ? ling32VisionShard(config) : isInkling(config) ? inklingVisionShard(config) : hy4VisionShard(config);
/** The args list without the picture reader (and what goes with it) of whichever native-strata program the config is. */
export const withoutNativeStrataVision = (config, args) => isDsv41(config) ? withoutDsv41Vision(args) : isGlimmer(config) ? withoutGlimmerVision(args) : isNemochonk(config) ? withoutNemochonkVision(args) : isQwen4(config) ? withoutQwen4Vision(args) : isLing32(config) ? withoutLing32Vision(args) : isInkling(config) ? withoutInklingVision(args) : withoutHy4Vision(args);
