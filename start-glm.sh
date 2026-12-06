#!/bin/sh
# One-command start of the GLM-5.3-Flash API server on the LAN.
export MAYA_GLM_SEQS=1  # 判卷单序列 (12-06: CUDA0 序列状态 2141MB×2 不 fit 的引擎自述解法)
# The real script is tools/glm/start.sh; this wrapper exists so the repository
# root has one obvious entry point. See that file for the environment overrides.
exec sh "$(dirname "$0")/tools/glm/start.sh" "$@"
