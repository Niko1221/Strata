#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
models="$HOME/strata/data/Strata-data/nemochonk"
model="$models/NemoChonk-Nano-95B-A7B-Ultra.strata"
draft="$models/NemoChonk-Nano-95B-A7B-DMTP5.strata"
[[ -r "$model" && -r "$draft" ]] || { echo '找不到模型文件'; exit 1; }
./ncx --version
python3 ncx_spill_smoke.py --help >/dev/null
nvidia-smi -L
systemctl is-active --quiet strata.service || { echo 'strata.service 未运行，已退出'; exit 1; }
sudo -v
family=$(sudo podman inspect --format '{{range .Config.Env}}{{println .}}{{end}}' strata | grep '^FAMILY=' || true)
[[ "$family" == FAMILY=qwen ]] || { echo '无法确认 strata 容器正在运行 Qwen，未停服'; exit 1; }
restore_qwen() {
    echo '正在恢复 Qwen'
    sudo systemctl start strata.service || { echo '请运行 sudo systemctl start strata.service'; exit 1; }
    systemctl is-active strata.service
}
trap restore_qwen EXIT
trap 'exit 130' INT TERM
sudo systemctl stop strata.service
nvidia-smi --query-gpu=name,memory.free --format=csv
python3 ncx_spill_smoke.py ./ncx "$model" --dmtp5 "$draft" --long-switches --timeout 900 2>&1 | tee long.log
