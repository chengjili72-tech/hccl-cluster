#!/bin/bash
# Optional import, only if the selected reference is absent.
set -euo pipefail
ctl=(nerdctl -n default)
if "${ctl[@]}" image inspect "$1" >/dev/null 2>&1;then
    echo "已存在 $1"
elif [[ $2 == pull ]];then
    "${ctl[@]}" pull "$1"
else
    test -f "$3" || { echo "本机缺少镜像归档 $3";exit 1; }
    "${ctl[@]}" load -i "$3"
fi
"${ctl[@]}" image inspect --format '{{.Id}}' "$1"
