#!/bin/bash
set -eo pipefail
# Check host state, without taking a device context on any card.
npu-smi info | awk -F'|' -v n="$1" '
/Ascend/ && $2 ~ /^[ ]*[0-9]+[ ]*$/ {dev=$2+0;if (dev<n && $4 ~ /OK/) healthy[dev]=1}
/0000:/ {if (dev<n && $5+0>0) print "UTIL",dev,$5+0}
/No running processes found in NPU/ {s=$2;sub(/^.*NPU /,"",s);idle[s+0]=1}
END {
    for(i=0;i<n;i++) if(!healthy[i] || !idle[i]) {print "NPU",i,"有进程或健康状态不明，停止打流"; bad=1}
    exit bad
}'
