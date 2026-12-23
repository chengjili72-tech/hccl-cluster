#!/bin/bash
set -euo pipefail
cd /opt/hccl-cluster
while IFS=: read -r peer slots;do
    check=$(ssh -n "$peer" 'cat /opt/hccl-cluster/node; cat /opt/hccl-cluster/server.pub')
    [[ $check == "$peer"$'\n'"ssh-ed25519 "* ]] || { echo "SSH 节点验证失败 $peer";exit 1; }
    echo "SSH $peer OK"
done <hostfile
