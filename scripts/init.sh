#!/bin/bash
set -euo pipefail
ip=$1
[[ $NODE_IP == "$ip" && $(id -u) == 0 ]]
for t in ssh ssh-keygen sshd tar make gcc g++ timeout sha256sum python3;do
    command -v "$t" >/dev/null || { echo "镜像缺少 $t"; exit 1; }
done
[[ -f /usr/local/Ascend/ascend-toolkit/latest/tools/hccl_test/Makefile ]]
umask 077
mkdir -p /opt/hccl-cluster /root/.ssh /run/sshd
chmod 700 /root/.ssh
cd /opt/hccl-cluster
printf '%s\n' "$ip" >node
for key in client server;do
    if [[ ! -f "$key" ]];then ssh-keygen -t ed25519 -N '' -q -f "$key" -C "hccl-$key@$ip";fi
    echo "KEY $key $(cat "$key.pub")"
done
echo "LIMIT $(ulimit -l)"
