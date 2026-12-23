#!/bin/bash
# Read-only preflight, then create or reuse only our own identical container.
set -euo pipefail
action=$1 name=$2 image=$3 ip=$4 port=$5 iface=$6 count=$7 cluster=$8 runtime=$9
ctl=(nerdctl --namespace default)
[[ $(id -u) == 0 ]] || { echo "需要宿主机 root 权限"; exit 1; }
for t in nerdctl ss ip awk sha256sum npu-smi;do
    command -v "$t" >/dev/null || { echo "宿主机缺少 $t"; exit 1; }
done
ip -o -4 addr show dev "$iface" | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$ip" >/dev/null ||
    { echo "$ip 不在 $iface 上"; exit 1; }
[[ -x $runtime ]] || { echo "找不到 Ascend Runtime $runtime"; exit 1; }
for ((i=0;i<count;i++)); do
    [[ -c /dev/davinci$i ]] || { echo "缺少 /dev/davinci$i"; exit 1; }
done
image_id=$("${ctl[@]}" image inspect --format '{{.Id}}' "$image")
echo "IMAGE $image_id"
label="$cluster-${image_id#sha256:}"
mapfile -t ids < <("${ctl[@]}" ps -a --format '{{.ID}} {{.Names}}' | awk -v n="$name" '$2==n {print $1}')
if (( ${#ids[@]} )); then
    [[ ${#ids[@]} == 1 ]] && [[ $("${ctl[@]}" inspect --format '{{index .Config.Labels "hccl.cluster"}}' "${ids[0]}") == "$label" ]] ||
        { echo "同名容器不属于此配置，请改用 --name 和空闲端口"; exit 1; }
    if [[ $("${ctl[@]}" inspect --format '{{.State.Running}}' "${ids[0]}") == true ]]; then
        echo "REUSE $name"
        exit 0
    fi
fi
listeners=$(ss -Hlnt "sport = :$port")
[[ -z $listeners ]] || { echo "SSH 端口 $port 已占用，请改用 --port"; exit 1; }
[[ $action == create ]] || exit 0
if (( ${#ids[@]} )); then
    "${ctl[@]}" start "${ids[0]}"
    exit 0
fi
"${ctl[@]}" run -d --name "$name" --label "hccl.cluster=$label" \
  --privileged --net=host --ipc=host --ulimit memlock=-1:-1 \
  --runtime="$runtime" -e "ASCEND_VISIBLE_DEVICES=$(seq -s, 0 $((count-1)))" \
  -e "NODE_IP=$ip" --entrypoint /bin/bash "$image" -ec '
    if [[ -f /opt/hccl-cluster/sshd.conf ]]; then
        /usr/sbin/sshd -f /opt/hccl-cluster/sshd.conf
    fi
    exec sleep infinity'
