#!/bin/bash
set -euo pipefail
ip=$1 port=$2
shift 2
umask 077
cd /opt/hccl-cluster
: >authorized.new
: >known.new
: >hostfile.new
peers=()
users=()
while (( $# )); do
    dest=$1 client=$2 server=$3 ppn=$4
    shift 4
    peers+=("$dest")
    users+=("root@$dest")
    printf 'from="%s",no-agent-forwarding,no-port-forwarding,no-X11-forwarding ssh-ed25519 %s hccl@%s\n' "$dest" "$client" "$dest" >>authorized.new
    printf '[%s]:%s ssh-ed25519 %s\n' "$dest" "$port" "$server" >>known.new
    echo "$dest:$ppn" >>hostfile.new
done
mv authorized.new authorized
mv known.new known
mv hostfile.new hostfile
if ! grep -qs '^# hccl-cluster$' /root/.ssh/config;then
    cat >client.conf <<CFG
# hccl-cluster
Host ${peers[*]}
    Port $port
    User root
    IdentityFile /opt/hccl-cluster/client
    IdentitiesOnly yes
    UserKnownHostsFile /opt/hccl-cluster/known
    StrictHostKeyChecking yes
    UpdateHostKeys no
    BatchMode yes
    ConnectTimeout 8
Host *
CFG
    if [[ -f /root/.ssh/config ]];then cat /root/.ssh/config >>client.conf;fi
    install -m 600 client.conf /root/.ssh/config
fi
cat >sshd.new <<CFG
Port $port
ListenAddress $ip
HostKey /opt/hccl-cluster/server
PidFile /run/hccl-sshd.pid
AuthorizedKeysFile /opt/hccl-cluster/authorized
PermitRootLogin prohibit-password
PubkeyAuthentication yes
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
AllowUsers ${users[*]}
DisableForwarding yes
Subsystem sftp internal-sftp
CFG
/usr/sbin/sshd -t -f "$PWD/sshd.new"
mv sshd.new sshd.conf
if ! [[ -s /run/hccl-sshd.pid ]] || ! kill -0 "$(cat /run/hccl-sshd.pid)" 2>/dev/null;then
    /usr/sbin/sshd -f "$PWD/sshd.conf"
fi
