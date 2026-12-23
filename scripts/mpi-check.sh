#!/bin/bash
set -eo pipefail
source /opt/hccl-cluster/env.sh
exec timeout -k 10s 120s mpirun -f hostfile -n "$1" /opt/hccl-cluster/verify
