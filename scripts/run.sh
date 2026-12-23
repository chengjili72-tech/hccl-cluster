#!/bin/bash
set -eo pipefail
source /opt/hccl-cluster/env.sh
seconds=$1
export ASCEND_PROCESS_LOG_PATH="/opt/hccl-cluster/plog/$2"
shift 2
exec timeout -k 15s "${seconds}s" "$@"
