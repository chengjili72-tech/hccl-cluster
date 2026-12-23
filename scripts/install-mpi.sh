#!/bin/bash
set -euo pipefail
cd /opt/hccl-cluster
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
cat >"$archive"
echo "$1  $archive" | sha256sum -c -
if [[ -x mpi/bin/mpirun && -f mpi.sha && $(cat mpi.sha) == "$1" ]]; then exit 0;fi
mkdir -p "mpi-$1"
tar -xzf "$archive" -C "mpi-$1"
test -x "mpi-$1/bin/hydra_pmi_proxy"
test -x "mpi-$1/bin/mpirun"
test -e "mpi-$1/lib/libmpi.so"
test -e "mpi-$1/include/mpi.h"
ln -sfnT "mpi-$1" mpi
echo "$1" >mpi.sha
