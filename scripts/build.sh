#!/bin/bash
set -eo pipefail
cd /opt/hccl-cluster
ifname=$1
slots=$2
# This environment is also the manual entry point on the first container.
{
    printf 'export HCCL_SOCKET_IFNAME=%q\n' "$ifname"
    printf 'export ASCEND_RT_VISIBLE_DEVICES=%q\n' "$(seq -s, 0 $((slots-1)))"
    cat <<'ENV'
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
export ASCEND_DIR=/usr/local/Ascend/ascend-toolkit/latest
export MPI_HOME=/opt/hccl-cluster/mpi
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:/usr/lib64:${LD_LIBRARY_PATH:-}"
export HCCL_SOCKET_FAMILY=AF_INET HCCL_HOST_SOCKET_PORT_RANGE=auto
export HYDRA_IFACE="$HCCL_SOCKET_IFNAME" HYDRA_LAUNCHER=ssh
export HCCL_DFS_CONFIG=task_exception:off HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=200
export HCCL_BUFFSIZE=2048 HCCL_TEST_PROFILING=0
export ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_GLOBAL_EVENT_ENABLE=1
cd /opt/hccl-cluster/hccl_test
ENV
} >env.sh
if [[ ! -d hccl_test ]];then
    cp -rL /usr/local/Ascend/ascend-toolkit/latest/tools/hccl_test hccl_test
fi
source ./env.sh
ln -sfn ../hostfile hostfile
if ! cmp -s ../mpi.sha .built-mpi || [[ ! -x bin/alltoall_test ]];then
    make -j4 all MPI_HOME="$MPI_HOME" ASCEND_DIR="$ASCEND_DIR"
    cp ../mpi.sha .built-mpi
fi
ldd bin/alltoall_test >../ldd.txt
if grep -q 'not found' ../ldd.txt;then cat ../ldd.txt;exit 1;fi
mpichversion |head -n 2 || true
cat >../verify.c <<'C'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    int rank, size, total;
    char node[64] = {0};
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    FILE *fp = fopen("/opt/hccl-cluster/node","r");
    if (!fp || fscanf(fp,"%63s",node)!=1) MPI_Abort(MPI_COMM_WORLD,1);
    fclose(fp);
    MPI_Allreduce(&rank,&total,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    printf("RANK %d SIZE %d NODE %s SUM %d\n",rank,size,node,total);
    MPI_Finalize();
    return 0;
}
C
gcc ../verify.c -I"$MPI_HOME/include" -L"$MPI_HOME/lib" -lmpi -o ../verify
echo "BINARIES $(cd bin && echo *_test)"
