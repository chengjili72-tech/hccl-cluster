# 多机 Ascend HCCL 打流

在一台控制机运行 `hccl.py`。输入顺序决定 rank 分布，第一个 IPv4 是主节点。每台使用相同数量的卡，默认从 0 到 15。

## 快速开始

控制机需要 Python 3.9+ 和 OpenSSH 客户端。已配置宿主机密钥的用户执行 `python3 hccl.py`。使用共同 root 密码时执行以下命令，密码在终端隐藏输入。首次连接请先核对主机指纹并将主机公钥加入 known_hosts。可信网络中可加 `--accept-new` 自动记录首次见到的公钥，已记录的公钥发生变化仍会拒绝连接。

```bash
python3 hccl.py --password
```

依次输入集群 IP、镜像名、打流命令和宿主机密码。IP 可以用逗号或空格分隔。打流命令直接回车会按节点数生成 AllToAll 命令。密码通过控制机 SSH 子进程环境和临时 ASKPASS 助手使用，请在可信控制机执行。脚本不把密码写入文件、命令行或日志。

### 四机运行示例

请将示例地址和镜像名换成实际值。也可以复制 `hccl.example.json` 为 `hccl.json` 后修改。本地配置和运行日志已加入忽略列表。

```bash
python3 hccl.py --password --accept-new \
  --hosts 192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4 \
  --image ascend-hccl:example \
  --name hccl-auto-1223 --port 22332 \
  --command 'mpirun -f hostfile -n 64 ./bin/alltoall_test -b 2k -e 2g -f 2 -d fp32 -p 16'
```

加 `--dry-run` 可离线预览 hostfile 和命令，无需 SSH 或密码。多节点示例使用文档保留地址。

```bash
python3 hccl.py --dry-run --image test:v1 \
  --hosts 192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4,192.0.2.5,192.0.2.6
```

| 主机数 | 每机进程 -p | 总进程 -n | 验证范围 |
| --- | --- | --- | --- |
| 2 | 16 | 32 | 32P 实机 AllToAll 和 AllReduce |
| 4 | 16 | 64 | 64P 实机 AllToAll，含容器停止后重启 |
| 6 | 16 | 96 | 离线生成命令、hostfile 和模拟 rank 校验 |
| 8 | 16 | 128 | 离线生成命令、hostfile 和模拟 rank 校验 |

节点数量由 IP 列表决定。脚本检查 `-n = 节点数 × --ppn` 和 `-p = --ppn`。更换拓扑或镜像时应换容器名，多个环境同时运行时应另选空闲端口。需要确保节点间网络互通和硬件拓扑支持所选规模。

## 运行条件与自动准备

- 宿主机使用 root SSH、nerdctl 的 default 命名空间、Ascend Docker Runtime、驱动、npu-smi 和 iproute。默认宿主机端口 22，容器 SSH 端口 22332，网卡 bond1。使用 `--ssh-port`、`--identity`、`--ssh-config`、`--port`、`--interface` 和 `--runtime` 调整。输入的 IP 必须在选定网卡上。
- 默认检查各节点本地镜像 ID 一致。若缺少指定镜像，可加 `--pull`，或用 `--image-tar /绝对路径/镜像.tar` 从每台宿主机已有的同路径归档导入。导入会加载归档中的标签。此次实测使用已有镜像。
- 仅使用可信镜像与专用节点。容器采用 privileged、host 网络和 IPC、无限制 memlock，拥有很高的宿主机访问权限。镜像需提供 Bash、OpenSSH 客户端与 sshd、Python 3、tar、make、GCC/G++、libibverbs 和含 hccl_test 源码的 CANN，安装根目录为 `/usr/local/Ascend/ascend-toolkit/latest`。
- 脚本在专用容器中分别生成 Ed25519 密钥，分发公钥、固定服务端公钥、限制来源 IP，并验证每一对节点的 SSH。保留宿主机 sshd 配置和原镜像。相同配置会复用脚本创建的同名容器，已停止的会重新启动。遇到其他同名容器或监听端口冲突会停止。
- 默认从首台宿主机的 `/usr/local/mpich-3.2.1` 读取已安装的 MPICH。可用 `--mpi-dir` 改路径或用 `--local-mpi` 指定控制机的兼容安装目录。需包含 MPI 头文件、共享库、mpirun 和 hydra_pmi_proxy。脚本校验归档、统一分发至容器、编译 hccl_test、检查动态库、逐个打开 HRN5 设备、验证 MPI rank 分布及跨机求和。其他网卡可使用 `--skip-hrn`。
- 开始打流前检查 NPU 健康与进程。发现占用或识别不了健康状态会中止。无进程但利用率非零时打印提示。检查后不会锁卡，避免多个作业同时调度到相同的卡。

## 自定义命令和手动执行

接受 `mpirun` 或 `mpiexec`、`-f hostfile`、`-n` 或 `-np`、`./bin/*_test` 和成对的单字母选项。必须指定 `-b`、`-e`、`-p`，建议设置 `-f 2`。支持追加 `-a aicpu_ts` 等参数。交互框内仅输入一条命令，管道、重定向和其他 shell 语句会被拒绝。

```bash
mpirun -f hostfile -n 32 ./bin/all_reduce_test -b 8K -e 64M -f 2 -d fp32 -o sum -p 16
```

只准备环境时将示例中的 `--command '...'` 换为 `--prepare-only`。之后登录第一个宿主机，按实际名称执行以下命令。手动执行需自行检查卡占用。

```bash
nerdctl -n default exec -it hccl-auto-1223 bash
source /opt/hccl-cluster/env.sh
cat hostfile
mpirun -f hostfile -n 64 ./bin/alltoall_test -b 2k -e 2g -f 2 -d fp32 -p 16
```

正常执行后容器保留运行，便于继续测试。停止时在每台宿主机确认没有任务，再执行 `nerdctl -n default stop hccl-auto-1223`，将名称替换为自己的容器名。后续可用原参数重新启动。

## 日志与排查

默认输出到控制机 `runs/时间戳/`，可用 `--output` 更改。打流超时默认 900 秒，用 `--timeout` 调整。输出包含集群配置、hostfile、分阶段日志、命令、原始 run.log 和过滤驱动加载提示的 benchmark.log。成功后生成 results.csv，保留消息字节数、平均耗时、算法带宽和校验结果。解析器针对本镜像的四列 HCCL 输出，使用倍增参数时也会检查档数。部分算子会按 rank 数调整实际字节数，应以日志为准。

失败时先查看报错节点及对应阶段日志。检查镜像 ID、SSH 端口、Ascend Runtime、RDMA 和卡占用。若中断，先在各节点确认没有残留任务，再用原配置重试。运行离线测试执行 `python3 -m unittest discover -s tests -v`。
