#!/usr/bin/env python3
"""Prepare and run Ascend HCCL tests on a homogeneous nerdctl cluster."""

import argparse
import concurrent.futures
import datetime
import getpass
import hashlib
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from bench import check_output, parse_command

SCRIPTS = Path(__file__).resolve().parent / "scripts"
RUNTIME = "/usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-runtime"

CONFIG_FILE = Path(__file__).resolve().parent / "hccl.json"
CONFIG_FIELDS = [
    "hosts", "image", "image_tar", "pull", "name", "port",
    "ssh_port", "ssh_config", "identity", "interface", "ppn",
    "mpi_dir", "local_mpi", "skip_hrn", "runtime", "command",
]


def explicit_cli_args():
    result = set()
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            result.add(arg[2:].split("=")[0].replace("-", "_"))
    return result


def load_config():
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            print(f"警告：配置文件 {CONFIG_FILE} 解析失败，将忽略")
    return {}


def save_config(a):
    cfg = {}
    for f in CONFIG_FIELDS:
        v = getattr(a, f, None)
        if v is None:
            continue
        if isinstance(v, Path):
            v = str(v)
        cfg[f] = v
    CONFIG_FILE.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n")
    print(f"配置已保存到 {CONFIG_FILE}")


def parse_hosts(raw):
    hosts = [
        str(ipaddress.IPv4Address(x)) for x in re.split(r"[,，\s]+", raw.strip()) if x
    ]
    if not hosts or len(set(hosts)) != len(hosts):
        raise ValueError("节点列表不能为空或重复")
    return hosts


def hostfile(hosts, ppn):
    return "".join(f"{ip}:{ppn}\n" for ip in hosts)


def verify_ranks(log, hosts, ppn):
    total = len(hosts) * ppn
    ranks = re.findall(r"RANK (\d+) SIZE (\d+) NODE ([0-9.]+) SUM (\d+)", log)
    expected = {
        (
            str(i),
            str(total),
            hosts[i // ppn],
            str(total * (total - 1) // 2),
        )
        for i in range(total)
    }
    if len(ranks) != total or set(ranks) != expected:
        raise RuntimeError("MPI rank 分配或求和错误，参见 mpi-check 日志")


def options():
    p = argparse.ArgumentParser(
        description="多机 HCCL 测试。仅使用可信镜像，容器将以 privileged + host 网络启动。"
    )
    p.add_argument("--hosts", help="按 rank 顺序排列的 IPv4，逗号分隔")
    p.add_argument("--image", help="各节点 nerdctl 默认命名空间中的镜像")
    images = p.add_mutually_exclusive_group()
    images.add_argument("--image-tar", help="缺少镜像时从每台宿主机的同名绝对路径导入")
    images.add_argument("--pull", action="store_true", help="缺少镜像时从仓库拉取")
    p.add_argument("--name", default="hccl-bench")
    p.add_argument("--port", type=int, default=22332, help="容器间 SSH 端口")
    p.add_argument("--ssh-port", type=int, default=22, help="宿主机 SSH 端口")
    p.add_argument("--ssh-config", help="传给 ssh -F 的配置文件")
    p.add_argument("--identity", help="登录宿主机的 SSH 私钥路径")
    p.add_argument(
        "--password", action="store_true", help="交互读取所有宿主机共用的 root 密码"
    )
    p.add_argument(
        "--accept-new", action="store_true", help="首次连接时接受并记录新宿主机公钥"
    )
    p.add_argument("--runtime", default=RUNTIME)
    p.add_argument("--interface", default="bond1")
    p.add_argument("--ppn", type=int, default=16, help="每节点 NPU 数，从 0 连续编号")
    p.add_argument(
        "--mpi-dir",
        default="/usr/local/mpich-3.2.1",
        help="第一台宿主机的 MPICH 安装目录",
    )
    p.add_argument("--local-mpi", type=Path, help="改用控制机上的 MPICH 安装目录")
    p.add_argument(
        "--skip-hrn", action="store_true", help="跳过 HRN5 检查，适用于其他网卡"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="离线显示 hostfile 和实际命令"
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--command", help="完整的 mpirun 命令，用单引号包围")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--output", type=Path, default=Path("runs"))
    a = p.parse_args()
    cfg = load_config()
    use_config = False
    if cfg:
        resp = input(
            f"检测到配置文件 {CONFIG_FILE}，是否使用其中的配置？(Y/n) > "
        ).strip().lower()
        use_config = resp in ("", "y", "yes")
    explicit = explicit_cli_args()
    if a.hosts:
        pass
    elif use_config and "hosts" in cfg:
        a.hosts = (
            ",".join(cfg["hosts"]) if isinstance(cfg["hosts"], list) else cfg["hosts"]
        )
    else:
        a.hosts = input("集群 IP（逗号分隔，首个为主节点）> ")
    a.hosts = parse_hosts(a.hosts)
    if a.image:
        pass
    elif use_config and "image" in cfg:
        a.image = cfg["image"]
    else:
        a.image = input("镜像名称和标签 > ")
    a.image = a.image.strip()
    if use_config:
        for field in CONFIG_FIELDS:
            if field in ("hosts", "image"):
                continue
            if field in explicit or field not in cfg:
                continue
            val = cfg[field]
            if val is None or val == "":
                continue
            if field in ("port", "ssh_port", "ppn"):
                val = int(val)
            elif field == "local_mpi":
                val = Path(val)
            elif field in ("pull", "skip_hrn") and isinstance(val, str):
                val = val.lower() in ("true", "1", "yes")
            setattr(a, field, val)
    for field, pat in [
        ("image", r"[A-Za-z0-9][A-Za-z0-9_./:@-]*"),
        ("name", r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"),
        ("interface", r"[a-zA-Z0-9][a-zA-Z0-9_.:-]*"),
    ]:
        if not re.fullmatch(pat, getattr(a, field)):
            p.error("参数无效 " + field)
    if not (
        1 <= a.ppn <= 128
        and 1024 <= a.port <= 65535
        and 1 <= a.ssh_port <= 65535
        and a.timeout > 0
    ):
        p.error("请检查卡数、端口和超时参数")
    if a.prepare_only and a.command:
        p.error("仅准备模式无法同时指定打流命令")
    if a.image_tar and not os.path.isabs(a.image_tar):
        p.error("请指定宿主机的绝对路径")
    if a.port == a.ssh_port:
        p.error("容器 SSH 和宿主机 SSH 需要不同端口")
    a._use_config = use_config
    a.total = len(a.hosts) * a.ppn
    return a


class Cluster:
    def __init__(self, args, tmp):
        self.a = args
        self.out = args.output.resolve() / datetime.datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        self.out.mkdir(parents=True, mode=0o700)
        self.ssh = [
            "ssh",
            "-T",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "StrictHostKeyChecking=" + ("accept-new" if args.accept_new else "yes"),
            "-p",
            str(args.ssh_port),
        ]
        if args.ssh_config:
            self.ssh += ["-F", args.ssh_config]
        if args.identity:
            self.ssh += ["-i", args.identity]
        self.env = os.environ.copy()
        if args.password:
            helper = Path(tmp) / "askpass"
            helper.write_text('#!/bin/sh\nprintf "%s\\n" "$HCCL_SSH_PASS"\n')
            helper.chmod(0o700)
            self.env.update(
                SSH_ASKPASS=str(helper),
                SSH_ASKPASS_REQUIRE="force",
                DISPLAY=":0",
                HCCL_SSH_PASS=getpass.getpass("宿主机 root 密码 > "),
            )
            self.ssh += ["-o", "NumberOfPasswordPrompts=1"]
        else:
            self.ssh += ["-o", "BatchMode=yes"]
        self.ctl = ["nerdctl", "-n", "default", "exec", "-i", args.name]
        self.fingerprint = hashlib.sha256(
            repr(
                (
                    args.hosts,
                    args.image,
                    args.port,
                    args.ppn,
                    args.interface,
                    args.runtime,
                    args.mpi_dir,
                )
            ).encode()
        ).hexdigest()
        print(
            f"主节点 {args.hosts[0]}，{len(args.hosts)} × {args.ppn} = {args.total}P，日志 {self.out}",
            flush=True,
        )

    def call(self, ip, phase, cmd, data=None, timeout=120):
        ssh = self.ssh + ["root@" + ip, shlex.join(list(map(str, cmd)))]
        log = self.out / f"{ip}.{phase}.log"
        done = threading.Event()

        def follow():
            with log.open(errors="replace") as f:
                while not done.wait(0.5):
                    for line in f:
                        if "libibverbs: Warning:" not in line:
                            print(line, end="", flush=True)
                for line in f:
                    if "libibverbs: Warning:" not in line:
                        print(line, end="", flush=True)

        with log.open("wb") as handle:
            worker = threading.Thread(target=follow) if phase == "run" else None
            if worker:
                worker.start()
            try:
                result = subprocess.run(
                    ssh,
                    input=data,
                    check=False,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env=self.env,
                    timeout=timeout,
                )
            finally:
                done.set()
                if worker:
                    worker.join()
        output = log.read_text(errors="replace")
        if result.returncode:
            raise RuntimeError(
                f"{phase} {ip} 退出码 {result.returncode}\n{output[-1000:]}"
            )
        return output

    def script(self, ip, step, *args, host=False, **kw):
        cmd = ([] if host else self.ctl) + ["bash", "-s", "--", *args]
        return self.call(ip, step, cmd, (SCRIPTS / (step + ".sh")).read_bytes(), **kw)

    def all(self, title, fn):
        print(f"→ {title}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(min(16, len(self.a.hosts))) as pool:
            jobs = {ip: pool.submit(fn, ip) for ip in self.a.hosts}
            results, errors = {}, []
            for ip, job in jobs.items():
                try:
                    results[ip] = job.result()
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                    subprocess.SubprocessError,
                ) as e:
                    errors.append(f"{ip} {e}")
            if errors:
                raise RuntimeError("\n".join(errors))
        return results

    def prepare(self):
        a = self.a
        if a.image_tar or a.pull:
            self.all(
                "检查并补齐镜像",
                lambda ip: self.script(
                    ip,
                    "image",
                    a.image,
                    "pull" if a.pull else "load",
                    a.image_tar or "",
                    host=True,
                    timeout=1800,
                ),
            )

        def host(ip, task):
            return self.script(
                ip,
                "host",
                task,
                a.name,
                a.image,
                ip,
                a.port,
                a.interface,
                a.ppn,
                self.fingerprint,
                a.runtime,
                host=True,
            )

        info = self.all("检查镜像、网络、设备和端口", lambda ip: host(ip, "check"))
        ids = {re.search(r"^IMAGE (\S+)", v, re.MULTILINE)[1] for v in info.values()}
        if len(ids) != 1:
            raise RuntimeError("各节点镜像 ID 不一致")
        plan = {
            "hosts": a.hosts,
            "image": a.image,
            "image_id": next(iter(ids)),
            "name": a.name,
            "port": a.port,
            "interface": a.interface,
            "ppn": a.ppn,
            "total": a.total,
        }
        (self.out / "cluster.json").write_text(json.dumps(plan, indent=2) + "\n")
        (self.out / "hostfile").write_text(hostfile(a.hosts, a.ppn))
        self.all("创建或复用专用容器", lambda ip: host(ip, "create"))
        info = self.all("生成容器独立密钥", lambda ip: self.script(ip, "init", ip))
        peers = []
        for ip, output in info.items():
            keys = dict(
                re.findall(
                    r"^KEY (client|server) ssh-ed25519 (\S+)", output, re.MULTILINE
                )
            )
            peers.extend([ip, keys["client"], keys["server"], a.ppn])
        self.all(
            "分发公钥并启动 sshd",
            lambda ip: self.script(ip, "mesh", ip, a.port, *peers),
        )
        self.all(
            "验证全部免密连接",
            lambda ip: self.script(ip, "verify-ssh", timeout=20 + len(info) * 10),
        )
        print(f"SSH {len(info) ** 2}/{len(info) ** 2} 通过", flush=True)

    def mpich(self):
        a = self.a
        print("→ 读取统一的 MPICH 安装目录", flush=True)
        if a.local_mpi:
            cmd = ["tar", "-czf", "-", "-C", str(a.local_mpi), "."]
        else:
            cmd = self.ssh + [
                "root@" + a.hosts[0],
                shlex.join(["tar", "-czf", "-", "-C", a.mpi_dir, "."]),
            ]
        archive = subprocess.check_output(cmd, env=self.env, timeout=120)
        digest = hashlib.sha256(archive).hexdigest()

        def send(ip):
            install = (SCRIPTS / "install-mpi.sh").read_text()
            return self.call(
                ip,
                "install-mpi",
                self.ctl + ["bash", "-c", install, "install", digest],
                archive,
            )

        self.all("分发并校验 MPICH " + digest[:12], send)
        built = self.all(
            "编译 hccl_test 并检查依赖",
            lambda ip: self.script(ip, "build", a.interface, a.ppn, timeout=360),
        )
        sets = [
            set(re.search(r"^BINARIES (.*)$", out, re.MULTILINE)[1].split())
            for out in built.values()
        ]
        self.binaries = set.intersection(*sets)
        if not a.skip_hrn:
            info = self.all(
                "检查 HRN5 的实际读写和打开权限", lambda ip: self.script(ip, "rdma")
            )
            for ip, report in info.items():
                print(ip, re.search(r"^HRN5 .* OK$", report, re.MULTILINE)[0])
        print("→ 验证 MPI rank 分配和跨节点求和", flush=True)
        log = self.script(a.hosts[0], "mpi-check", a.total, timeout=150)
        verify_ranks(log, a.hosts, a.ppn)
        print(
            f"MPI {a.total}/{a.total} 通过，已准备 {len(self.binaries)} 个测试程序",
            flush=True,
        )

    def run(self, command, expected):
        a = self.a
        if command[5].split("/")[-1] not in self.binaries:
            raise ValueError("该测试程序未在所有节点编译成功")
        states = self.all(
            "检查 NPU 占用", lambda ip: self.script(ip, "idle", a.ppn, host=True)
        )
        for ip, state in states.items():
            if "UTIL " in state:
                print(f"注意 {ip} 无进程但存在非零利用率 {state.strip()}", flush=True)
        print("→", shlex.join(command), flush=True)
        (self.out / "command.txt").write_text(shlex.join(command) + "\n")
        log = self.script(
            a.hosts[0],
            "run",
            a.timeout,
            self.out.name,
            *command,
            timeout=a.timeout + 60,
        )
        clean = "\n".join(
            x for x in log.splitlines() if "libibverbs: Warning: couldn" not in x
        )
        (self.out / "benchmark.log").write_text(clean + "\n")
        if "libibverbs: Warning:" in log:
            print("驱动加载告警已保存在原始 run.log，请按需检查。")
        rows = check_output(clean, expected, self.out / "results.csv")
        print(f"通过 {len(rows)} 档，结果保存在 {self.out}/results.csv")


def main():
    a = options()
    if not a.prepare_only:
        example = f"mpirun -f hostfile -n {a.total} ./bin/alltoall_test -b 2k -e 2g -f 2 -d fp32 -p {a.ppn}"
        raw = (
            a.command
            or (
                example
                if a.dry_run
                else input(f"打流命令 [回车使用 {example}] > ").strip()
            )
            or example
        )
        a.command = raw
        command, expected = parse_command(raw, a.total, a.ppn)
    if not getattr(a, "_use_config", False):
        resp = input(
            "是否将当前配置保存到配置文件以便下次使用？(y/N) > "
        ).strip().lower()
        if resp in ("y", "yes"):
            save_config(a)
    if a.dry_run:
        print(f"主节点 {a.hosts[0]}，{len(a.hosts)} × {a.ppn} = {a.total}P")
        print(f"{a.image} / {a.name} / {a.interface} / SSH {a.port}")
        print("hostfile")
        print(hostfile(a.hosts, a.ppn), end="")
        if not a.prepare_only:
            print(shlex.join(command))
        return
    with tempfile.TemporaryDirectory(prefix="hccl-") as tmp:
        cluster = Cluster(a, tmp)
        cluster.prepare()
        cluster.mpich()
        print(
            f"手动运行可在 {a.hosts[0]} 执行 nerdctl -n default exec -it {a.name} bash"
        )
        print("进入容器后执行 source /opt/hccl-cluster/env.sh", flush=True)
        if not a.prepare_only:
            cluster.run(command, expected)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        RuntimeError,
        ValueError,
        EOFError,
        subprocess.SubprocessError,
    ) as e:
        sys.exit(f"失败 {e}")
