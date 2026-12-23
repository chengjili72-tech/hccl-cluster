"""Parse a single benchmark invocation and check all of its result rows."""

import csv
import math
import re
import shlex


def size(raw):
    m = re.fullmatch(r"([0-9]+)([kmgt]?)", raw.lower())
    if not m or int(m[1]) < 1:
        raise ValueError(f"无效消息大小 {raw}")
    return int(m[1]) * 1024 ** (" kmgt".index(m[2]) if m[2] else 0)


def parse_command(raw, total, ppn):
    args = shlex.split(raw)
    if len(args) < 6 or args[0] not in ("mpirun", "mpiexec"):
        raise ValueError("命令必须以 mpirun 或 mpiexec 开头")
    mpi = dict(zip(args[1:5:2], args[2:5:2]))
    if mpi.get("-f") not in ("hostfile", "./hostfile") or mpi.get(
        "-n", mpi.get("-np")
    ) != str(total):
        raise ValueError(f"MPI 参数应为 -f hostfile -n {total}")
    if not re.fullmatch(r"\./bin/[a-z0-9_]+_test", args[5]):
        raise ValueError("只接受 ./bin/ 下的 HCCL 测试程序")
    if len(args[6:]) % 2:
        raise ValueError("测试参数需按 -选项 值 成对填写")
    opts = {}
    for key, value in zip(args[6::2], args[7::2]):
        if (
            not re.fullmatch(r"-[A-Za-z]", key)
            or key in opts
            or not re.fullmatch(r"[a-zA-Z0-9_.,:+-]+", value)
            or value.startswith("-")
        ):
            raise ValueError(f"不支持或重复的参数 {key} {value}")
        opts[key] = value
    if opts.get("-p") != str(ppn):
        raise ValueError(f"请指定每机进程数 -p {ppn}")
    if not {"-b", "-e"} <= opts.keys():
        raise ValueError("请用 -b 和 -e 指定消息范围")
    start, end = size(opts["-b"]), size(opts["-e"])
    if end < start:
        raise ValueError("结束值不能小于起始值")
    expected = None
    if "-f" in opts:
        factor = float(opts["-f"])
        if not math.isfinite(factor) or factor <= 1:
            raise ValueError("步长倍数 -f 必须大于 1")
    if start == end:
        expected = 1
    elif "-f" in opts:
        expected = 0
        while start <= end:
            if not math.isfinite(start * factor):
                raise ValueError("消息范围或步长过大")
            new = int(start * factor)
            expected += 1
            if new <= start or expected > 10000:
                raise ValueError("步长太小")
            start = new
    return args, expected


def check_output(text, expected, dest):
    rows = []
    for line in text.splitlines():
        fields = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(fields) < 2 or not fields[0].isdigit():
            continue
        if len(fields) != 4 or fields[-1].lower() != "success":
            raise ValueError(f"结果未通过校验 {line}")
        if not all(math.isfinite(float(v)) and float(v) >= 0 for v in fields[1:3]):
            raise ValueError(f"耗时或带宽异常 {line}")
        if int(fields[0]) <= 0 or (rows and int(fields[0]) <= int(rows[-1][0])):
            raise ValueError(f"数据量为零、重复或乱序 {line}")
        rows.append(fields)
    if not rows or (expected is not None and len(rows) != expected):
        raise ValueError(
            f"结果不完整，实际 {len(rows)} 档，预期 {expected or '至少 1'} 档"
        )
    if re.search(
        r"hcclRet\s*->\s*[1-9]|\[ERROR\]|execute failed|BAD TERMINATION|MPI_ABORT",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("日志有通信或 MPI 错误")
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["data_size_bytes", "avg_us", "alg_bandwidth_GB_s", "check_result"]
        )
        writer.writerows(rows)
    return rows
