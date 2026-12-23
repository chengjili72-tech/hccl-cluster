import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench
import hccl

COMMAND = "mpirun -f hostfile -n 64 ./bin/alltoall_test -b 2k -e 2g -f 2 -d fp32 -p 16"


class ClusterTests(unittest.TestCase):
    def test_plan_and_rank_layout(self):
        for n in (2, 4, 6, 8):
            with self.subTest(nodes=n):
                hosts = [f"192.0.2.{n - i}" for i in range(n)]
                total = n * 16
                out = io.StringIO()
                args = [
                    "hccl.py",
                    "--dry-run",
                    "--password",
                    "--hosts",
                    "，".join(hosts),
                    "--image",
                    "test:v1",
                ]
                with (
                    patch.object(sys, "argv", args),
                    patch.object(hccl, "Cluster", side_effect=AssertionError),
                    redirect_stdout(out),
                ):
                    hccl.main()
                lines = out.getvalue().splitlines()
                self.assertEqual(lines[3:-1], [ip + ":16" for ip in hosts])
                self.assertEqual(lines[-1], COMMAND.replace("-n 64", f"-n {total}"))
                ranks = [
                    f"RANK {i} SIZE {total} NODE {hosts[i // 16]} SUM {sum(range(total))}"
                    for i in reversed(range(total))
                ]
                hccl.verify_ranks("\n".join(ranks), hosts, 16)
                for bad in (
                    ranks[1:],
                    ranks + ranks[:1],
                    [ranks[0].replace(hosts[-1], hosts[0])] + ranks[1:],
                    [ranks[0] + "0"] + ranks[1:],
                ):
                    with self.assertRaises(RuntimeError):
                        hccl.verify_ranks("\n".join(bad), hosts, 16)

    def test_bad_hosts(self):
        for raw in ("", "192.0.2.3 192.0.2.3", "192.0.2.257", "host; exit"):
            with self.assertRaises(ValueError):
                hccl.parse_hosts(raw)

    def test_command(self):
        self.assertEqual(bench.parse_command(COMMAND, 64, 16)[1], 21)
        self.assertEqual(
            bench.parse_command(
                COMMAND.replace("alltoall", "all_reduce") + " -o sum", 64, 16
            )[1],
            21,
        )
        self.assertEqual(
            bench.parse_command(
                COMMAND.replace("-e 2g", "-e 2k") + " -a aicpu_ts", 64, 16
            )[1],
            1,
        )
        for raw in (
            COMMAND + "; id",
            COMMAND + " -a $(id)",
            COMMAND + " -p 16",
            COMMAND.replace("64", "32"),
            COMMAND.replace("-p 16", "-p 8"),
            COMMAND.replace("bin/", "bin/../"),
            COMMAND.replace("-f 2", "-f 1"),
        ):
            with self.assertRaises(ValueError):
                bench.parse_command(raw, 64, 16)

    def test_validate_log(self):
        data = "2048 | 1.1 | 0.2 | success\n4096 | 2 | 0.3 | success\n"
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "results.csv"
            for bad in (
                "",
                data.splitlines()[0],
                data.replace("success", "fail"),
                data.replace("4096", "2048"),
                data.replace("0.2", "nan"),
                data + "MPI_ABORT",
                data + "[ERROR]",
            ):
                with self.assertRaises(ValueError):
                    bench.check_output(bad, 2, csv)
                self.assertFalse(csv.exists())
            self.assertEqual(len(bench.check_output(data, 2, csv)), 2)
            self.assertEqual(len(csv.read_text().splitlines()), 3)

    def test_idle_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "npu-smi"
            for state, healthy, expected in [
                ("No running processes found in NPU 0", "OK", 0),
                ("busy", "OK", 1),
                ("No running processes found in NPU 0", "Alarm", 1),
            ]:
                binary.write_text(
                    f"#!/bin/sh\necho '| 0 | Ascend950DT | {healthy} |'\necho '| {state} |'\n"
                )
                binary.chmod(0o700)
                result = subprocess.run(
                    ["bash", hccl.SCRIPTS / "idle.sh", "1"],
                    env={"PATH": directory + ":/usr/bin:/bin"},
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, expected)
