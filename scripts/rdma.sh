#!/bin/bash
set -eo pipefail
source /opt/hccl-cluster/env.sh
python3 -B - <<'PY'
import ctypes as c
from pathlib import Path
import os
expected=set()
for path in Path('/sys/class/infiniband_verbs').glob('uverbs*'):
    name = (path/'ibdev').read_text().strip()
    if name.startswith('hrn5'):
        dev='/dev/infiniband/'+path.name
        fd=os.open(dev,os.O_RDWR|os.O_CLOEXEC)
        os.close(fd)
        expected.add(name)
if not expected:
    raise SystemExit('未找到 HRN5 设备。其他网卡环境请检查驱动后使用 --skip-hrn')
lib=c.CDLL('libibverbs.so.1',use_errno=True)
lib.ibv_get_device_list.restype=c.POINTER(c.c_void_p)
lib.ibv_get_device_name.restype=c.c_char_p
lib.ibv_open_device.restype=c.c_void_p
n=c.c_int()
devs=lib.ibv_get_device_list(c.byref(n))
if not devs:
    raise SystemExit('无法枚举 RDMA 设备')
opened=set()
for i in range(n.value):
    dev=c.c_void_p(devs[i])
    name=lib.ibv_get_device_name(dev).decode()
    if name in expected:
        ctx=lib.ibv_open_device(dev)
        if ctx:
            opened.add(name)
            lib.ibv_close_device(c.c_void_p(ctx))
lib.ibv_free_device_list(devs)
if expected != opened:
    raise SystemExit('无法打开 HRN5 设备 '+str(sorted(expected-opened)))
print('HRN5',len(opened),'OK')
PY
