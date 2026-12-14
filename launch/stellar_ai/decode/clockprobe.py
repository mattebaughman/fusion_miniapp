"""Measure inter-node realtime offsets by exchanging four timestamps within the Slurm allocation."""
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import sys
import time

PORT = 18476
REQ = struct.Struct('!8sQQ')
RESP = struct.Struct('!8sQQQQ16s')
MAGIC = b'fusionC2'

def serve(job):
    host = socket.gethostname().split('.')[0]
    address = socket.gethostbyname(host)
    controller = socket.gethostbyname((job/'controller.host').read_text().strip())
    ident = int(os.environ['SLURM_JOB_ID'])
    boot = bytes.fromhex(Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-',''))
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind((address,PORT))
        s.settimeout(0.5)
        while not (job/'stop-fleet').exists():
            try:
                data, src = s.recvfrom(128)
            except socket.timeout:
                continue
            t2 = time.time_ns()
            if src[0] != controller or len(data) != REQ.size:
                continue
            magic, jobid, nonce = REQ.unpack(data)
            if magic == MAGIC and jobid == ident:
                s.sendto(RESP.pack(MAGIC, ident, nonce, t2, time.time_ns(), boot),src)

def sample(job,host):
    found=[]
    ident = int(os.environ['SLURM_JOB_ID'])
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.settimeout(.18)
        s.connect((host,PORT))
        for _ in range(6):
            nonce=secrets.randbits(64)
            t1=time.time_ns()
            m1=time.monotonic_ns()
            s.send(REQ.pack(MAGIC,ident,nonce))
            try:
                data=s.recv(128)
            except (socket.timeout,ConnectionError):
                continue
            t4=time.time_ns()
            if abs((time.monotonic_ns()-m1)-(t4-t1))>100_000 or len(data)!=RESP.size:
                continue
            magic,j,n,t2,t3,boot=RESP.unpack(data)
            if (magic,j,n)!=(MAGIC,ident,nonce) or t3<t2 or t4<t1:
                continue
            lo=t3-t4
            hi=t2-t1
            if lo>hi:
                continue
            found.append(dict(epoch_ns=(t1+t4)//2,host_epoch_ns=(t2+t3)//2,offset_lo_ns=lo,
                   offset_hi_ns=hi,rtt_ns=t4-t1,boot_id=boot.hex(),t1=t1,t2=t2,t3=t3,t4=t4))
    if found:
        best=min(found,key=lambda r:r['offset_hi_ns']-r['offset_lo_ns'])
        with (job/'clocks'/f'{host}.jsonl').open('a') as f:
            print(json.dumps(dict(**best,valid_exchanges=len(found))),file=f)
def watch(job,hosts):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        while not (job/'stop-fleet').exists():
            tick=time.monotonic()
            futures=[pool.submit(sample,job,h) for h in hosts]
            for f in futures:
                try: f.result()
                except OSError: pass
            time.sleep(max(.1,1-(time.monotonic()-tick)))
if __name__=='__main__':
    if sys.argv[1] == "--watch":
        watch(Path(sys.argv[2]), sys.argv[3:])
    else:
        serve(Path(sys.argv[1]))
