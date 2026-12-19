"""Scalar-only fallback for the offline training host (TensorBoard Event + TFRecord)."""
import distutils.version  # torch 1.10
import os
from pathlib import Path
import struct
import time

def varint(n):
    b=bytearray()
    while n>=128:
        b.append((n&127)|128)
        n>>=7
    b.append(n)
    return bytes(b)

def field(key,data):
    return bytes([key])+varint(len(data))+data

def polynomial(n):
    for _ in range(8):
        n=(n>>1)^(0x82f63b78 if n&1 else 0)
    return n

TABLE=[polynomial(i) for i in range(256)]

def checksum(b):
    crc=0xffffffff
    for v in b:
        crc=TABLE[(crc^v)&255]^(crc>>8)
    crc^=0xffffffff
    return struct.pack('<I',(((crc>>15)|(crc<<17))+0xa282ead8)&0xffffffff)

class ScalarWriter:
    def __init__(self,log_dir,flush_secs=5,**kw):
        if kw.get('purge_step') is not None:
            raise RuntimeError('Install tensorboard to purge previous events')
        root=Path(log_dir)
        root.mkdir(parents=True,exist_ok=True)
        self.out=(root/('events.out.tfevents.%d.course.%d'%(time.time(),os.getpid()))).open('xb')
        self.interval=flush_secs
        self.flush()
        self.emit(0,field(26,b'brain.Event:2'))

    def emit(self,step,data):
        event=struct.pack('<BdB',9,time.time(),16)+varint(int(step))+data
        size=struct.pack('<Q',len(event))
        self.out.write(size+checksum(size)+event+checksum(event))
        if time.monotonic()-self.last>=self.interval:
            self.flush()

    def add_scalar(self,tag,value,step):
        self.emit(step,field(42,field(10,field(10,tag.encode())+struct.pack('<Bf',21,value))))

    def flush(self):
        self.out.flush()
        self.last=time.monotonic()

    def close(self):
        self.out.close()

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter=ScalarWriter
