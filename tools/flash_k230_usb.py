#!/data/data/com.termux/files/usr/bin/python3
"""
USB-C OTG Flasher for Yahboom CanMV-K230 (over Termux USB-CDC Raw REPL).

Deploys the complete MaixCAM 2 Clone onto the connected K230's `/sdcard`:
  - `/sdcard/maix/__init__.py`         (Full MaixPy v4 API backed by 6 TOPS KPU + AI2D)
  - `/sdcard/scripts/maixcam2_os.py`   (640x480 16-app MaixCAM 2 Touch OS + Web IDE)
  - `/sdcard/main.py`                  (Auto-boot launcher into MaixCAM 2 OS)
  - `/sdcard/models/*.mud`             (All 16 MaixCAM 2 model manifests)
  - `/sdcard/app/k230_maixcam2`        (Optional compiled RV64GC+RVV1.0 native ELF if present)

Usage in Termux:
  DEV=$(termux-usb -l | tr -d '[]"\n ')
  termux-usb -r -E -e "python3 tools/flash_k230_usb.py" "$DEV"
"""
import argparse
import array
import base64
import fcntl
import hashlib
import os
import struct
import sys
import time
from pathlib import Path

USBDEVFS_CONTROL        = 0xC0185500
USBDEVFS_BULK           = 0xC0185502
USBDEVFS_CLAIMINTERFACE = 0x8004550F
USBDEVFS_IOCTL          = 0xC0105512
USBDEVFS_DISCONNECT     = 0x00005516


class K230UsbCdc:
    def __init__(self, fd: int):
        self.fd = fd
        for ifno in (0, 1):
            try: fcntl.ioctl(self.fd, USBDEVFS_IOCTL, struct.pack("<iiQ", ifno, USBDEVFS_DISCONNECT, 0))
            except OSError: pass
            try: fcntl.ioctl(self.fd, USBDEVFS_CLAIMINTERFACE, struct.pack("<I", ifno))
            except OSError: pass
        self._ctrl(0x21, 0x22, 0x0003, 0, b"")
        self._ctrl(0x21, 0x20, 0x0000, 0, struct.pack("<IBBB", 115200, 0, 0, 8))

    def _ctrl(self, rtype, req, val, idx, data):
        buf = array.array("B", data)
        addr = buf.buffer_info()[0] if len(buf) else 0
        pkt = struct.pack("<BBHHHI4xQ", rtype, req, val, idx, len(buf), 1000, addr)
        try: fcntl.ioctl(self.fd, USBDEVFS_CONTROL, pkt)
        except OSError: pass

    def write(self, data: bytes):
        mv = memoryview(data)
        off = 0
        while off < len(data):
            chunk = mv[off:off + 512].tobytes()
            buf = array.array("B", chunk)
            req = bytearray(struct.pack("<III4xQ", 0x01, len(chunk), 3000, buf.buffer_info()[0]))
            n = fcntl.ioctl(self.fd, USBDEVFS_BULK, req, True)
            if n <= 0:
                break
            off += n

    def read(self, timeout_ms: int = 180) -> bytes:
        buf = array.array("B", [0] * 1024)
        req = bytearray(struct.pack("<III4xQ", 0x81, 1024, timeout_ms, buf.buffer_info()[0]))
        try:
            n = fcntl.ioctl(self.fd, USBDEVFS_BULK, req, True)
            return buf[:n].tobytes() if n > 0 else b""
        except OSError:
            return b""

    def drain(self, wait_s: float = 0.25):
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self.read(80):
                deadline = time.monotonic() + 0.12

    def raw_exec(self, code: str, timeout: float = 12.0) -> str:
        self.write(code.encode("utf-8") + b"\x04")
        out = b""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            c = self.read(150)
            if c:
                out += c
                if b"\x04>" in out:
                    break
        return out.decode("utf-8", "replace")


def upload_file(cdc: K230UsbCdc, data: bytes, remote_path: str):
    local_sha = hashlib.sha256(data).hexdigest()
    chk = cdc.raw_exec(
        f"import hashlib\n"
        f"try:\n"
        f" h=hashlib.sha256()\n"
        f" with open({remote_path!r},'rb') as f:\n"
        f"  while True:\n"
        f"   b=f.read(4096)\n"
        f"   if not b: break\n"
        f"   h.update(b)\n"
        f" print('SHA:'+''.join('%02x'%x for x in h.digest()))\n"
        f"except Exception:\n"
        f" print('SHA:MISS')\n"
    )
    if f"SHA:{local_sha}" in chk:
        print(f"[SKIP] {remote_path} ({len(data)} B, up to date)")
        return

    parent = "/".join(remote_path.split("/")[:-1])
    if parent:
        cdc.raw_exec(f"import os\ntry: os.mkdir({parent!r})\nexcept OSError: pass\n")

    print(f"[FLASH] {remote_path} ({len(data)} bytes) ...", flush=True)
    cdc.raw_exec(f"import gc, ubinascii\n_f=open({remote_path!r},'wb')\n")
    chunk_sz = 2048
    total = len(data)
    last_pct = -10
    for i in range(0, total, chunk_sz):
        b64 = base64.b64encode(data[i:i + chunk_sz]).decode("ascii")
        res = cdc.raw_exec(f"_f.write(ubinascii.a2b_base64('{b64}'))\n")
        if "Traceback" in res or "Error" in res:
            raise RuntimeError(f"Write error at {remote_path} offset {i}: {res}")
        pct = (min(total, i + chunk_sz) * 100) // max(1, total)
        if total >= 65536 and pct >= last_pct + 20:
            last_pct = pct
            print(f"  ... {pct}% ({min(total, i + chunk_sz) // 1024} / {total // 1024} KB)", flush=True)
    cdc.raw_exec("_f.close(); del _f; gc.collect()\n")
    print(f"  -> OK ({len(data)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-elf", action="store_true", help="Also upload native RV64GC+RVV1.0 ELF to /sdcard/app/k230_maixcam2")
    ap.add_argument("--no-reboot", action="store_true")
    args = ap.parse_args()

    fd = int(os.environ.get("TERMUX_USB_FD", "0"))
    if fd <= 0:
        raise RuntimeError("Run via: termux-usb -r -E -e 'python3 tools/flash_k230_usb.py' /dev/bus/usb/...")

    cdc = K230UsbCdc(fd)
    for _ in range(4):
        cdc.write(b"\x03")
        time.sleep(0.12)
    cdc.drain(0.3)
    cdc.write(b"\x01")
    time.sleep(0.25)
    cdc.drain(0.25)

    root = Path(__file__).resolve().parent.parent

    # Backup existing main.py once
    cdc.raw_exec(
        "import os, gc\n"
        "fs = os.listdir('/sdcard')\n"
        "if 'main.py' in fs and 'main_prev_bak.py' not in fs:\n"
        " with open('/sdcard/main.py','rb') as r, open('/sdcard/main_prev_bak.py','wb') as w:\n"
        "  w.write(r.read())\n"
        "gc.collect()\n"
    )

    upload_file(cdc, (root / "canmv_scripts" / "maix_pkg.py").read_bytes(), "/sdcard/maix/__init__.py")
    upload_file(cdc, (root / "canmv_scripts" / "maixcam2_os.py").read_bytes(), "/sdcard/scripts/maixcam2_os.py")

    main_py = (
        "import sys\n"
        "if '/sdcard/scripts' not in sys.path: sys.path.insert(0, '/sdcard/scripts')\n"
        "if '/sdcard' not in sys.path: sys.path.insert(0, '/sdcard')\n"
        "import maixcam2_os\n"
        "maixcam2_os.main()\n"
    ).encode("utf-8")
    upload_file(cdc, main_py, "/sdcard/main.py")

    # Upload all 16 MaixCAM 2 .mud manifests
    models_dir = root / "models"
    if models_dir.is_dir():
        for mud in sorted(models_dir.glob("*.mud")):
            upload_file(cdc, mud.read_bytes(), f"/sdcard/models/{mud.name}")

    # Optional native compiled RV64GC+RVV1.0 ELF
    elf = root / "dist_firmware" / "k230_maixcam2"
    if args.with_elf and elf.is_file():
        upload_file(cdc, elf.read_bytes(), "/sdcard/app/k230_maixcam2")

    # On-device syntax & import verification
    ver = cdc.raw_exec(
        "import os, sys, gc\n"
        "for p in ('/sdcard/maix/__init__.py', '/sdcard/scripts/maixcam2_os.py', '/sdcard/main.py'):\n"
        " with open(p, 'r') as f: src = f.read()\n"
        " compile(src, p, 'exec')\n"
        " print('VERIFIED', p, os.stat(p)[6])\n"
        "if '/sdcard' not in sys.path: sys.path.insert(0, '/sdcard')\n"
        "import maix\n"
        "print('MAIX_IMPORT_OK', maix.sys.device_name())\n"
        "gc.collect()\n"
    )
    print(ver)
    if "Traceback" in ver or "SyntaxError" in ver or "MAIX_IMPORT_OK" not in ver:
        raise RuntimeError(f"On-device verification failed:\n{ver}")

    if not args.no_reboot:
        cdc.write(b"\x02\r\n")
        time.sleep(0.2)
        cdc.write(b"import machine; machine.reset()\r\n")
        print("[USB] Flash complete! Yahboom K230 rebooting into MaixCAM 2 OS!")


if __name__ == "__main__":
    main()
