"""Run with python -m tools.glm_kv.check_shared_records on two mounted hosts."""
import argparse
import hashlib
import json
import socket
from pathlib import Path

from hf3fs_fuse.glm_mount import hf3fs_root
from hf3fs_fuse.glm_records import Records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("writer", "reader"))
    parser.add_argument("mount", type=Path)
    parser.add_argument("trial", help="unique trial ID shared by the two clients")
    parser.add_argument("pages", type=Path, nargs="+", help="ordered reference page dumps")
    args = parser.parse_args()
    store = Records(hf3fs_root(args.mount), {"verifier": 1, "trial": args.trial})
    hostname = socket.gethostname()
    if args.role == "writer":
        store.put("writer", hostname.encode())
    writer = store.get("writer")
    if writer is None or (args.role == "reader" and writer.decode() == hostname):
        raise SystemExit("missing writer or reader is on writer host")
    for i, path in enumerate(args.pages):
        ref = path.read_bytes()
        if args.role == "writer":
            store.put(str(i), ref)
        value = store.get(str(i), len(ref))
        ok = ref == value
        print(json.dumps(dict(role=args.role, host=hostname, writer=writer.decode(),
                              fstype="fuse.hf3fs", page=i, size=len(ref), match=ok,
                              sha256=hashlib.sha256(ref).hexdigest())))
        if not ok:
            raise SystemExit(1)
    count = str(len(args.pages)).encode()
    if args.role == "writer":
        store.put("count", count)
    if store.get("count") != count:
        raise SystemExit("page count mismatch")


if __name__ == "__main__":
    main()
