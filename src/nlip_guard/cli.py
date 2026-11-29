"""Command line: inspect NLIP messages from files or stdin.

    nlip-guard scan message.json [--origin agent] [--policy policy.yaml] [--rules-only]
    cat message.json | nlip-guard scan -
    nlip-guard verify-audit logs/audit.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from .audit import verify_chain
from .guard import PromptInjectionGuard
from .policy import Policy
from .types import Context, Origin


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nlip-guard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="inspect one or more NLIP messages (JSON files, '-' for stdin)")
    s.add_argument("files", nargs="+")
    s.add_argument("--policy", default=None)
    s.add_argument("--origin", default="user_client", choices=[o.value for o in Origin])
    s.add_argument("--rules-only", action="store_true", help="do not load the ML classifier")
    s.add_argument("--show-message", action="store_true", help="print the forwarded (sanitized) message")
    v = sub.add_parser("verify-audit", help="check the hash chain of an audit log")
    v.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "verify-audit":
        ok, n = verify_chain(a.path)
        print(f"{'OK' if ok else 'BROKEN'}: {n} records checked")
        return 0 if ok else 1
    over = {"audit": {"enabled": False}}
    if a.rules_only:
        over["detectors"] = {"classifier": {"enabled": False}}
    guard = PromptInjectionGuard(Policy.load(a.policy, over))
    rc = 0
    for f in a.files:
        raw = sys.stdin.read() if f == "-" else open(f, encoding="utf-8").read()
        d = guard.inspect(raw, Context(origin=Origin(a.origin)))
        out = {"file": f, **d.report()}
        if a.show_message:
            out["message"] = d.message
        print(json.dumps(out, indent=2, ensure_ascii=False))
        rc = max(rc, 2 if d.rejected else (1 if d.flagged else 0))
    return rc


if __name__ == "__main__":
    sys.exit(main())
