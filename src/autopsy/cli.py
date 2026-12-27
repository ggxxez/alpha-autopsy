"""autopsy data | study | posthoc | enginecheck | dashboard"""
from __future__ import annotations

import argparse
import json

from . import config as cfg


def main() -> None:
    ap = argparse.ArgumentParser(prog="autopsy", description=__doc__)
    ap.add_argument("command", choices=["data", "study", "posthoc", "enginecheck", "dashboard"])
    cmd = ap.parse_args().command
    from .study import ROOT, run

    panel = ROOT / "data/panel.npz"
    if cmd == "data":
        from .data import download

        print(json.dumps(download(panel, cfg.OOS_END), indent=2))
    elif cmd == "study":
        res = run(panel)
        for s in res["waterfall"]:
            print(f"{s['sharpe']:+6.2f}  {s['step']:<30} {s['trial']}")
        for c in res["checks"]:
            print(f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']:<34} {c['value']:.3f}  (needs {c['rule']})")
        print("VERDICT:", "SURVIVED" if res["survived"] else "DEAD", f"({res['seconds']}s)")
    elif cmd == "posthoc":
        from . import posthoc

        print(json.dumps(posthoc.run(panel), indent=1))
    elif cmd == "enginecheck":
        from . import enginecheck

        print(json.dumps(enginecheck.run(panel), indent=1))
    else:
        from .dashboard import build

        print(build())


if __name__ == "__main__":
    main()
