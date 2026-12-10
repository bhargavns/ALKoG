"""Run an experiment's conditions and seeds one after another (one process, one GPU job at a time).

    python -m foraging.pick.run E1 --seeds 0 1 2                     every condition of E1
    python -m foraging.pick.run E2 --base category --only coin       one condition, on top of E1's winner
    python -m foraging.pick.run E0 --list                            show the conditions and their settings

Runs go to <root>/<experiment>/<condition>_s<seed>/.  A run that has finished (file `done`) is skipped, so the
command can be repeated after an interruption.  Afterwards it prints the report (report.py).
"""
from dataclasses import asdict
from pathlib import Path
import argparse, json, time
from .experiments import EXPERIMENTS, make
from .train import run

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('experiment'); p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--only', nargs='+', default=None, help='conditions to run (default: all)')
    p.add_argument('--base', default='none', choices=['none', 'category', 'minimal', 'both'], help="E2-E5: the pressure that won E1")
    p.add_argument('--updates', type=int, default=None, help='override the number of updates')
    p.add_argument('--root', default='results/pick'); p.add_argument('--device', default='cuda')
    p.add_argument('--tag', default='', help='suffix for the experiment folder (e.g. a second attempt)')
    p.add_argument('--list', action='store_true')
    p.add_argument('--no-battery-think', action='store_true', help='do not measure the thinking speaker in the battery')
    a = p.parse_args()
    conds = a.only or list(EXPERIMENTS[a.experiment])
    over = dict(updates=a.updates) if a.updates else {}
    if a.no_battery_think: over['battery_think'] = False
    over = over or None
    if a.list:
        for c in conds: print(c, json.dumps(asdict(make(a.experiment, c, 0, a.base, over))))
        raise SystemExit
    root = Path(a.root) / (a.experiment + a.tag)
    for c in conds:
        for s in a.seeds:
            out = root / f'{c}_s{s}'
            if (out / 'done').exists(): print(f'skip {out} (done)', flush=True); continue
            cfg = make(a.experiment, c, s, a.base, over)
            print(f'=== {out}  ({time.strftime("%H:%M:%S")})', flush=True)
            run(out, cfg, a.device)
    from .report import report
    report(root)
