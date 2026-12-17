#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
summarize_comparison.py: tabla de tiempos y de posteriores, red vs CLASS.

  python scripts/summarize_comparison.py                       # últimas vN de outputs/comparison/{nn,class}
  python scripts/summarize_comparison.py --nn v1 --class v2

Escribe outputs/comparison/summary_<nn>_<class>.md y .json e imprime la tabla.
"""
import re
import json
import argparse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'outputs' / 'comparison'
RUNS = ['lcdm', 'hs_k0.06', 'hs_k0.12', 'hs_k0.2']
PARS = ['Om', 'h', 'log10b', 'lnAs', 'sigma8']


def latest(ic):
    vs = [p for p in (ROOT / ic).glob('v*') if re.fullmatch(r'v\d+', p.name)]
    if not vs:
        raise SystemExit(f'No hay corridas en {ROOT / ic}')
    return max(vs, key=lambda p: int(p.name[1:]))


def load(run_dir):
    t = json.loads((run_dir / 'timing.json').read_text())
    st = json.loads((run_dir / 'status.json').read_text())
    out = {}
    for r in RUNS:
        segs = t['runs'].get(r, [])
        if not segs:
            continue
        d = {'steps': segs[-1]['steps_to'], 'converged': st.get(r, {}).get('converged', False),
             'wall_h': sum(s['wall_s'] for s in segs) / 3600,
             'cpu_h': sum(s['cpu_s_workers'] + s['cpu_s_main'] for s in segs) / 3600,
             'evals': sum(s['n_logpost_evals'] for s in segs),
             'eval_ms': segs[0]['eval_1proc_median_s'] * 1e3, 'ncores': segs[-1]['ncores'],
             'host': segs[0]['machine'].get('hostname'), 'cpu': segs[0]['machine'].get('cpu_model'),
             'loadavg_start': segs[0]['machine'].get('loadavg_1_5_15', [None])[0]}
        d['s_per_step'] = d['wall_h'] * 3600 / max(1, d['steps'])
        f = run_dir / 'samples' / f'samples_{r}.npz'
        if f.exists():
            s = np.load(f)
            d['post'] = {p: [float(x) for x in np.percentile(s[p], [16, 50, 84])] for p in PARS if p in s.files}
        out[r] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nn', default=None)
    ap.add_argument('--class', dest='cls', default=None)
    a = ap.parse_args()
    dn = ROOT / 'nn' / a.nn if a.nn else latest('nn')
    dc = ROOT / 'class' / a.cls if a.cls else latest('class')
    N, C = load(dn), load(dc)
    L = [f'# Red vs CLASS: {dn.relative_to(REPO)} vs {dc.relative_to(REPO)}', '',
         '| cadena | método | pasos | convergió | tiempo [h] | s/paso | CPU [h] | 1 eval, 1 proceso [ms] | núcleos |',
         '|---|---|---|---|---|---|---|---|---|']
    for r in RUNS:
        for lab, D in (('red', N), ('CLASS', C)):
            if r in D:
                d = D[r]
                L.append(f"| {r} | {lab} | {d['steps']} | {'sí' if d['converged'] else 'NO'} | {d['wall_h']:.3f} | "
                         f"{d['s_per_step']:.3f} | {d['cpu_h']:.2f} | {d['eval_ms']:.1f} | {d['ncores']} |")
        if r in N and r in C:
            L.append(f"| {r} | CLASS/red | | | {C[r]['wall_h'] / N[r]['wall_h']:.1f} | "
                     f"{C[r]['s_per_step'] / N[r]['s_per_step']:.1f} | {C[r]['cpu_h'] / max(N[r]['cpu_h'], 1e-9):.1f} | "
                     f"{C[r]['eval_ms'] / N[r]['eval_ms']:.1f} | |")
    tn = sum(d['wall_h'] for d in N.values())
    tc = sum(d['wall_h'] for d in C.values())
    L += ['', f'Total: red {tn:.2f} h, CLASS {tc:.2f} h (CLASS/red = {tc / tn:.1f}).', '',
          '## Posteriores (mediana y percentiles 16-84)', '', '| cadena | parámetro | red | CLASS |', '|---|---|---|---|']
    for r in RUNS:
        for p in PARS:
            if r in N and r in C and p in N[r].get('post', {}) and p in C[r].get('post', {}):
                f = lambda q: f'{q[1]:.4f} [{q[0]:.4f}, {q[2]:.4f}]'      # noqa: E731
                L.append(f'| {r} | {p} | {f(N[r]["post"][p])} | {f(C[r]["post"][p])} |')
    hosts = {d['host'] for d in list(N.values()) + list(C.values())}
    cpus = {d['cpu'] for d in list(N.values()) + list(C.values())}
    L += ['', f'Máquina(s): {sorted(hosts)}; CPU: {sorted(c for c in cpus if c)}.']
    if len(hosts) > 1 or len(cpus) > 1:
        L.append('ATENCIÓN: las dos pipelines no corrieron en la misma máquina: los tiempos no son comparables.')
    txt = '\n'.join(L)
    print(txt)
    stem = ROOT / f'summary_{dn.name}_{dc.name}'
    stem.with_suffix('.md').write_text(txt + '\n')
    stem.with_suffix('.json').write_text(json.dumps({'nn': {'dir': str(dn), 'runs': N},
                                                     'class': {'dir': str(dc), 'runs': C}}, indent=2))


if __name__ == '__main__':
    main()
