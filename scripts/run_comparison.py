#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_comparison.py
=================

Corre el MCMC de la v12 de MCMC_full.py (paper_tesis2025/outputs/mcmc_full/v12) con las condiciones iniciales de las
perturbaciones obtenidas con la red neuronal (--ic nn) o con CLASS (--ic class), y mide los tiempos.

Configuración (la de la v12; ver start/v12_bestfit.json):
  datos fsigma8 + CC + Pantheon+ + BAO; LCDM + Hu-Sawicki con k* = 0.06, 0.12, 0.2 h/Mpc (una cadena por k*);
  prior plana en b in [1e-7, 1] muestreando log10 b (jacobiano); prior gaussiana en ln(10^10 A_s); BBN en omega_b;
  40 walkers, semilla 42, convergencia N > 50 tau y tau estable al 1% (chequeo cada 200 pasos), máx. 20000 pasos.

Lo único que cambia entre --ic nn y --ic class es MCMC_MG_pedro.initial_conditions (ver scripts/ic_class.py): las CI de
los 100 modos k in [0.01, 1] h/Mpc salen de la red o de CLASS (sin cola de Eisenstein-Hu). Todo lo demás (fondo, solver
de perturbaciones, likelihoods, criterio de convergencia, post-procesado) es el código de MCMC_full.py /
MCMC_MG_pedro.py.

Punto inicial (igual para los dos métodos): en lugar del Nelder-Mead de MCMC_full (que con CLASS costaría horas en
serie), se usa el best fit que encontró la v12 (start/v12_bestfit.json). Con la misma semilla, los 40 walkers
iniciales son idénticos con la red y con CLASS. El costo del optimizador no entra en la comparación.

Uso:
  python scripts/run_comparison.py --ic nn                      # crea outputs/comparison/nn/vN
  python scripts/run_comparison.py --ic class                   # crea outputs/comparison/class/vN
  python scripts/run_comparison.py --ic class --resume v1       # retoma (las cadenas ya convergidas se saltean)
  python scripts/run_comparison.py --ic nn --quick              # prueba de punta a punta (16 walkers, 60 pasos)
  python scripts/run_comparison.py --ic class --runs hs_k0.12   # solo algunas cadenas

Salidas: las de MCMC_full (config.json, status.json, log.txt, chains/*.h5, samples/, stats/, figures/, ...) más
timing.json, con un registro por cadena y por tramo (un tramo nuevo cada vez que se retoma).
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'          # un hilo por proceso: el paralelismo es el de los walkers (multiprocessing)

import sys
import json
import time
import socket
import platform
import argparse
import subprocess
from types import SimpleNamespace
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import MCMC_full as F          # noqa: E402
import ic_class                # noqa: E402

M = F.M
START = json.loads((REPO / 'start' / 'v12_bestfit.json').read_text())
STATE = {'ic': None, 'run': None}
ORIG_IC = M.initial_conditions
ORIG_RUN_CHAIN = F.run_chain
ORIG_POSTPROCESS = F.postprocess


# =============================================================================
# Reemplazos
# =============================================================================
def fixed_best_fit(starts, maxiter=0):
    """Opción A: el best fit de la v12 en lugar de Nelder-Mead (mismos walkers iniciales con la red y con CLASS)."""
    r = START['runs'][STATE['run']['name']]
    names = F.param_names(STATE['run']['model'], STATE['cfg'])
    if list(r['params']) != list(names):
        raise SystemExit(f"start/v12_bestfit.json tiene parámetros {r['params']} y la cadena usa {names}")
    F.log("  Punto inicial fijo: best fit de la v12 (start/v12_bestfit.json), sin Nelder-Mead; el tiempo que sigue "
          "en la línea 'Punto inicial (Nelder-Mead)' no corresponde a ninguna optimización.")
    return SimpleNamespace(x=np.array(r['x'], dtype=float), fun=0.5 * r['chi2'])


def machine_info():
    info = {'hostname': socket.gethostname(), 'platform': platform.platform(), 'python': platform.python_version(),
            'cpu_count': os.cpu_count(), 'loadavg_1_5_15': list(os.getloadavg())}
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                info['cpu_model'] = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    try:
        import classy
        info['classy_file'] = classy.__file__
    except Exception as e:     # noqa: BLE001
        info['classy_file'] = f'error: {e}'
    info['repo_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                                         text=True).stdout.strip()
    info['repo_dirty'] = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'scripts', 'source', 'start'],
                                             cwd=REPO, capture_output=True, text=True).stdout.strip())
    return info


def time_per_eval(run, cfg, n=20):
    """Mediana del tiempo de una evaluación del log-posterior (1 proceso) alrededor del punto inicial."""
    F.set_settings(run, cfg)
    x0 = np.array(START['runs'][run['name']]['x'], dtype=float)
    names = F.param_names(run['model'], cfg)
    scale = np.array([{'Om': 0.005, 'h': 0.003, 'log10b': 0.5, 'b': 0.0, 'lnAs': 0.02, 'M': 0.01,
                       'omega_b': 0.0003}[p] for p in names])
    rng = np.random.default_rng(3)
    F.log_posterior(x0)                                    # compila numba / inicializa CLASS
    ts = []
    for _ in range(n):
        th = x0 + rng.normal(0.0, scale)
        t0 = time.perf_counter()
        F.log_posterior(th)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.percentile(ts, 16)), float(np.percentile(ts, 84))


def timed_run_chain(run, cfg, run_dir, resume=False):
    import emcee
    STATE['run'], STATE['cfg'] = run, cfg
    chain_file = run_dir / 'chains' / f"chain_{run['name']}.h5"
    it0 = emcee.backends.HDFBackend(str(chain_file), read_only=True).iteration if chain_file.exists() else 0
    t_eval = time_per_eval(run, cfg)
    F.log(f"  [timing] IC = {STATE['ic']}: una evaluación del log-posterior (1 proceso) = {t_eval[0] * 1e3:.1f} ms "
          f"(16-84%: {t_eval[1] * 1e3:.1f}-{t_eval[2] * 1e3:.1f} ms); load average {os.getloadavg()[0]:.2f}")
    c0, w0 = os.times(), time.time()
    ORIG_RUN_CHAIN(run, cfg, run_dir, resume=resume)
    c1, w1 = os.times(), time.time()
    it1 = emcee.backends.HDFBackend(str(chain_file), read_only=True).iteration
    status = json.loads((run_dir / 'status.json').read_text()).get(run['name'], {})
    seg = {'started': datetime.fromtimestamp(w0).isoformat(timespec='seconds'), 'steps_from': int(it0),
           'steps_to': int(it1), 'wall_s': round(w1 - w0, 2),
           'cpu_s_main': round((c1.user - c0.user) + (c1.system - c0.system), 2),
           'cpu_s_workers': round((c1.children_user - c0.children_user) + (c1.children_system - c0.children_system), 2),
           'n_logpost_evals': int((it1 - it0) * cfg['nwalkers']),
           's_per_step': round((w1 - w0) / max(1, it1 - it0), 4),
           'eval_1proc_median_s': round(t_eval[0], 5), 'eval_1proc_16_84_s': [round(t_eval[1], 5), round(t_eval[2], 5)],
           'converged': bool(status.get('converged', False)), 'ncores': cfg['ncores'], 'machine': machine_info()}
    tj = run_dir / 'timing.json'
    timing = json.loads(tj.read_text()) if tj.exists() else {'ic': STATE['ic'], 'runs': {}}
    timing['runs'].setdefault(run['name'], []).append(seg)
    tj.write_text(json.dumps(timing, indent=2))
    F.log(f"  [timing] {run['name']}: {it1 - it0} pasos en {(w1 - w0) / 60:.1f} min ({seg['s_per_step']:.3f} s/paso), "
          f"CPU de los workers {seg['cpu_s_workers'] / 3600:.2f} h")


def timed_postprocess(run_dir):
    t0 = time.time()
    ORIG_POSTPROCESS(run_dir)
    tj = Path(run_dir) / 'timing.json'
    timing = json.loads(tj.read_text()) if tj.exists() else {'ic': STATE['ic'], 'runs': {}}
    timing.setdefault('postprocess', []).append({'started': datetime.fromtimestamp(t0).isoformat(timespec='seconds'),
                                                 'wall_s': round(time.time() - t0, 2)})
    tj.write_text(json.dumps(timing, indent=2))


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ic', choices=['nn', 'class'], required=True, help='origen de las condiciones iniciales')
    ap.add_argument('--ncores', type=int, default=20, help='procesos para los walkers (40 walkers -> como mucho 20 útiles)')
    ap.add_argument('--runs', nargs='+', choices=['lcdm', 'hs_k0.06', 'hs_k0.12', 'hs_k0.2'],
                    help='solo estas cadenas (por defecto las 4 de la v12)')
    ap.add_argument('--resume', metavar='vN', help='retomar outputs/comparison/<ic>/vN')
    ap.add_argument('--quick', action='store_true', help='prueba corta (16 walkers, 60 pasos) en <ic>/quick_test')
    ap.add_argument('--root', default=None, help='carpeta base (por defecto outputs/comparison/<ic>)')
    args = ap.parse_args()

    STATE['ic'] = args.ic
    if args.ic == 'class':
        M.initial_conditions = ic_class.initial_conditions_class
    F.best_fit = fixed_best_fit
    F.run_chain = timed_run_chain
    F.postprocess = timed_postprocess

    root = Path(args.root) if args.root else REPO / 'outputs' / 'comparison' / args.ic
    runs = args.runs or ['lcdm', 'hs_k0.06', 'hs_k0.12', 'hs_k0.2']
    modes = [r.split('hs_k')[1] for r in runs if r.startswith('hs_k')]
    argv = ['MCMC_full.py', '--root', str(root), '--mode', 'sample',
            '--datasets', 'fs8', 'cc', 'sn', 'bao', '--b-prior', 'uniform-logsampling', '--b-range', '1e-7', '1',
            '--as-prior', 'planck', '--wb-prior', 'bbn', '--nwalkers', '40', '--nsteps', '20000', '--check-every', '200',
            '--tau-factor', '50', '--seed', '42', '--ncores', str(args.ncores),
            '--label', f'comparación de tiempos: condiciones iniciales de {args.ic} (config. de la v12)']
    argv += ['--modes'] + (modes if modes else ['0.12'])
    if 'lcdm' not in runs:
        argv.append('--no-lcdm')
    if not modes:                                   # solo LCDM: MCMC_full siempre agrega las HS de --modes
        raise SystemExit('Pedí al menos una cadena hs_k*, o corré las 4 (LCDM sola no está soportada por MCMC_full).')
    if args.resume:
        argv += ['--resume', args.resume]
    if args.quick:
        argv.append('--quick')
    sys.argv = argv
    print(f"[run_comparison] IC = {args.ic}; MCMC_full {' '.join(argv[1:])}", flush=True)
    F.main()


if __name__ == '__main__':
    main()
