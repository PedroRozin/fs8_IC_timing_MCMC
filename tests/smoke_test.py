#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
smoke_test.py: verificaciones rápidas (~1 min) antes de lanzar la comparación.

  1. classy es Modified_CLASS con el parámetro write_delta_prime_file y los límites ampliados (50 k_output_values),
     y con 'no' no se crea delta_prime_cdm.txt.
  2. Condiciones iniciales de CLASS (Hermite a a = 0.03) iguales a las de referencia (calculadas en la máquina original).
  3. Red vs CLASS en a = 0.03: acuerdo ~1e-4 para k >= 0.06 h/Mpc.
  4. log-posterior completo (red y CLASS) en el punto inicial de cada cadena igual al de referencia: verifica datos,
     likelihoods, fondo HS, solver y priors.
  5. Tiempo de una evaluación del log-posterior (1 proceso) con cada método.

  python tests/smoke_test.py                    # verificar
  python tests/smoke_test.py --make-reference   # (solo en la máquina original) regenerar tests/reference.json
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys
import json
import time
import tempfile
import argparse
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
warnings.filterwarnings('ignore', category=RuntimeWarning)
import MCMC_full as F      # noqa: E402
import ic_class            # noqa: E402

M = F.M
REF = REPO / 'tests' / 'reference.json'
START = json.loads((REPO / 'start' / 'v12_bestfit.json').read_text())
COSMO = (0.31, 0.68)
K_TEST = np.array([0.01, 0.0113, 0.03, 0.06, 0.12, 0.2])
CFG = {'datasets': ['fs8', 'cc', 'sn', 'bao'], 'log_b': True, 'b_jacobian': True, 'b_range': [1e-7, 1.0],
       'as_prior': 'planck', 'om_gauss': None, 'h_gauss': None, 'wb_prior': 'bbn', 'err_scale': 1.0,
       'err_scale_datasets': ['fs8']}
RUNS = {r['name']: r for r in M.make_runs('k', [0.06, 0.12, 0.2], True)}
OK = True


def check(cond, msg):
    global OK
    OK &= bool(cond)
    print(('  OK   ' if cond else '  FALLA ') + msg)


def logpost(name, ic):
    M.initial_conditions = ic_class.initial_conditions_class if ic == 'class' else ORIG_IC
    F.set_settings(RUNS[name], CFG)
    return float(F.log_posterior(np.array(START['runs'][name]['x']))[0])


ORIG_IC = M.initial_conditions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--make-reference', action='store_true')
    args = ap.parse_args()
    cwd = os.getcwd()

    print('1) classy / Modified_CLASS')
    import classy
    print(f'     classy: {classy.__file__}')
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        d, dp = ic_class.class_ic_nodes(*COSMO)
        check(d.size == M.KH_NN.size, f'CLASS devuelve los {M.KH_NN.size} modos pedidos con k_output_values')
        check(not os.path.exists('delta_prime_cdm.txt'), "con write_delta_prime_file = 'no' no se crea delta_prime_cdm.txt")
        r0 = int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**20
        for _ in range(20):
            ic_class.class_ic_nodes(*COSMO)
        dr = int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**20 - r0
        check(dr < 80, f'CLASS no pierde memoria entre evaluaciones (con la pérdida serían ~170 MB): {dr:.0f} MB en 20 evaluaciones')
        os.chdir(cwd)

    print('2-3) condiciones iniciales en a = 0.03')
    dc, dpc = ic_class.class_ic_nodes(*COSMO, kh=K_TEST)
    dn, dpn = M.get_nn()(M.A_INI, K_TEST, COSMO[1], COSMO[0])
    lp = {f'{n}|{ic}': logpost(n, ic) for n in RUNS for ic in ('nn', 'class')}
    if args.make_reference:
        REF.write_text(json.dumps({'cosmo': COSMO, 'k': K_TEST.tolist(), 'class_delta': dc.tolist(),
                                   'class_ddelta_da': dpc.tolist(), 'logpost': lp}, indent=2))
        print(f'     referencia escrita en {REF}')
    ref = json.loads(REF.read_text())
    r1 = np.max(np.abs(dc / np.array(ref['class_delta']) - 1))
    r2 = np.max(np.abs(dpc / np.array(ref['class_ddelta_da']) - 1))
    check(max(r1, r2) < 1e-6, f'CLASS igual a la referencia (máx. diferencia relativa {max(r1, r2):.1e})')
    hi = K_TEST >= 0.06
    e = np.max(np.abs(np.r_[dn[hi] / dc[hi], dpn[hi] / dpc[hi]] - 1))
    check(e < 1e-3, f'red vs CLASS para k >= 0.06 h/Mpc: máx. {e:.1e}')
    lo = np.max(np.abs(dn[~hi] / dc[~hi] - 1))
    print(f'     (informativo) red vs CLASS para k < 0.06 h/Mpc: máx. {lo:.1e}; '
          'error conocido de la red entre nodos de entrenamiento, efecto en sigma_8 y f sigma_8 <~ 2e-4)')

    print('4) log-posterior en el punto inicial de cada cadena')
    for key, v in lp.items():
        r = ref['logpost'][key]
        check(abs(v - r) < 1e-6 * max(1.0, abs(r)), f'{key:16s} {v:.6f} (referencia {r:.6f})')

    print('5) tiempo de una evaluación (1 proceso, hs_k0.12)')
    for ic in ('nn', 'class'):
        logpost('hs_k0.12', ic)
        x0 = np.array(START['runs']['hs_k0.12']['x'])
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            F.log_posterior(x0)
            ts.append(time.perf_counter() - t0)
        print(f'     {ic:5s}: {np.median(ts) * 1e3:8.1f} ms')
    M.initial_conditions = ORIG_IC
    print('\nTODO OK' if OK else '\nHAY FALLAS: no lanzar la comparación hasta resolverlas')
    sys.exit(0 if OK else 1)


if __name__ == '__main__':
    main()
