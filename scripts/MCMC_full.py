#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MCMC_full.py
============

MCMC con la likelihood conjunta  chi2 = chi2_fs8 + chi2_CC + chi2_SN (+ chi2_BAO)  para LCDM y Hu-Sawicki,
con la misma estructura que MCMC_MG_pedro.py: una cadena LCDM y una cadena HS por cada modo k* de
f sigma_8(z) = f(k*, z) sigma_8(z) (k* = 0.06, 0.12, 0.2 h/Mpc).

Likelihoods (las mismas de siempre, sin cambios):
  fsigma8 : MCMC_MG_pedro.py (red neuronal + perturbaciones en numba, sigma_8 de la integral, corrección fiducial)
  CC      : like_cc.py   (30 cronómetros)
  SN      : like_sn.py   (Pantheon+ sin SH0ES, zHD > 0.01, covarianza STAT+SYS)
  BAO     : like_bao.py  (20 medidas de arXiv:2112.01492, r_d de CLASS)
El fondo HS se integra una sola vez por punto y se comparte entre las cuatro.

Parámetros
  LCDM : Omega_m, h, [ln(10^10 A_s)], [M], omega_b
  HS   : Omega_m, h, log10 b (o b), [ln(10^10 A_s)], [M], omega_b
  Priors: Omega_m in (0.1, 0.45) y h in (0.622, 0.758) (dominio de la red neuronal), b in [1e-7, 1),
  A_s como en el MCMC de fsigma8 (--as-prior planck | flat | fixed), M in (-20, -18), omega_b con prior de BBN.
  Derivados: sigma_8, H0 = H(z=0), r_d, chi2 de cada conjunto.

Dos modos
  --mode sample   (defecto) cadenas emcee completas con las cuatro likelihoods.
  --mode reweight reutiliza las cadenas de una corrida de MCMC_SNCC_pedro.py (outputs/mcmc_sncc/vN) y las repesa
                  por la likelihood de fsigma8 (importance sampling). Es exacto en A_s: como f sigma_8 ∝ sqrt(A_s) y
                  el resto de los datos no depende de A_s, chi2_fs8 es cuadrático en sqrt(A_s); para cada muestra se
                  integra A_s numéricamente (peso = likelihood marginal) y se sortea A_s de su condicional. Una sola
                  evaluación de la teoría de fsigma8 por muestra. Se informa el tamaño efectivo de la muestra (ESS).
                  Requiere que la corrida de fondo tenga los mismos datos (sin fsigma8) y el mismo prior en b.

Salidas en outputs/mcmc_full/vN, con el formato de outputs/mcmc (lo puede leer notebooks/MCMC_MG_results.ipynb):
  config.json, status.json, log.txt, chains/ (modo sample), samples/, stats/ (summary.json), curves/, tables/, figures/
  figures/triangle_fs8vars_*: Omega_m, log10 b, ln(10^10 A_s), h, sigma_8 (las variables del MCMC de fsigma8)
  figures/triangle_all_*:     todos los parámetros (+ M, omega_b, H0, r_d)

Uso:
  python scripts/MCMC_full.py --test
  python scripts/MCMC_full.py --mode reweight                    # repesa la última corrida de mcmc_sncc
  python scripts/MCMC_full.py --mode reweight --from-sncc v2
  python scripts/MCMC_full.py                                     # cadenas completas (fs8 + CC + SN + BAO)
  python scripts/MCMC_full.py --datasets fs8 cc sn                # sin BAO
  python scripts/MCMC_full.py --as-prior flat                     # A_s plano
  python scripts/MCMC_full.py --err-scale 0.1                     # errores de fsigma8 x 0.1
  python scripts/MCMC_full.py --err-scale 0.1 --err-scale-data fs8 cc sn bao   # todos los errores x 0.1
  python scripts/MCMC_full.py --resume v1 | --plots-only v1
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import sys
import json
import time
import shutil
import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import MCMC_MG_pedro as M          # noqa: E402  fsigma8, fondo HS, figuras, utilidades
import MCMC_SNCC_pedro as SNC      # noqa: E402  constantes y lectura de cadenas de fondo
import like_cc as CC               # noqa: E402
import like_sn as SN               # noqa: E402
import like_bao as BAO             # noqa: E402

REPO = M.REPO
ROOT_DEFAULT = REPO / 'outputs' / 'mcmc_full'
SNCC_ROOT = REPO / 'outputs' / 'mcmc_sncc'
SUBDIRS = ('chains', 'samples', 'stats', 'curves', 'tables', 'figures')
M.PARAM_LABELS.update({'H0': r'$H_0$', 'M': r'$M$', 'omega_b': r'$\Omega_b h^2$', 'rd': r'$r_d$'})

OM_RANGE = M.PRIOR_OM                 # dominio de la red neuronal
H_RANGE = M.PRIOR_H
B_RANGE_DEFAULT = (1e-7, 1.0)         # igual que MCMC_SNCC_pedro.py (necesario para repesar sus cadenas)
LNAS_RANGE = M.PRIOR_LNAS
A_REF = M.A_S                         # A_s de referencia para la teoría (f sigma_8 escala con sqrt(A_s / A_REF))
LNAS_GRID = np.linspace(LNAS_RANGE[0], LNAS_RANGE[1], 801)

S = {}                                # ajustes de la corrida actual (se heredan por fork)
_LOG = None


def log(msg):
    tqdm.write(msg)
    if _LOG is not None:
        with open(_LOG, 'a') as fh:
            fh.write(msg + '\n')


# =============================================================================
# Parámetros, prior y likelihood conjunta
# =============================================================================
def param_names(model, cfg):
    names = ['Om', 'h']
    if model == 'hs':
        names.append('log10b' if cfg['log_b'] else 'b')
    if cfg['as_prior'] != 'fixed':
        names.append('lnAs')
    if 'sn' in cfg['datasets']:
        names.append('M')
    names.append('omega_b')
    return names


def unpack(theta, s=None):
    s = S if s is None else s
    v = dict(zip(param_names(s['model'], s), theta))
    b = 0.0 if s['model'] == 'lcdm' else (10.0**v['log10b'] if s['log_b'] else v['b'])
    A_s = 1e-10 * np.exp(v['lnAs']) if 'lnAs' in v else A_REF
    return v['Om'], v['h'], b, A_s, v.get('M', np.nan), v['omega_b']


def lnAs_logprior(x, s=None):
    s = S if s is None else s
    x = np.asarray(x, dtype=float)
    lp = np.where((x > LNAS_RANGE[0]) & (x < LNAS_RANGE[1]), 0.0, -np.inf)
    if s['as_prior'] == 'planck':
        lp = lp - 0.5 * ((x - M.AS_PLANCK[0]) / M.AS_PLANCK[1])**2
    return lp


def log_prior_background(v, s):
    """Prior de todo menos A_s (sirve también para repesar)."""
    if not (OM_RANGE[0] < v['Om'] < OM_RANGE[1] and H_RANGE[0] < v['h'] < H_RANGE[1]):
        return -np.inf
    if 'log10b' in v and not np.log10(s['b_range'][0]) <= v['log10b'] < np.log10(s['b_range'][1]):
        return -np.inf
    if 'b' in v and s['model'] == 'hs' and not s['b_range'][0] <= v['b'] < s['b_range'][1]:
        return -np.inf
    if 'M' in v and not SNC.M_RANGE[0] < v['M'] < SNC.M_RANGE[1]:
        return -np.inf
    if not SNC.WB_RANGE[0] <= v['omega_b'] <= SNC.WB_RANGE[1] or v['Om'] * v['h']**2 - v['omega_b'] < SNC.WC_MIN:
        return -np.inf
    lp = 0.0
    if s.get('wb_prior', 'bbn') == 'bbn':
        lp -= 0.5 * ((v['omega_b'] - SNC.WB_BBN[0]) / SNC.WB_BBN[1])**2
    if s.get('om_gauss'):
        lp -= 0.5 * ((v['Om'] - s['om_gauss'][0]) / s['om_gauss'][1])**2
    if s.get('h_gauss'):
        lp -= 0.5 * ((v['h'] - s['h_gauss'][0]) / s['h_gauss'][1])**2
    if s.get('b_jacobian') and 'log10b' in v:
        # muestreo en log10 b con prior plana en b: p(log10 b) = p(b) |db/dlog10 b| = const * ln(10) * b
        lp += v['log10b'] * np.log(10.0)
    return lp


def log_prior(theta, s=None):
    s = S if s is None else s
    v = dict(zip(param_names(s['model'], s), theta))
    lp = log_prior_background(v, s)
    if not np.isfinite(lp):
        return -np.inf
    if 'lnAs' in v:
        lp += float(lnAs_logprior(v['lnAs'], s))
    return lp


def fs8_unit(Om, h, b, s, bg=None):
    """f sigma_8 del modelo (con la corrección fiducial) por unidad de sqrt(A_s), y sigma_8(0) a A_REF."""
    th = M.theory(Om, h, b, M.Z_DATA, model=s['model'], fs8_def='k', k_fs8=s['k_fs8'], A_s=A_REF, bg=bg)
    if th is None or not np.all(np.isfinite(th['fs8'])):
        return None, np.nan
    q = M.ap_factor(Om, h, th['bg'])                       # corrección fiducial (teoría / q)
    return th['fs8'] / q / np.sqrt(A_REF), th['sigma8_0']


def chi2_terms(theta, s=None):
    """chi^2 de cada conjunto y derivados. El fondo HS se integra una sola vez y se comparte."""
    s = S if s is None else s
    Om, h, b, A_s, Mabs, wb = unpack(theta, s)
    bg = None
    if s['model'] == 'hs':
        bg = M.background_hs(Om, h, b)
        if bg is None:
            return None
    out = {'chi2_fs8': 0.0, 'chi2_sn': 0.0, 'chi2_cc': 0.0, 'chi2_bao': 0.0, 'sigma8': np.nan}
    if 'fs8' in s['datasets']:
        u, s8ref = fs8_unit(Om, h, b, s, bg)
        if u is None:
            return None
        V = M.FS8_DATA - np.sqrt(A_s) * u
        out['chi2_fs8'] = float(V @ M.COV_INV @ V)
        out['sigma8'] = s8ref * np.sqrt(A_s / A_REF)
    if 'sn' in s['datasets']:
        out['chi2_sn'] = SN.chi2_sn(Om, h, b, Mabs, s['model'], bg)
    if 'cc' in s['datasets']:
        out['chi2_cc'] = CC.chi2_cc(Om, h, b, s['model'], bg)
    if 'bao' in s['datasets']:
        out['chi2_bao'] = BAO.chi2_bao(Om, h, b, wb, s['model'], bg)
    f2 = s.get('err_scale', 1.0)**2
    for d in ('sn', 'cc', 'bao'):
        if f2 != 1.0 and d in s.get('err_ds', ()):
            out[f'chi2_{d}'] /= f2
    out['chi2'] = out['chi2_fs8'] + out['chi2_sn'] + out['chi2_cc'] + out['chi2_bao']
    out['H0'] = CC.H0_physical(Om, h, b, s['model'], bg)
    out['rd'] = BAO.rd_interp(wb, Om * h**2 - wb)
    return out


BLOBS = [('chi2', float), ('chi2_fs8', float), ('chi2_sn', float), ('chi2_cc', float), ('chi2_bao', float),
         ('sigma8', float), ('H0', float), ('rd', float)]


def log_posterior(theta):
    nan = (np.nan,) * len(BLOBS)
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return (-np.inf,) + nan
    t = chi2_terms(theta)
    if t is None or not np.isfinite(t['chi2']):
        return (-np.inf,) + nan
    return (lp - 0.5 * t['chi2'],) + tuple(t[k] for k, _ in BLOBS)


def _neg_lp(theta):
    lp = log_posterior(theta)[0]
    return 1e30 if not np.isfinite(lp) else -lp


def best_fit(starts, maxiter=6000):
    best = None
    for x0 in starts:
        res = minimize(_neg_lp, np.asarray(x0, float), method='Nelder-Mead',
                       options={'xatol': 1e-7, 'fatol': 1e-7, 'maxiter': maxiter, 'maxfev': 2 * maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return best


def set_settings(run, cfg):
    S.clear()
    S.update({k: cfg[k] for k in ('datasets', 'log_b', 'as_prior', 'om_gauss', 'h_gauss', 'wb_prior')})
    S['b_jacobian'] = bool(cfg.get('b_jacobian', False))
    S.update({'model': run['model'], 'k_fs8': run['k_fs8'] if run['k_fs8'] is not None else M.LCDM_K,
              'b_range': tuple(cfg['b_range']), 'err_scale': float(cfg.get('err_scale', 1.0)),
              'err_ds': list(cfg.get('err_scale_datasets', ['fs8']))})
    # errores escalados (C -> f^2 C): fsigma8 a través de la covarianza de MCMC_MG_pedro (también la usan las
    # figuras); los demás conjuntos dividiendo su chi2 por f^2 en chi2_terms. Se llama antes de crear el Pool.
    M.set_err_scale(S['err_scale'] if 'fs8' in S['err_ds'] else 1.0)


# =============================================================================
# Modo sample: cadenas emcee completas
# =============================================================================
def run_chain(run, cfg, run_dir, resume=False):
    import emcee
    from multiprocessing import get_context
    set_settings(run, cfg)
    model, names = run['model'], param_names(run['model'], cfg)
    ndim = len(names)
    chain_file = run_dir / 'chains' / f"chain_{run['name']}.h5"
    log(f"\n=== {run['name']} ({' + '.join(d.upper() for d in cfg['datasets'])}): parámetros {names} ===")
    lo_b, hi_b = ((np.log10(cfg['b_range'][0]), np.log10(cfg['b_range'][1])) if cfg['log_b']
                  else tuple(cfg['b_range']))

    def vec(Om, h, bval, Mabs, lnAs=None):
        d = {'Om': Om, 'h': h, 'log10b': bval, 'b': bval, 'M': Mabs, 'omega_b': SNC.WB_BBN[0],
             'lnAs': M.AS_PLANCK[0] if lnAs is None else lnAs}
        return [d[n] for n in names]
    get_nn = M.get_nn()                                                      # noqa: F841 (carga la red antes del fork)
    log_posterior(np.array(vec(0.3, 0.68, 0.5 * (lo_b + hi_b), -19.4)))     # compila numba

    backend = emcee.backends.HDFBackend(str(chain_file))
    if resume and chain_file.exists() and backend.iteration > 0:
        log(f'  Retomando la cadena con {backend.iteration} pasos.')
        p0 = backend.get_last_sample()
    else:
        backend.reset(cfg['nwalkers'], ndim)
        rng = np.random.default_rng(cfg['seed'])
        p0 = []
        if cfg.get('init_from'):
            # walkers iniciales tomados del posterior de una corrida de fondo (menos burn-in)
            src_dir = SNCC_ROOT / cfg['init_from']
            src_cfg = json.loads((src_dir / 'config.json').read_text())['settings']
            smp, _, _ = SNC.load_samples(src_dir / 'chains' / f'chain_{model}.h5', model, src_cfg)
            ok = (smp['h'] > H_RANGE[0]) & (smp['h'] < H_RANGE[1]) & (smp['Om'] > OM_RANGE[0]) & (smp['Om'] < OM_RANGE[1])
            idx = rng.choice(np.flatnonzero(ok), size=20 * cfg['nwalkers'], replace=False)
            for i in idx:
                lnAs0 = M.AS_PLANCK[0] if cfg['as_prior'] == 'planck' else rng.uniform(2.7, 3.2)
                bval = smp.get('log10b', smp.get('b', np.zeros(1)))[i] if model == 'hs' else 0.0
                trial = np.array(vec(smp['Om'][i], smp['h'][i], bval, smp.get('M', np.full(len(ok), -19.4))[i], lnAs0))
                trial[names.index('omega_b')] = smp['omega_b'][i]
                if np.isfinite(log_posterior(trial)[0]):
                    p0.append(trial)
                if len(p0) == cfg['nwalkers']:
                    break
            log(f"  Walkers iniciales tomados de outputs/mcmc_sncc/{cfg['init_from']} ({len(p0)})")
        if len(p0) < cfg['nwalkers']:
            starts = [vec(Om, h, lo_b + f * (hi_b - lo_b), Mabs)
                      for (Om, h, Mabs), f in zip([(0.3, 0.68, -19.40), (0.28, 0.70, -19.35), (0.32, 0.66, -19.45)],
                                                  [0.2, 0.5, 0.8])]
            t0 = time.time()
            best = best_fit(starts, maxiter=400 if cfg.get('quick') else 6000)
            log(f'  Punto inicial (Nelder-Mead): {dict(zip(names, np.round(best.x, 5)))}, '
                f'chi2 = {2 * best.fun:.3f} ({time.time() - t0:.1f} s)')
            wd = {'Om': 0.01, 'h': 0.005, 'log10b': 0.0, 'b': 0.0, 'lnAs': 0.02, 'M': 0.01, 'omega_b': SNC.WB_BBN[1]}
            while len(p0) < cfg['nwalkers']:
                trial = best.x + rng.normal(0.0, [wd[n] for n in names])
                for i, n in enumerate(names):
                    if n in ('log10b', 'b'):
                        trial[i] = rng.uniform(lo_b, hi_b)
                if np.isfinite(log_prior(trial)):
                    p0.append(trial)
        p0 = np.array(p0)

    converged, t_start = False, time.time()
    with get_context('fork').Pool(max(1, cfg['ncores'])) as pool:
        sampler = emcee.EnsembleSampler(cfg['nwalkers'], ndim, log_posterior, pool=pool, backend=backend,
                                        blobs_dtype=BLOBS)
        old_tau = np.inf
        for _ in sampler.sample(p0, iterations=max(0, cfg['nsteps'] - backend.iteration), progress=True,
                                progress_kwargs={'desc': f"  {run['name']}", 'position': 1, 'leave': False}):
            if sampler.iteration % cfg['check_every']:
                continue
            # tau_discard: fracción inicial de la cadena que no entra en la estimación de tau (transitorios largos,
            # p. ej. walkers que migran entre modos); el criterio N > factor * tau se aplica al resto de la cadena
            disc = int(cfg.get('tau_discard', 0.0) * sampler.iteration)
            tau = sampler.get_autocorr_time(discard=disc, tol=0)
            converged = bool(np.all(tau * cfg['tau_factor'] < sampler.iteration - disc)
                             and np.all(np.abs(old_tau - tau) / tau < 0.01))
            log(f'  paso {sampler.iteration}: tau = {np.round(tau, 1)}, '
                f'aceptación = {np.mean(sampler.acceptance_fraction):.3f}, {(time.time() - t_start) / 60:.1f} min')
            if converged:
                log(f"  Convergió: N > {cfg['tau_factor']:g} tau y tau estable al 1%.")
                break
            old_tau = tau
    minutes = (time.time() - t_start) / 60
    if not converged:
        log(f"  ATENCIÓN: {run['name']} llegó a {backend.iteration} pasos sin cumplir el criterio de convergencia.")
    log(f'  Tiempo de muestreo: {minutes:.1f} min')
    _update_status(run_dir, run['name'], {'converged': converged, 'iterations': int(backend.iteration),
                                          'minutes': round(minutes, 2), 'mode': 'sample'})


def _update_status(run_dir, name, entry):
    p = run_dir / 'status.json'
    st = json.loads(p.read_text()) if p.exists() else {}
    st[name] = entry
    p.write_text(json.dumps(st, indent=2))


def load_chain_samples(run, cfg, run_dir):
    import emcee
    backend = emcee.backends.HDFBackend(str(run_dir / 'chains' / f"chain_{run['name']}.h5"), read_only=True)
    disc = int(cfg.get('tau_discard', 0.0) * backend.iteration)
    tau = backend.get_autocorr_time(discard=disc, tol=0)
    burn = max(disc, int(min(2 * np.nanmax(tau), backend.iteration // 2)))
    chain = backend.get_chain(discard=burn, flat=True)
    logp = backend.get_log_prob(discard=burn, flat=True)
    blobs = backend.get_blobs(discard=burn, flat=True)
    smp = {n: chain[:, i] for i, n in enumerate(param_names(run['model'], cfg))}
    for k, _ in BLOBS:
        smp[k] = blobs[k]
    good = np.isfinite(logp) & np.isfinite(smp['chi2'])
    smp = {k: v[good] for k, v in smp.items()}
    info = {'tau': np.round(tau, 2).tolist(), 'burn': burn, 'n_samples': int(good.sum()),
            'n_steps': int(backend.iteration), 'n_walkers': int(backend.shape[0])}
    return smp, np.ones(int(good.sum())), logp[good], info


# =============================================================================
# Modo reweight: importance sampling de las cadenas de fondo con la likelihood de fsigma8
# =============================================================================
def _reweight_row(row):
    Om, h, b = row
    u, s8 = fs8_unit(Om, h, b, S)
    if u is None:
        return None
    return float(u @ M.COV_INV @ u), float(u @ M.COV_INV @ M.FS8_DATA), s8


def reweight_run(run, cfg, run_dir, rng):
    """Repesa las cadenas de fondo de la misma configuración (modelo) por la likelihood de fsigma8."""
    from multiprocessing import get_context
    set_settings(run, cfg)
    model = run['model']
    src_dir = SNCC_ROOT / cfg['from_sncc']
    src_cfg = json.loads((src_dir / 'config.json').read_text())['settings']
    smp, _, info_src = SNC.load_samples(src_dir / 'chains' / f'chain_{model}.h5', model, src_cfg)
    n0 = len(smp['Om'])
    idx = np.unique(np.linspace(0, n0 - 1, min(n0, cfg['max_samples'])).astype(int))   # adelgazado uniforme
    smp = {k: v[idx] for k, v in smp.items()}
    names_bg = [n for n in param_names(model, cfg) if n != 'lnAs']
    # prior nuevo / prior de la corrida de fondo: recorte al dominio de la red y priors gaussianos opcionales
    logw_prior = np.array([log_prior_background({n: smp[n][i] for n in names_bg}, S) for i in range(len(idx))])
    keep = np.isfinite(logw_prior)
    log(f"\n=== {run['name']}: repesando {keep.sum()} muestras de outputs/mcmc_sncc/{cfg['from_sncc']}/chain_{model} "
        f"({n0} totales, {len(idx)} tras adelgazar, {(~keep).sum()} fuera del dominio de la red) ===")
    bvals = (10**smp['log10b'] if 'log10b' in smp else smp.get('b', np.zeros(len(idx)))) if model == 'hs' \
        else np.zeros(len(idx))
    rows = [(smp['Om'][i], smp['h'][i], bvals[i]) for i in np.flatnonzero(keep)]
    M.get_nn()
    fs8_unit(0.3, 0.68, 0.01 if model == 'hs' else 0.0, S)                  # compila numba antes del fork
    t0 = time.time()
    with get_context('fork').Pool(max(1, cfg['ncores'])) as pool:
        res = list(tqdm(pool.imap(_reweight_row, rows, chunksize=64), total=len(rows),
                        desc=f"  fsigma8 {run['name']}", position=1, leave=False))
    a2 = np.full(len(idx), np.nan); b1 = np.full(len(idx), np.nan); s8ref = np.full(len(idx), np.nan)
    for j, i in enumerate(np.flatnonzero(keep)):
        if res[j] is not None:
            a2[i], b1[i], s8ref[i] = res[j]
    c0 = float(M.FS8_DATA @ M.COV_INV @ M.FS8_DATA)
    ok = keep & np.isfinite(a2)
    # chi2_fs8(s) = c0 - 2 b1 s + a2 s^2, s = sqrt(A_s);  A_s marginalizado en la grilla de ln(10^10 A_s)
    sgrid = np.sqrt(1e-10 * np.exp(LNAS_GRID))
    logpr = lnAs_logprior(LNAS_GRID, S)
    dx = LNAS_GRID[1] - LNAS_GRID[0]
    logw = np.full(len(idx), -np.inf)
    lnAs = np.full(len(idx), np.nan)
    for i in np.flatnonzero(ok):
        if cfg['as_prior'] == 'fixed':
            s0 = np.sqrt(A_REF)
            logw[i] = -0.5 * (c0 - 2 * b1[i] * s0 + a2[i] * s0**2)
            lnAs[i] = np.log(1e10 * A_REF)
            continue
        ll = -0.5 * (c0 - 2 * b1[i] * sgrid + a2[i] * sgrid**2) + logpr
        logw[i] = logsumexp(ll) + np.log(dx)
        p = np.exp(ll - ll.max())
        cdf = np.cumsum(p); cdf /= cdf[-1]
        lnAs[i] = np.interp(rng.uniform(), cdf, LNAS_GRID)                 # sorteo de la condicional de A_s
    # El prior de fondo (incluido el de BBN) ya está en la cadena: solo se recorta al soporte nuevo (dominio de la red)
    # y se agregan los priors gaussianos opcionales que la corrida de fondo no tenía.
    logw = np.where(keep, logw, -np.inf)
    extra = np.zeros(len(idx))
    if S.get('om_gauss') and not src_cfg.get('om_gauss'):
        extra -= 0.5 * ((smp['Om'] - S['om_gauss'][0]) / S['om_gauss'][1])**2
    if S.get('h_gauss') and not src_cfg.get('h_gauss'):
        extra -= 0.5 * ((smp['h'] - S['h_gauss'][0]) / S['h_gauss'][1])**2
    logw = logw + extra
    w = np.exp(logw - np.nanmax(logw[np.isfinite(logw)]))
    w[~np.isfinite(w)] = 0.0
    ess = float(w.sum()**2 / np.sum(w**2))
    # las muestras de fondo están correlacionadas: ESS efectivo ~ ESS * (muestras independientes / muestras usadas)
    n_indep = min(len(idx), n0 / max(1.0, float(np.nanmax(info_src['tau']))))
    ess_eff = ess * n_indep / len(idx)
    A_s = 1e-10 * np.exp(lnAs)
    smp['lnAs'] = lnAs
    smp['sigma8'] = s8ref * np.sqrt(A_s / A_REF)
    smp['chi2_fs8'] = c0 - 2 * b1 * np.sqrt(A_s) + a2 * A_s
    smp['chi2'] = smp['chi2'] + smp['chi2_fs8']
    good = w > 0
    smp = {k: v[good] for k, v in smp.items()}
    w = w[good]
    minutes = (time.time() - t0) / 60
    log(f"  ESS = {ess:.0f} de {good.sum()} muestras con peso ({100 * ess / max(1, good.sum()):.1f}%); "
        f"ESS efectivo (corrigiendo por la autocorrelación de la cadena de fondo, tau = {np.nanmax(info_src['tau']):.0f}) "
        f"~ {ess_eff:.0f}; {minutes:.1f} min"
        + ('  ATENCIÓN: ESS efectivo bajo (< 500), usar --mode sample para esta cadena' if ess_eff < 500 else ''))
    info = {'tau': info_src['tau'], 'burn': info_src['burn'], 'n_samples': int(good.sum()), 'ess': ess,
            'ess_eff': ess_eff,
            'source': f"outputs/mcmc_sncc/{cfg['from_sncc']}", 'n_source': n0}
    np.savez(run_dir / 'samples' / f"samples_{run['name']}_weighted.npz", **smp, weights=w)
    _update_status(run_dir, run['name'], {'converged': None, 'mode': 'reweight', 'ess': round(ess, 1),
                                          'ess_eff': round(ess_eff, 1),
                                          'minutes': round(minutes, 2), 'n_samples': int(good.sum())})
    return smp, w, info


# =============================================================================
# Estadísticas, curvas, tabla y figuras
# =============================================================================
def wquantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(q, cw, x)


def summarize(run, cfg, smp, w):
    set_settings(run, cfg)
    names = param_names(run['model'], cfg)
    # punto de partida del Nelder-Mead: la muestra de máximo posterior
    i0 = int(np.argmin(smp['chi2'] - 2 * np.array([log_prior(np.array([smp[n][i] for n in names]))
                                                   for i in range(len(smp['chi2']))])))
    x0 = np.array([smp[n][i0] for n in names])
    best = best_fit([x0], maxiter=400 if cfg.get('quick') else 6000)
    if best.fun > -log_posterior(x0)[0]:
        best.x = x0
    t = chi2_terms(best.x)
    bf = dict(zip(names, best.x.tolist()))
    bf.update({k: t[k] for k, _ in BLOBS})
    if 'log10b' in bf:
        bf['b'] = 10**bf['log10b']
    if 'lnAs' not in bf:
        bf['lnAs'] = np.log(1e10 * A_REF)
    ndata = (M.N_DATA if 'fs8' in cfg['datasets'] else 0) + (SN.N_SN if 'sn' in cfg['datasets'] else 0) + \
            (CC.N_CC if 'cc' in cfg['datasets'] else 0) + (BAO.N_BAO if 'bao' in cfg['datasets'] else 0)
    dof = ndata - len(names)
    st = {'run': run, 'theta_best': best.x.tolist(), 'chi2_min': t['chi2'], 'dof': dof, 'chi2_red': t['chi2'] / dof,
          'chi2_parts_best': {k: t[k] for k in ('chi2_fs8', 'chi2_sn', 'chi2_cc', 'chi2_bao')}, 'params': {}}
    if 'log10b' in smp and 'b' not in smp:
        smp['b'] = 10**smp['log10b']
    for n, v in smp.items():
        if n.startswith('chi2') or n == 'logp':
            continue
        p = wquantile(v, w, [0.025, 0.16, 0.5, 0.84, 0.975])
        mean = float(np.sum(w * v) / np.sum(w))
        st['params'][n] = {'mean': mean, 'std': float(np.sqrt(np.sum(w * (v - mean)**2) / np.sum(w))),
                           'median': float(p[2]), '68': [float(p[1]), float(p[3])], '95': [float(p[0]), float(p[4])],
                           'best_fit': float(bf.get(n, np.nan))}
    return st


def fs8_curves(run, cfg, st, smp, w, rng, n_band):
    set_settings(run, cfg)
    names = param_names(run['model'], cfg)

    def curve(theta):
        Om, h, b, A_s, _, _ = unpack(theta)
        th = M.theory(Om, h, b, M.Z_CURVES, model=run['model'], fs8_def='k', k_fs8=S['k_fs8'], A_s=A_s)
        return None if th is None else th['fs8']
    best = curve(np.array(st['theta_best']))
    idx = rng.choice(len(w), size=min(n_band, len(w)), replace=True, p=w / w.sum())
    curves = [c for c in (curve(np.array([smp[n][i] for n in names])) for i in idx) if c is not None]
    return best, np.percentile(np.array(curves), [2.5, 16, 50, 84, 97.5], axis=0)


def latex_table(stats_list, cfg, fname):
    bname = 'log10b' if cfg['log_b'] else 'b'
    cols = [('Om', r'$\Omega_m$', 3), ('h', r'$h$', 3), (bname, r'$\log_{10} b$' if cfg['log_b'] else r'$b$', 3)]
    if cfg['as_prior'] != 'fixed':
        cols.append(('lnAs', r'$\ln(10^{10}A_s)$', 3))
    cols.append(('sigma8', r'$\sigma_8$', 3))
    if 'sn' in cfg['datasets']:
        cols.append(('M', r'$M$', 3))
    cols += [('omega_b', r'$\Omega_b h^2$', 5), ('H0', r'$H_0$', 2), ('rd', r'$r_d$', 2)]
    names_ds = {'fs8': r'$f\sigma_8$', 'cc': 'CC', 'sn': 'Pantheon+ (no SH0ES)', 'bao': 'BAO'}
    as_txt = {'planck': r'Planck 2018 prior $\ln(10^{10}A_s)=3.044\pm0.014$',
              'flat': r'flat prior $\ln(10^{10}A_s)\in(2.5,3.5)$', 'fixed': r'$A_s=2\times10^{-9}$ fixed'}[cfg['as_prior']]
    lo, hi = cfg['b_range']
    b_txt = (rf'flat prior $\log_{{10}}b\in[{np.log10(lo):g},{np.log10(hi):g})$' if cfg['log_b']
             else rf'flat prior $b\in[{M._fmt(lo, 1)},{M._fmt(hi, 1)})$')
    if cfg.get('b_jacobian'):
        b_txt = (rf'flat prior in $b\in[{M._fmt(lo, 1)},{M._fmt(hi, 1)})$, sampled in $\log_{{10}}b$ '
                 r'(Jacobian $\ln b$ added to the log-posterior)')
    mode = ('importance sampling of the background chains' if cfg['mode'] == 'reweight' else 'full MCMC')
    f_err = float(cfg.get('err_scale', 1.0))
    err_txt = '' if f_err == 1.0 else (
        ' Errors of ' + ', '.join(names_ds[d] for d in cfg.get('err_scale_datasets', ['fs8']) if d in cfg['datasets'])
        + rf' multiplied by {f_err:g} (covariance $\times{f_err**2:g}$).')
    lines = [r'\begin{table*}[H]', r'    \centering',
             r'    \caption{Joint constraints from ' + ' + '.join(names_ds[d] for d in cfg['datasets']) +
             rf', with $f\sigma_8(z)=f(k_*,z)\,\sigma_8(z)$ for each scale $k_*$ ({mode}). '
             rf'Flat priors $\Omega_m\in({OM_RANGE[0]:g},{OM_RANGE[1]:g})$, $h\in({H_RANGE[0]:g},{H_RANGE[1]:g})$, '
             rf'{b_txt}, {as_txt}, BBN prior on $\Omega_b h^2$. $\sigma_8$, $H_0$ and $r_d$ [Mpc] are derived.{err_txt}}}',
             r'    \label{tab:mcmc_full}', r'    \renewcommand{\arraystretch}{1.2}', r'    \resizebox{\textwidth}{!}{%',
             r'    \begin{tabular}{l l ' + 'c ' * (len(cols) + 1) + '}', r'        \hline',
             r'        Model & & ' + ' & '.join(c[1] for c in cols) + r' & $\chi^2_{\rm red}$ \\', r'        \hline']
    for st in stats_list:
        P = st['params']

        def cell(n, key, nd):
            if n not in P:
                return ''
            v = P[n][key]
            return f'$[{M._fmt(v[0], nd)}, {M._fmt(v[1], nd)}]$' if isinstance(v, list) else f'${M._fmt(v, nd)}$'
        for i, (lab, key) in enumerate([('68\\% CL', '68'), ('95\\% CL', '95'), ('Mean', 'mean'), ('Best fit', 'best_fit')]):
            first = rf"\multirow{{4}}{{*}}{{{M.run_label_tex(st['run'])}}}" if i == 0 else ''
            chi = f"${st['chi2_red']:.3f}$" if key == 'best_fit' else ''
            lines.append(f'        {first} & {lab} & ' + ' & '.join(cell(n, key, nd) for n, _, nd in cols) + f' & {chi} \\\\')
        lines.append(r'        \hline')
    lines += [r'    \end{tabular}}', r'\end{table*}']
    Path(fname).write_text('\n'.join(lines) + '\n')


def equal_weight(smp, w, rng, n=None):
    """Muestras de igual peso (remuestreo multinomial) para figuras y para el notebook."""
    if np.allclose(w, w[0]):
        return smp
    n = n or len(w)
    idx = rng.choice(len(w), size=n, replace=True, p=w / w.sum())
    return {k: v[idx] for k, v in smp.items()}


def postprocess(run_dir):
    global _LOG
    run_dir = Path(run_dir)
    _LOG = run_dir / 'log.txt'
    config = json.loads((run_dir / 'config.json').read_text())
    cfg, runs = config['settings'], config['runs']
    rng = np.random.default_rng(1)
    n_band = 20 if cfg.get('quick') else M.N_BAND
    status = json.loads((run_dir / 'status.json').read_text()) if (run_dir / 'status.json').exists() else {}
    stats, samples_eq, curves = {}, {}, {}
    for run in tqdm(runs, desc='Post-procesamiento', position=0):
        name = run['name']
        if cfg['mode'] == 'sample':
            if not (run_dir / 'chains' / f'chain_{name}.h5').exists():
                continue
            smp, w, _, info = load_chain_samples(run, cfg, run_dir)
        else:
            f = run_dir / 'samples' / f'samples_{name}_weighted.npz'
            if not f.exists():
                continue
            d = dict(np.load(f))
            w = d.pop('weights')
            smp = d
            info = {'n_samples': int(len(w)), 'ess': status.get(name, {}).get('ess'), 'tau': 'n/a',
                    'source': f"outputs/mcmc_sncc/{cfg['from_sncc']}"}
        st = summarize(run, cfg, smp, w)
        st['chain'], st['converged'] = info, status.get(name, {}).get('converged')
        best, pct = fs8_curves(run, cfg, st, smp, w, rng, n_band)
        curves[name] = {'best': best, 'pct': pct}
        eq = equal_weight(smp, w, rng)
        if 'log10b' in eq and 'b' not in eq:
            eq['b'] = 10**eq['log10b']
        stats[name], samples_eq[name] = st, eq
        np.savez(run_dir / 'samples' / f'samples_{name}.npz', **eq)
        (run_dir / 'stats' / f'stats_{name}.json').write_text(json.dumps(st, indent=2))
        parts = ', '.join(f"{k[5:]} = {v:.2f}" for k, v in st['chi2_parts_best'].items() if v)
        extra = f", ESS = {info['ess']:.0f}" if info.get('ess') else f", tau = {info.get('tau')}"
        log(f"\n--- {name}: chi2_min = {st['chi2_min']:.2f} ({parts}), dof = {st['dof']}{extra}, N = {info['n_samples']}")
        for n, v in st['params'].items():
            log(f"   {n:8s} mediana = {v['median']:.5g}  68% = [{v['68'][0]:.5g}, {v['68'][1]:.5g}]  "
                f"95% = [{v['95'][0]:.5g}, {v['95'][1]:.5g}]  mejor ajuste = {v['best_fit']:.5g}")
    if not stats:
        log('No hay resultados.')
        return
    present = [r for r in runs if r['name'] in stats]
    (run_dir / 'stats' / 'summary.json').write_text(json.dumps({'runs': present, 'stats': stats}, indent=2))
    np.savez(run_dir / 'curves' / 'fs8_curves.npz', z=M.Z_CURVES, names=np.array(list(curves)),
             **{f'{k}_best': v['best'] for k, v in curves.items()}, **{f'{k}_pct': v['pct'] for k, v in curves.items()},
             pct_levels=np.array([2.5, 16, 50, 84, 97.5]))
    latex_table([stats[r['name']] for r in present], cfg, run_dir / 'tables' / 'constraints_full.tex')

    # Líneas de referencia de Planck 2018 solo en Om y h: el sigma8 de Planck (con m_nu = 0.06 eV) no es
    # comparable con el nuestro (neutrinos sin masa, como la grilla de CLASS de la red).
    REF_LINES = {k: v for k, v in M.PLANCK18.items() if k != 'sigma8'}
    bname = 'log10b' if cfg['log_b'] else 'b'
    clip = {'Om': OM_RANGE, 'h': H_RANGE, 'log10b': tuple(np.log10(cfg['b_range'])), 'b': (0.0, cfg['b_range'][1]),
            'lnAs': LNAS_RANGE, 'M': SNC.M_RANGE, 'omega_b': SNC.WB_RANGE}
    sets = [(samples_eq[r['name']], M.run_style(r, present)['color'], M.run_style(r, present)['label'],
             M.run_style(r, present)['ls']) for r in present]
    sets_hs = [s for s, r in zip(sets, present) if r['model'] == 'hs']
    has_hs = bool(sets_hs)
    fs8vars = ['Om'] + ([bname] if has_hs else []) + (['lnAs'] if cfg['as_prior'] != 'fixed' else []) + ['h', 'sigma8']
    allvars = ['Om', 'h'] + ([bname] if has_hs else []) + (['lnAs'] if cfg['as_prior'] != 'fixed' else []) + \
              ['sigma8'] + (['M'] if 'sn' in cfg['datasets'] else []) + ['omega_b', 'H0', 'rd']
    fig = run_dir / 'figures'
    M.triangle_plot(sets, fs8vars, fig / 'triangle_fs8vars_with_lcdm', clip, ref=REF_LINES)
    M.triangle_plot(sets, allvars, fig / 'triangle_all_with_lcdm', clip, ref=REF_LINES)
    if has_hs:
        M.triangle_plot(sets_hs, fs8vars, fig / 'triangle_fs8vars_hs', clip, ref=REF_LINES)
        M.triangle_plot(sets_hs, allvars, fig / 'triangle_all_hs', clip, ref=REF_LINES)
    M.fs8_plot(curves, present, fig / 'fs8_bestfit')
    M.params_vs_k_plot(stats, present, fig / 'params_vs_k', bname=bname)
    log(f'\nResultados en {run_dir}')


# =============================================================================
# Tests y main
# =============================================================================
def run_tests():
    cfg = {'datasets': ['fs8', 'cc', 'sn', 'bao'], 'log_b': True, 'as_prior': 'planck', 'om_gauss': None,
           'h_gauss': None, 'wb_prior': 'bbn', 'b_range': B_RANGE_DEFAULT}
    print(f'Datos: {M.N_DATA} fsigma8, {CC.N_CC} CC, {SN.N_SN} SNe, {BAO.N_BAO} BAO')
    for run, lb in [({'name': 'lcdm', 'model': 'lcdm', 'k_fs8': 0.12}, None), ({'name': 'hs_k0.12', 'model': 'hs', 'k_fs8': 0.12}, -5.0),
                    ({'name': 'hs_k0.12', 'model': 'hs', 'k_fs8': 0.12}, -1.0)]:
        set_settings(run, cfg)
        th = [0.31, 0.68] + ([] if run['model'] == 'lcdm' else [lb]) + [3.044, -19.42, 0.02218]
        chi2_terms(np.array(th))
        t0 = time.time()
        t = chi2_terms(np.array(th))
        dt = (time.time() - t0) * 1e3
        # consistencia con el código de fsigma8 de siempre
        st_fs8 = {'model': run['model'], 'log_b': True, 'as_prior': 'planck', 'h_fixed': None, 'b_fixed': None,
                  'fs8_def': 'k', 'k_fs8': 0.12, 'ap': 'divide'}
        th_fs8 = [0.31, 0.68] + ([] if run['model'] == 'lcdm' else [lb]) + [3.044]
        c_ref, s8_ref = M.chi2_and_derived(np.array(th_fs8), st_fs8)
        print(f"  {run['name']:8s} log10b={lb}: chi2 fs8 = {t['chi2_fs8']:.4f} (MCMC_MG_pedro: {c_ref:.4f}), "
              f"sigma8 = {t['sigma8']:.4f} ({s8_ref:.4f}), SN = {t['chi2_sn']:.2f}, CC = {t['chi2_cc']:.2f}, "
              f"BAO = {t['chi2_bao']:.2f}  [{dt:.1f} ms]")
    # chi2_fs8 cuadrático en sqrt(A_s): chequeo contra evaluación directa
    run = {'name': 'hs_k0.2', 'model': 'hs', 'k_fs8': 0.2}
    set_settings(run, cfg)
    u, _ = fs8_unit(0.3, 0.68, 1e-3, S)
    for x in [2.8, 3.044, 3.3]:
        As = 1e-10 * np.exp(x)
        V = M.FS8_DATA - np.sqrt(As) * u
        direct = chi2_terms(np.array([0.3, 0.68, -3.0, x, -19.42, 0.02218]))['chi2_fs8']
        print(f'  ln(1e10 A_s) = {x}: chi2_fs8 cuadrático {float(V @ M.COV_INV @ V):.6f} vs directo {direct:.6f}')


def main():
    global _LOG
    ap = argparse.ArgumentParser(description='MCMC conjunto: fsigma8 + CC + Pantheon+ (+ BAO), LCDM y Hu-Sawicki.')
    ap.add_argument('--root', default=str(ROOT_DEFAULT))
    ap.add_argument('--mode', choices=['sample', 'reweight'], default='sample')
    ap.add_argument('--from-sncc', default='latest', metavar='vN', help='corrida de outputs/mcmc_sncc para --mode reweight')
    ap.add_argument('--init-from', default=None, metavar='vN',
                    help='(modo sample) walkers iniciales tomados del posterior de esa corrida de mcmc_sncc')
    ap.add_argument('--max-samples', type=int, default=40000, help='(reweight) muestras de fondo a repesar por cadena')
    ap.add_argument('--datasets', nargs='+', choices=['fs8', 'cc', 'sn', 'bao'], default=['fs8', 'cc', 'sn', 'bao'])
    ap.add_argument('--modes', type=float, nargs='+', default=list(M.DEFAULT_MODES), help='modos k* [h/Mpc]')
    ap.add_argument('--no-lcdm', action='store_true')
    ap.add_argument('--b-prior', choices=['log', 'uniform', 'uniform-logsampling'], default='log',
                    help='uniform-logsampling: prior plana en b, muestreando log10 b (se suma el jacobiano ln b)')
    ap.add_argument('--b-range', type=float, nargs=2, default=list(B_RANGE_DEFAULT))
    ap.add_argument('--as-prior', choices=['planck', 'flat', 'fixed'], default='planck')
    ap.add_argument('--om-prior', choices=['flat', 'planck'], default='flat')
    ap.add_argument('--h-prior', choices=['flat', 'planck'], default='flat')
    ap.add_argument('--wb-prior', choices=['bbn', 'flat'], default='bbn')
    ap.add_argument('--err-scale', type=float, default=1.0,
                    help='multiplica los errores (covarianza x f^2) de los conjuntos de --err-scale-data')
    ap.add_argument('--err-scale-data', nargs='+', choices=['fs8', 'cc', 'sn', 'bao'], default=['fs8'],
                    help='conjuntos cuyos errores se escalan con --err-scale (defecto: solo fsigma8)')
    ap.add_argument('--nwalkers', type=int, default=40)
    ap.add_argument('--nsteps', type=int, default=20000)
    ap.add_argument('--check-every', type=int, default=200)
    ap.add_argument('--tau-factor', type=float, default=50.0)
    ap.add_argument('--tau-discard', type=float, default=0.0,
                    help='fracción inicial de la cadena que se descarta al estimar tau y como burn-in (p. ej. 0.5)')
    ap.add_argument('--ncores', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--label', default='')
    ap.add_argument('--resume', metavar='vN')
    ap.add_argument('--plots-only', nargs='?', const='latest', metavar='vN')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    if args.test:
        run_tests()
        return
    if args.plots_only:
        postprocess(M.resolve_run_dir(root, args.plots_only))
        return

    if args.resume:
        run_dir = M.resolve_run_dir(root, args.resume)
        config = json.loads((run_dir / 'config.json').read_text())
        cfg, runs = config['settings'], config['runs']
        cfg['ncores'] = args.ncores
        cfg['nsteps'] = max(cfg['nsteps'], args.nsteps)
        _LOG = run_dir / 'log.txt'
        log(f'\n##### Retomando {run_dir} ({datetime.now().isoformat(timespec="seconds")}) #####')
    else:
        cfg = {'mode': args.mode, 'datasets': args.datasets, 'fs8_def': 'k', 'modes': sorted(args.modes),
               'include_lcdm': not args.no_lcdm, 'log_b': args.b_prior in ('log', 'uniform-logsampling'),
               'b_jacobian': args.b_prior == 'uniform-logsampling', 'b_range': args.b_range,
               'as_prior': args.as_prior, 'h_fixed': None, 'b_fixed': None, 'ap': 'divide', 'err_scale': args.err_scale,
               'err_scale_datasets': args.err_scale_data,
               'wb_prior': args.wb_prior, 'om_gauss': list(M.OM_PLANCK) if args.om_prior == 'planck' else None,
               'h_gauss': list(M.H_PLANCK) if args.h_prior == 'planck' else None,
               'nwalkers': args.nwalkers, 'nsteps': args.nsteps, 'check_every': args.check_every,
               'tau_factor': args.tau_factor, 'tau_discard': args.tau_discard, 'seed': args.seed, 'ncores': args.ncores, 'label': args.label,
               'quick': args.quick, 'max_samples': args.max_samples, 'init_from': None, 'from_sncc': None}
        if args.mode == 'reweight':
            src = M.resolve_run_dir(SNCC_ROOT, args.from_sncc)
            cfg['from_sncc'] = src.name
            src_cfg = json.loads((src / 'config.json').read_text())['settings']
            need = sorted(d for d in args.datasets if d != 'fs8')
            if sorted(src_cfg['datasets']) != need:
                raise SystemExit(f"{src} tiene datos {src_cfg['datasets']} y se necesitan {need} (sin fs8).")
            if bool(src_cfg['log_b']) != cfg['log_b'] or list(src_cfg['b_range']) != list(cfg['b_range']):
                raise SystemExit(f'{src} tiene otro prior en b; no se puede repesar.')
            if bool(src_cfg.get('b_jacobian', False)) != bool(cfg.get('b_jacobian', False)):
                # repesar cadenas log-uniformes con w ∝ b es correcto en teoría pero inútil en la práctica: el peso se
                # concentra en la cola de b grande, que esas cadenas casi no muestrean (ESS ínfimo, modos no visitados)
                raise SystemExit(f'{src} no tiene el mismo prior en b (jacobiano); --b-prior uniform-logsampling solo '
                                 'se puede usar en modo sample.')
            if (src_cfg.get('om_gauss') and not cfg['om_gauss']) or (src_cfg.get('h_gauss') and not cfg['h_gauss']):
                raise SystemExit(f'{src} usa priors gaussianos que esta corrida no tiene; no se puede repesar.')
            if src_cfg.get('wb_prior', 'bbn') != cfg['wb_prior']:
                raise SystemExit(f'{src} tiene otro prior en omega_b.')
        if args.init_from:
            cfg['init_from'] = M.resolve_run_dir(SNCC_ROOT, args.init_from).name
        if args.quick:
            cfg.update({'nwalkers': 16, 'nsteps': 60, 'check_every': 30, 'max_samples': 400})
            run_dir = root / 'quick_test'
            shutil.rmtree(run_dir, ignore_errors=True)
        else:
            run_dir = M.new_version_dir(root)
        for sub in SUBDIRS:
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        runs = M.make_runs('k', cfg['modes'], cfg['include_lcdm'])
        info = {'created': datetime.now().isoformat(timespec='seconds'), 'command': ' '.join(sys.argv),
                'git_commit': M._git_commit(), 'settings': cfg, 'runs': runs,
                'priors': {'Om': OM_RANGE, 'h': H_RANGE, 'b': cfg['b_range'],
                           'b_prior': ('uniform (sampled in log10 b, Jacobian)' if cfg.get('b_jacobian')
                                       else 'log10-uniform' if cfg['log_b'] else 'uniform'), 'lnAs_prior': cfg['as_prior'],
                           'lnAs_planck_mean_sigma': M.AS_PLANCK, 'lnAs_range': LNAS_RANGE, 'M': SNC.M_RANGE,
                           'omega_b_bbn': SNC.WB_BBN, 'omega_b_range': SNC.WB_RANGE, 'Om_gauss': cfg['om_gauss'],
                           'h_gauss': cfg['h_gauss'], 'h_fixed': None, 'b_fixed': None},
                'data': [{'index': r[0], 'survey': r[1], 'z': r[2], 'fs8': r[3], 'err': r[4], 'Om_fid': r[5], 'ref': r[6]}
                         for r in M.DATA_TABLE],
                'other_data': {'cc': CC.N_CC, 'sn': {'N': SN.N_SN, 'selection': f'zHD > {SN.Z_MIN}, sin SH0ES'},
                               'bao': BAO.N_BAO},
                'physics': {'nn_name': M.NN_NAME, 'a_ini': M.A_INI, 'k_h/Mpc': [M.K_NN_MIN, M.K_NN_MAX, M.N_K_NN], 'A_s_ref': A_REF, 'n_s': M.N_S, 'Omega_r_h2': M.OMEGA_R_H2,
                            'rd_grid': str(BAO.RD_CACHE)}}
        (run_dir / 'config.json').write_text(json.dumps(info, indent=2))
        _LOG = run_dir / 'log.txt'
        log(f"##### Corrida conjunta {run_dir.name} ({info['created']}): modo {cfg['mode']}, datos {cfg['datasets']}"
            + (f", repesando outputs/mcmc_sncc/{cfg['from_sncc']}" if cfg['mode'] == 'reweight' else '') + ' #####')
        log('Corridas: ' + ', '.join(r['name'] for r in runs))

    status = json.loads((run_dir / 'status.json').read_text()) if (run_dir / 'status.json').exists() else {}
    rng = np.random.default_rng(cfg['seed'])
    for run in tqdm(runs, desc='Corridas', position=0):
        if cfg['mode'] == 'reweight':
            reweight_run(run, cfg, run_dir, rng)
        else:
            if args.resume and status.get(run['name'], {}).get('converged'):
                continue
            run_chain(run, cfg, run_dir, resume=bool(args.resume))
    postprocess(run_dir)


if __name__ == '__main__':
    main()
