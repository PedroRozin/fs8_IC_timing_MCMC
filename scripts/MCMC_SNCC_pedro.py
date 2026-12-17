#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MCMC_SNCC_pedro.py
==================

MCMC (emcee) con datos de fondo: supernovas Ia de Pantheon+ (sin SH0ES) + cronómetros cósmicos y, opcionalmente,
BAO, para LCDM y Hu-Sawicki. Misma física de fondo (numba), convenciones, priors y organización de salidas que
MCMC_CC_pedro.py; idea general de fR-MCMC (M. Leizerovich): chi^2 total = suma de los chi^2 de cada conjunto.

Parámetros muestreados
  LCDM : Omega_m, h, [M], omega_b
  HS   : Omega_m, h, log10 b (o b), [M], omega_b          (M solo si se usan supernovas)
  omega_b = Omega_b h^2 con prior gaussiano de BBN 0.02218 +- 0.00055 (arXiv:2404.03002, ec. 2.8; el mismo que
  usa fR-MCMC), recortado a [0.015, 0.030] (rango de la grilla de r_d).
Parámetros derivados (blobs): H0 = H(z=0) [km/s/Mpc], r_d [Mpc] (CLASS), chi2 total y de cada conjunto.

Likelihoods (scripts/):
  like_sn.py  : Pantheon+ sin SH0ES, zHD > 0.01 (1590 SNe), covarianza STAT+SYS completa
  like_cc.py  : 30 cronómetros, covarianza diagonal
  like_bao.py : 20 medidas de BAO de arXiv:2112.01492 (D_V, D_A, D_M, D_H, H r_d sobre r_d), r_d de CLASS
Distancias (D_M, D_A, D_L, D_H, D_V): scripts/distances.py, definiciones de arXiv:2112.01492.
El fondo HS se integra una sola vez por punto y se comparte entre las tres likelihoods.

Nota: omega_b y r_d solo entran en el chi^2 de BAO. Sin BAO, la posterior de omega_b es el prior de BBN y r_d
es un derivado informativo.

Salidas: outputs/mcmc_sncc/vN (config.json, status.json, log.txt, chains/, samples/, stats/, tables/, figures/).

Uso:
  python scripts/MCMC_SNCC_pedro.py --test                        # chequeos y tiempos
  python scripts/MCMC_SNCC_pedro.py                               # SN + CC (LCDM y HS)
  python scripts/MCMC_SNCC_pedro.py --datasets sn cc bao          # SN + CC + BAO
  python scripts/MCMC_SNCC_pedro.py --prior-range large           # Omega_m in (0.05, 0.95), h in (0.4, 1.0)
  python scripts/MCMC_SNCC_pedro.py --om-prior planck --h-prior planck
  python scripts/MCMC_SNCC_pedro.py --resume v1 | --plots-only v1
  python scripts/MCMC_SNCC_pedro.py --resume v1 --nsteps 40000   # extiende las cadenas de v1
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
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import MCMC_MG_pedro as M   # noqa: E402  fondo HS (numba), figuras, utilidades de carpetas
import distances as DIST    # noqa: E402
import like_cc as CC        # noqa: E402
import like_sn as SN        # noqa: E402
import like_bao as BAO      # noqa: E402

REPO = M.REPO
ROOT_DEFAULT = REPO / 'outputs' / 'mcmc_sncc'
SUBDIRS = ('chains', 'samples', 'stats', 'tables', 'figures')
M.PARAM_LABELS.update({'H0': r'$H_0$', 'M': r'$M$', 'omega_b': r'$\Omega_b h^2$', 'rd': r'$r_d$'})

# Priors (mismos presets que MCMC_CC_pedro.py)
PRIOR_PRESETS = {'default': {'om_range': (0.1, 0.45), 'h_range': (0.55, 0.85)},
                 'large': {'om_range': (0.05, 0.95), 'h_range': (0.4, 1.0)}}
B_RANGE_DEFAULT = (1e-7, 1.0)
M_RANGE = (-20.0, -18.0)
WB_BBN = (0.02218, 0.00055)                 # Omega_b h^2 de BBN (arXiv:2404.03002, ec. 2.8)
WB_RANGE = (BAO.WB_GRID[0], BAO.WB_GRID[-1])
WC_MIN = BAO.WC_GRID[0]                     # omega_cdm = Omega_m h^2 - omega_b > 0.005 (físico y grilla de r_d)

S = {}                                      # ajustes de la corrida (se heredan por fork)
_LOG = None


def log(msg):
    tqdm.write(msg)
    if _LOG is not None:
        with open(_LOG, 'a') as fh:
            fh.write(msg + '\n')


# =============================================================================
# Parámetros, prior y posterior
# =============================================================================
def param_names(model, cfg):
    names = ['Om', 'h']
    if model == 'hs':
        names.append('log10b' if cfg['log_b'] else 'b')
    if 'sn' in cfg['datasets']:
        names.append('M')
    names.append('omega_b')
    return names


def unpack(theta, s=None):
    s = S if s is None else s
    v = dict(zip(param_names(s['model'], s), theta))
    if s['model'] == 'lcdm':
        b = 0.0
    else:
        b = 10.0**v['log10b'] if s['log_b'] else v['b']
    return v['Om'], v['h'], b, v.get('M', np.nan), v['omega_b']


def log_prior(theta, s=None):
    s = S if s is None else s
    v = dict(zip(param_names(s['model'], s), theta))
    if not (s['om_range'][0] < v['Om'] < s['om_range'][1] and s['h_range'][0] < v['h'] < s['h_range'][1]):
        return -np.inf
    if 'log10b' in v and not np.log10(s['b_range'][0]) <= v['log10b'] < np.log10(s['b_range'][1]):
        return -np.inf
    if 'b' in v and not s['b_range'][0] <= v['b'] < s['b_range'][1]:
        return -np.inf
    if 'M' in v and not M_RANGE[0] < v['M'] < M_RANGE[1]:
        return -np.inf
    if not WB_RANGE[0] <= v['omega_b'] <= WB_RANGE[1]:
        return -np.inf
    if v['Om'] * v['h']**2 - v['omega_b'] < WC_MIN:
        return -np.inf
    lp = 0.0
    if s.get('wb_prior', 'bbn') == 'bbn':
        lp -= 0.5 * ((v['omega_b'] - WB_BBN[0]) / WB_BBN[1])**2
    if s.get('om_gauss'):
        lp -= 0.5 * ((v['Om'] - s['om_gauss'][0]) / s['om_gauss'][1])**2
    if s.get('h_gauss'):
        lp -= 0.5 * ((v['h'] - s['h_gauss'][0]) / s['h_gauss'][1])**2
    return lp


def chi2_terms(theta, s=None):
    """chi^2 de cada conjunto y derivados. El fondo HS se integra una vez y se comparte."""
    s = S if s is None else s
    Om, h, b, Mabs, wb = unpack(theta, s)
    bg = None
    if s['model'] == 'hs':
        bg = M.background_hs(Om, h, b)
        if bg is None:
            return None
    out = {'chi2_sn': 0.0, 'chi2_cc': 0.0, 'chi2_bao': 0.0}
    if 'sn' in s['datasets']:
        out['chi2_sn'] = SN.chi2_sn(Om, h, b, Mabs, s['model'], bg)
    if 'cc' in s['datasets']:
        out['chi2_cc'] = CC.chi2_cc(Om, h, b, s['model'], bg)
    if 'bao' in s['datasets']:
        out['chi2_bao'] = BAO.chi2_bao(Om, h, b, wb, s['model'], bg)
    out['chi2'] = out['chi2_sn'] + out['chi2_cc'] + out['chi2_bao']
    out['H0'] = CC.H0_physical(Om, h, b, s['model'], bg)
    out['rd'] = BAO.rd_interp(wb, Om * h**2 - wb)
    return out


BLOBS = [('chi2', float), ('chi2_sn', float), ('chi2_cc', float), ('chi2_bao', float), ('H0', float), ('rd', float)]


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


def set_settings(model, cfg):
    S.clear()
    S.update({k: cfg[k] for k in ('datasets', 'log_b', 'om_gauss', 'h_gauss', 'wb_prior')})
    S.update({'model': model, 'om_range': tuple(cfg['om_range']), 'h_range': tuple(cfg['h_range']),
              'b_range': tuple(cfg['b_range'])})


# =============================================================================
# MCMC
# =============================================================================
def run_chain(model, cfg, run_dir, resume=False):
    import emcee
    from multiprocessing import get_context
    set_settings(model, cfg)
    names = param_names(model, cfg)
    ndim = len(names)
    chain_file = run_dir / 'chains' / f'chain_{model}.h5'
    log(f"\n=== {model.upper()} ({' + '.join(d.upper() for d in cfg['datasets'])}): parámetros {names} ===")
    lo_b, hi_b = ((np.log10(cfg['b_range'][0]), np.log10(cfg['b_range'][1])) if cfg['log_b']
                  else tuple(cfg['b_range']))

    def vec(Om, h, bval, Mabs):
        d = {'Om': Om, 'h': h, 'log10b': bval, 'b': bval, 'M': Mabs, 'omega_b': WB_BBN[0]}
        return [d[n] for n in names]
    log_posterior(np.array(vec(0.3, 0.68, 0.5 * (lo_b + hi_b), -19.4)))     # compila numba

    backend = emcee.backends.HDFBackend(str(chain_file))
    if resume and chain_file.exists() and backend.iteration > 0:
        log(f'  Retomando la cadena con {backend.iteration} pasos.')
        p0 = backend.get_last_sample()
    else:
        backend.reset(cfg['nwalkers'], ndim)
        starts = [vec(Om, h, lo_b + f * (hi_b - lo_b), Mabs)
                  for (Om, h, Mabs), f in zip([(0.3, 0.68, -19.40), (0.25, 0.72, -19.30), (0.35, 0.65, -19.45)],
                                              [0.2, 0.5, 0.8])]
        t0 = time.time()
        best = best_fit(starts, maxiter=400 if cfg.get('quick') else 6000)
        log(f'  Punto inicial (Nelder-Mead): {dict(zip(names, np.round(best.x, 5)))}, '
            f'chi2 = {2 * best.fun:.3f} ({time.time() - t0:.1f} s)')
        wd = {'Om': 0.01, 'h': 0.005, 'log10b': 0.0, 'b': 0.0, 'M': 0.01, 'omega_b': WB_BBN[1]}
        rng = np.random.default_rng(cfg['seed'])
        p0 = []
        while len(p0) < cfg['nwalkers']:
            trial = best.x + rng.normal(0.0, [wd[n] for n in names])
            for i, n in enumerate(names):
                if n in ('log10b', 'b'):
                    trial[i] = rng.uniform(lo_b, hi_b)   # likelihood casi plano en b: walkers en todo el prior
            if np.isfinite(log_prior(trial)):
                p0.append(trial)
        p0 = np.array(p0)

    converged, t_start = False, time.time()
    with get_context('fork').Pool(max(1, cfg['ncores'])) as pool:
        sampler = emcee.EnsembleSampler(cfg['nwalkers'], ndim, log_posterior, pool=pool, backend=backend,
                                        blobs_dtype=BLOBS)
        old_tau = np.inf
        for _ in sampler.sample(p0, iterations=max(0, cfg['nsteps'] - backend.iteration), progress=True,
                                progress_kwargs={'desc': f'  {model}', 'position': 1, 'leave': False}):
            if sampler.iteration % cfg['check_every']:
                continue
            tau = sampler.get_autocorr_time(tol=0)
            converged = bool(np.all(tau * cfg['tau_factor'] < sampler.iteration)
                             and np.all(np.abs(old_tau - tau) / tau < 0.01))
            log(f'  paso {sampler.iteration}: tau = {np.round(tau, 1)}, '
                f'aceptación = {np.mean(sampler.acceptance_fraction):.3f}, '
                f'{(time.time() - t_start) / 60:.1f} min')
            if converged:
                log(f"  Convergió: N > {cfg['tau_factor']:g} tau y tau estable al 1%.")
                break
            old_tau = tau
    minutes = (time.time() - t_start) / 60
    if not converged:
        log(f'  ATENCIÓN: {model} llegó a {backend.iteration} pasos sin cumplir el criterio de convergencia.')
    log(f'  Tiempo de muestreo: {minutes:.1f} min')
    status_path = run_dir / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    status[model] = {'converged': converged, 'iterations': int(backend.iteration), 'minutes': round(minutes, 2)}
    status_path.write_text(json.dumps(status, indent=2))


# =============================================================================
# Post-procesamiento
# =============================================================================
def load_samples(chain_file, model, cfg):
    import emcee
    backend = emcee.backends.HDFBackend(str(chain_file), read_only=True)
    tau = backend.get_autocorr_time(tol=0)
    burn = int(min(2 * np.nanmax(tau), backend.iteration // 2))
    chain = backend.get_chain(discard=burn, flat=True)
    logp = backend.get_log_prob(discard=burn, flat=True)
    blobs = backend.get_blobs(discard=burn, flat=True)
    samples = {n: chain[:, i] for i, n in enumerate(param_names(model, cfg))}
    for k, _ in BLOBS:
        samples[k] = blobs[k]
    good = np.isfinite(logp) & np.isfinite(samples['chi2'])
    samples = {k: v[good] for k, v in samples.items()}
    if 'log10b' in samples:
        samples['b'] = 10**samples['log10b']
    info = {'tau': np.round(tau, 2).tolist(), 'burn': burn, 'n_samples': int(good.sum()),
            'n_steps': int(backend.iteration), 'n_walkers': int(backend.shape[0])}
    return samples, logp[good], info


def n_data(cfg):
    return (SN.N_SN if 'sn' in cfg['datasets'] else 0) + (CC.N_CC if 'cc' in cfg['datasets'] else 0) + \
           (BAO.N_BAO if 'bao' in cfg['datasets'] else 0)


def summarize(model, cfg, samples, logp):
    set_settings(model, cfg)
    names = param_names(model, cfg)
    x_map = np.array([samples[n][np.argmax(logp)] for n in names])
    best = best_fit([x_map], maxiter=400 if cfg.get('quick') else 6000)
    if -best.fun < np.max(logp):
        best.x, best.fun = x_map, -np.max(logp)
    t = chi2_terms(best.x)
    bf = dict(zip(names, best.x.tolist()))
    bf.update({k: t[k] for k, _ in BLOBS})
    if 'log10b' in bf:
        bf['b'] = 10**bf['log10b']
    dof = n_data(cfg) - len(names)
    st = {'model': model, 'theta_best': best.x.tolist(), 'chi2_min': t['chi2'], 'dof': dof,
          'chi2_red': t['chi2'] / dof, 'chi2_parts_best': {k: t[k] for k in ('chi2_sn', 'chi2_cc', 'chi2_bao')},
          'params': {}}
    for n, v in samples.items():
        if n.startswith('chi2'):
            continue
        p = np.percentile(v, [2.5, 16, 50, 84, 97.5])
        st['params'][n] = {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'median': float(p[2]),
                           '68': [float(p[1]), float(p[3])], '95': [float(p[0]), float(p[4])],
                           'best_fit': float(bf[n])}
    return st


def latex_table(stats, cfg, fname):
    bname = 'log10b' if cfg['log_b'] else 'b'
    cols = [('Om', r'$\Omega_m$', 3), ('h', r'$h$', 3), (bname, r'$\log_{10} b$' if cfg['log_b'] else r'$b$', 3)]
    if 'sn' in cfg['datasets']:
        cols.append(('M', r'$M$', 3))
    cols += [('omega_b', r'$\Omega_b h^2$', 5), ('H0', r'$H_0$', 2), ('rd', r'$r_d\,[\mathrm{Mpc}]$', 2)]
    lo, hi = cfg['b_range']
    prior = (rf'flat prior $\log_{{10}}b\in[{np.log10(lo):g},{np.log10(hi):g})$' if cfg['log_b']
             else rf'flat prior $b\in[{M._fmt(lo, 1)},{M._fmt(hi, 1)})$')
    extra = ''
    if cfg.get('om_gauss'):
        extra += rf", Gaussian prior $\Omega_m={cfg['om_gauss'][0]:g}\pm{cfg['om_gauss'][1]:g}$"
    if cfg.get('h_gauss'):
        extra += rf", Gaussian prior $h={cfg['h_gauss'][0]:g}\pm{cfg['h_gauss'][1]:g}$"
    wbtxt = (rf'BBN prior $\Omega_b h^2={WB_BBN[0]}\pm{WB_BBN[1]}$' if cfg.get('wb_prior', 'bbn') == 'bbn'
             else rf'flat prior $\Omega_b h^2\in[{WB_RANGE[0]:g},{WB_RANGE[1]:g}]$')
    names_ds = {'sn': 'Pantheon+ (no SH0ES)', 'cc': 'cosmic chronometers', 'bao': 'BAO'}
    lines = [r'\begin{table*}[H]', r'    \centering',
             r'    \caption{Constraints from ' + ' + '.join(names_ds[d] for d in cfg['datasets']) + '. '
             rf"Flat priors $\Omega_m\in({cfg['om_range'][0]:g},{cfg['om_range'][1]:g})$, "
             rf"$h\in({cfg['h_range'][0]:g},{cfg['h_range'][1]:g})$, {prior}, $M\in({M_RANGE[0]:g},{M_RANGE[1]:g})$, "
             rf"{wbtxt}{extra}. $H_0=H(z=0)$ [km\,s$^{{-1}}$Mpc$^{{-1}}$] and $r_d$ (CLASS) are derived.}}",
             r'    \label{tab:mcmc_sncc}', r'    \renewcommand{\arraystretch}{1.2}',
             r'    \resizebox{\textwidth}{!}{%',
             r'    \begin{tabular}{l l ' + 'c ' * (len(cols) + 1) + '}', r'        \hline',
             r'        Model & & ' + ' & '.join(c[1] for c in cols) + r' & $\chi^2_{\rm red}$ \\', r'        \hline']
    for model in ('lcdm', 'hs'):
        if model not in stats:
            continue
        st, P = stats[model], stats[model]['params']

        def cell(n, key, nd):
            if n not in P:
                return ''
            v = P[n][key]
            return f'$[{M._fmt(v[0], nd)}, {M._fmt(v[1], nd)}]$' if isinstance(v, list) else f'${M._fmt(v, nd)}$'
        name = r'$\Lambda$CDM' if model == 'lcdm' else 'HS'
        for i, (lab, key) in enumerate([('68\\% CL', '68'), ('95\\% CL', '95'), ('Mean', 'mean'), ('Best fit', 'best_fit')]):
            first = rf'\multirow{{4}}{{*}}{{{name}}}' if i == 0 else ''
            chi = f"${st['chi2_red']:.3f}$" if key == 'best_fit' else ''
            lines.append(f'        {first} & {lab} & ' + ' & '.join(cell(n, key, nd) for n, _, nd in cols) + f' & {chi} \\\\')
        lines.append(r'        \hline')
    lines += [r'    \end{tabular}}', r'\end{table*}']
    Path(fname).write_text('\n'.join(lines) + '\n')


def hubble_residuals_plot(stats, cfg, fname):
    """Residuos de Hubble de Pantheon+ (binneados) respecto del mejor ajuste LCDM, y la curva HS."""
    if 'sn' not in cfg['datasets']:
        return
    plt = M._setup_mpl()
    ref = 'lcdm' if 'lcdm' in stats else 'hs'
    s_ref = dict(cfg, model=ref)
    Om, h, b, Mabs, _ = unpack(np.array(stats[ref]['theta_best']), s_ref)
    mu_ref = SN.mu_model(SN.Z_HD, SN.Z_HEL, Om, h, b, ref)
    res = SN.MB - Mabs - mu_ref
    edges = np.geomspace(0.01, 2.3, 21)
    zc, rc, ec = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (SN.Z_HD >= lo) & (SN.Z_HD < hi)
        if m.sum() < 3:
            continue
        w = 1 / SN.ERR_DIAG[m]**2
        zc.append(np.sqrt(lo * hi)); rc.append(np.sum(w * res[m]) / np.sum(w)); ec.append(1 / np.sqrt(np.sum(w)))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(SN.Z_HD, res, s=2, color='0.75', zorder=1, label='Pantheon+ (individual)')
    ax.errorbar(zc, rc, yerr=ec, fmt='o', color='#2b2b2b', ms=4, capsize=2, zorder=3, label='binned (diagonal errors)')
    ax.axhline(0, color=M.LCDM_COLOR, lw=2, label=r'$\Lambda$CDM best fit' if ref == 'lcdm' else 'HS best fit')
    if 'hs' in stats and ref == 'lcdm':
        zz = np.geomspace(0.01, 2.3, 200)
        Oh, hh, bh, Mh, _ = unpack(np.array(stats['hs']['theta_best']), dict(cfg, model='hs'))
        d_hs = (SN.mu_model(zz, zz, Oh, hh, bh, 'hs') + Mh) - (SN.mu_model(zz, zz, Om, h, b, 'lcdm') + Mabs)
        ax.plot(zz, d_hs, color=M.MODE_COLORS[0], ls='--', lw=1.8, label='HS best fit')
    ax.set_xscale('log')
    ax.set_ylim(-0.4, 0.4)
    ax.set_xlabel(r'$z_{\rm HD}$', fontsize=13)
    ax.set_ylabel(r'$m_b - M - \mu_{\rm th}$ [mag]', fontsize=13)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc='lower left')
    M._savefig(fig, fname)
    plt.close(fig)


def postprocess(run_dir):
    global _LOG
    run_dir = Path(run_dir)
    _LOG = run_dir / 'log.txt'
    cfg = json.loads((run_dir / 'config.json').read_text())['settings']
    status = json.loads((run_dir / 'status.json').read_text()) if (run_dir / 'status.json').exists() else {}
    stats, samples = {}, {}
    for model in tqdm(cfg['models'], desc='Post-procesamiento'):
        f = run_dir / 'chains' / f'chain_{model}.h5'
        if not f.exists():
            continue
        smp, logp, info = load_samples(f, model, cfg)
        st = summarize(model, cfg, smp, logp)
        st['chain'], st['converged'] = info, status.get(model, {}).get('converged')
        stats[model], samples[model] = st, smp
        np.savez(run_dir / 'samples' / f'samples_{model}.npz', **smp, logp=logp)
        (run_dir / 'stats' / f'stats_{model}.json').write_text(json.dumps(st, indent=2))
        parts = ', '.join(f"{k[5:]} = {v:.2f}" for k, v in st['chi2_parts_best'].items() if v)
        log(f"\n--- {model}: chi2_min = {st['chi2_min']:.2f} ({parts}), dof = {st['dof']}, tau = {info['tau']}, "
            f"N = {info['n_samples']}, convergió = {st['converged']}")
        for n, v in st['params'].items():
            log(f"   {n:8s} mediana = {v['median']:.5g}  68% = [{v['68'][0]:.5g}, {v['68'][1]:.5g}]  "
                f"95% = [{v['95'][0]:.5g}, {v['95'][1]:.5g}]  mejor ajuste = {v['best_fit']:.5g}")
    if not stats:
        log('No hay cadenas.')
        return
    (run_dir / 'stats' / 'summary.json').write_text(json.dumps(stats, indent=2))
    latex_table(stats, cfg, run_dir / 'tables' / 'constraints_sncc.tex')
    bname = 'log10b' if cfg['log_b'] else 'b'
    clip = {'Om': tuple(cfg['om_range']), 'h': tuple(cfg['h_range']), 'log10b': tuple(np.log10(cfg['b_range'])),
            'b': (0.0, cfg['b_range'][1]), 'M': M_RANGE, 'omega_b': WB_RANGE}
    params = ([bname] if 'hs' in samples else []) + ['Om', 'h', 'H0'] + \
             (['M'] if 'sn' in cfg['datasets'] else []) + ['omega_b']
    sets = []
    if 'lcdm' in samples:
        sets.append((samples['lcdm'], M.LCDM_COLOR, r'$\Lambda$CDM', '-'))
    if 'hs' in samples:
        sets.append((samples['hs'], M.MODE_COLORS[0], 'HS', '--'))
    M.triangle_plot(sets, params, run_dir / 'figures' / 'triangle_with_lcdm', clip, ref=M.PLANCK18)
    if 'hs' in samples:
        M.triangle_plot([s for s in sets if s[2] == 'HS'], params, run_dir / 'figures' / 'triangle_hs', clip,
                        ref=M.PLANCK18)
    hubble_residuals_plot(stats, cfg, run_dir / 'figures' / 'hubble_residuals')
    log(f'\nResultados en {run_dir}')


# =============================================================================
# Tests y main
# =============================================================================
def run_tests():
    print(f'Datos: {SN.N_SN} SNe (Pantheon+, zHD > 0.01, sin SH0ES), {CC.N_CC} cronómetros, {BAO.N_BAO} BAO')
    # distancias LCDM contra una integración independiente (quad)
    from scipy.integrate import quad
    Om, h = 0.3, 0.68
    Or = M.OMEGA_R_H2 / h**2
    for z in [0.1, 1.0, 2.26]:
        dm_ref = M.C_KMS / (100 * h) * quad(lambda x: 1 / np.sqrt(Or * (1 + x)**4 + Om * (1 + x)**3 + 1 - Om - Or), 0, z)[0]
        print(f"  D_M(z={z}) LCDM: {DIST.D_M(z, Om, h, 0, 'lcdm'):.4f} Mpc vs quad {dm_ref:.4f} Mpc")
    print(f'  r_d: interpolación vs CLASS directo, max |error relativo| = {BAO.rd_check(10):.1e}')
    cfg = {'datasets': ['sn', 'cc', 'bao'], 'log_b': True, 'om_gauss': None, 'h_gauss': None, 'wb_prior': 'bbn',
           'om_range': (0.1, 0.45), 'h_range': (0.55, 0.85), 'b_range': B_RANGE_DEFAULT}
    for model, lb in [('lcdm', None), ('hs', -6.0), ('hs', -3.0), ('hs', -1.0), ('hs', -0.1)]:
        set_settings(model, cfg)
        th = [0.3, 0.68] + ([] if model == 'lcdm' else [lb]) + [-19.40, 0.02218]
        chi2_terms(np.array(th))
        t0 = time.time()
        for _ in range(5):
            t = chi2_terms(np.array(th))
        print(f"  {model:4s} log10b={lb}: chi2 SN = {t['chi2_sn']:.2f}, CC = {t['chi2_cc']:.2f}, BAO = {t['chi2_bao']:.2f}, "
              f"H0 = {t['H0']:.2f}, r_d = {t['rd']:.2f}  ({(time.time() - t0) / 5 * 1e3:.1f} ms/eval)")


def main():
    global _LOG
    ap = argparse.ArgumentParser(description='MCMC con Pantheon+ (sin SH0ES) + cronómetros [+ BAO], LCDM y Hu-Sawicki.')
    ap.add_argument('--root', default=str(ROOT_DEFAULT))
    ap.add_argument('--datasets', nargs='+', choices=['sn', 'cc', 'bao'], default=['sn', 'cc'])
    ap.add_argument('--models', nargs='+', choices=['lcdm', 'hs'], default=['lcdm', 'hs'])
    ap.add_argument('--b-prior', choices=['log', 'uniform'], default='log')
    ap.add_argument('--b-range', type=float, nargs=2, default=list(B_RANGE_DEFAULT))
    ap.add_argument('--prior-range', choices=list(PRIOR_PRESETS), default='default',
                    help="Omega_m y h planos: 'default' (0.1-0.45, 0.55-0.85) o 'large' (0.05-0.95, 0.4-1.0)")
    ap.add_argument('--om-range', type=float, nargs=2, default=None)
    ap.add_argument('--h-range', type=float, nargs=2, default=None)
    ap.add_argument('--om-prior', choices=['flat', 'planck'], default='flat')
    ap.add_argument('--h-prior', choices=['flat', 'planck'], default='flat')
    ap.add_argument('--wb-prior', choices=['bbn', 'flat'], default='bbn',
                    help=f'omega_b: gaussiano de BBN {WB_BBN[0]} +- {WB_BBN[1]} (defecto) o plano en {WB_RANGE}')
    ap.add_argument('--nwalkers', type=int, default=40)
    ap.add_argument('--nsteps', type=int, default=20000)
    ap.add_argument('--check-every', type=int, default=200)
    ap.add_argument('--tau-factor', type=float, default=50.0)
    ap.add_argument('--ncores', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--label', default='')
    ap.add_argument('--resume', metavar='vN')
    ap.add_argument('--plots-only', nargs='?', const='latest', metavar='vN')
    ap.add_argument('--quick', action='store_true', help='cadenas cortas en ROOT/quick_test (prueba del pipeline)')
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()
    preset = PRIOR_PRESETS[args.prior_range]
    args.om_range = list(args.om_range) if args.om_range is not None else list(preset['om_range'])
    args.h_range = list(args.h_range) if args.h_range is not None else list(preset['h_range'])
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
        cfg = json.loads((run_dir / 'config.json').read_text())['settings']
        cfg['ncores'] = args.ncores
        cfg['nsteps'] = max(cfg['nsteps'], args.nsteps)   # permite extender cadenas: --resume vN --nsteps 40000
        _LOG = run_dir / 'log.txt'
        log(f'\n##### Retomando {run_dir} ({datetime.now().isoformat(timespec="seconds")}) #####')
    else:
        cfg = {'datasets': args.datasets, 'models': args.models, 'log_b': args.b_prior == 'log',
               'b_range': args.b_range, 'prior_range': args.prior_range, 'om_range': args.om_range,
               'h_range': args.h_range, 'wb_prior': args.wb_prior,
               'om_gauss': list(M.OM_PLANCK) if args.om_prior == 'planck' else None,
               'h_gauss': list(M.H_PLANCK) if args.h_prior == 'planck' else None,
               'nwalkers': args.nwalkers, 'nsteps': args.nsteps, 'check_every': args.check_every,
               'tau_factor': args.tau_factor, 'seed': args.seed, 'ncores': args.ncores, 'label': args.label,
               'quick': args.quick}
        if args.quick:
            cfg.update({'nwalkers': 16, 'nsteps': 100, 'check_every': 50})
            run_dir = root / 'quick_test'
            shutil.rmtree(run_dir, ignore_errors=True)
        else:
            run_dir = M.new_version_dir(root)
        for sub in SUBDIRS:
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        info = {'created': datetime.now().isoformat(timespec='seconds'), 'command': ' '.join(sys.argv),
                'git_commit': M._git_commit(), 'settings': cfg,
                'priors': {'M': M_RANGE, 'omega_b_range': WB_RANGE, 'omega_b_bbn': WB_BBN,
                           'omega_cdm_min': WC_MIN},
                'data': {'sn': {'files': [str(SN.DAT_FILE), str(SN.COV_FILE)], 'selection': f'zHD > {SN.Z_MIN}',
                                'N': SN.N_SN, 'covariance': 'STAT+SYS, sin SH0ES'},
                         'cc': {'N': CC.N_CC}, 'bao': {'N': BAO.N_BAO, 'table': BAO.BAO_TABLE}},
                'physics': {'Omega_r_h2': M.OMEGA_R_H2, 'z_ini_HS': M.Z_INI_HS,
                            'b_lcdm_background_below': M.B_BG_SWITCH, 'rd_grid': str(BAO.RD_CACHE)}}
        (run_dir / 'config.json').write_text(json.dumps(info, indent=2))
        _LOG = run_dir / 'log.txt'
        log(f"##### Corrida SN+CC {run_dir.name} ({info['created']}): datos {cfg['datasets']} #####")

    status = json.loads((run_dir / 'status.json').read_text()) if (run_dir / 'status.json').exists() else {}
    for model in tqdm(cfg['models'], desc='Cadenas', position=0):
        extend = args.resume and args.nsteps > status.get(model, {}).get('iterations', 0) and args.nsteps != 20000
        if args.resume and status.get(model, {}).get('converged') and not extend:
            continue
        run_chain(model, cfg, run_dir, resume=bool(args.resume))
    postprocess(run_dir)


if __name__ == '__main__':
    main()
