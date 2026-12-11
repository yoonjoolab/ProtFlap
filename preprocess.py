#!/usr/bin/env python3
import argparse
import base64
import contextlib
import csv
import itertools
import json
import shlex
import string
import os
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import numpy as np
import os
import re
import math
import warnings
import collections

import torch
from torch.utils.checkpoint import checkpoint

# Optional torch.compile wrapper shared by all kernels.
_ENABLED = os.getenv("PREPROCESS_COMPILE", "1").strip().lower() not in ("0", "false", "no", "off")
_KERNELS, _WARNED = [], False

def set_enabled(flag):
    global _ENABLED
    _ENABLED = bool(flag)

def enabled():
    return _ENABLED

class Kernel:
    def __init__(self, fn, name=None, dynamic=True, register=True):
        self.fn, self.name, self.dynamic = fn, name or fn.__name__, dynamic
        self.compiled = self.failed = None
        if register:
            _KERNELS.append(self)

    def __call__(self, *args, **kwargs):
        global _WARNED
        if _ENABLED and self.failed is None:
            try:
                if self.compiled is None:
                    self.compiled = torch.compile(self.fn, dynamic=self.dynamic)
                return self.compiled(*args, **kwargs)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                msg = next((s.strip() for s in str(exc).splitlines() if s.strip()), "")
                self.failed = f"{type(exc).__name__}: {msg[:200]}"
                if not _WARNED:
                    warnings.warn(f"torch.compile failed; using ordinary PyTorch ({self.failed})")
                    _WARNED = True
        return self.fn(*args, **kwargs)

    @property
    def state(self):
        if self.failed:
            return "plain PyTorch (compile failed)"
        if not _ENABLED:
            return "plain PyTorch (compilation off)"
        return "compiled" if self.compiled is not None else "not used yet"

def status():
    return {k.name: k.state for k in _KERNELS}


# ===== Tiled pairwise vdW and charge implementation =====
"""van der Waals and charge-charge energy over all atom pairs, in tiles.

Every pair (i, k) is computed once: the N x N pair table is covered by tiles on
and above the diagonal, and each tile's values serve both atoms. Pair
parameters come from per-atom values inside the tile (combining rules), so
memory grows with tile size x N, not N x N.

    E_vdw = eps_ik ((R_ik/r)^12 - 2 (R_ik/r)^6)     only if both atoms have a vdW site
    E_chg = electric / dielectric * q_i q_k / r
    1-2, 1-3 pairs: left out;  1-4 pairs: E_vdw / vdw-14-scale, E_chg / chg-14-scale

Energy and gradient are computed together, with the gradient written out
(dE/dx_i = sum_k (dE/dr / r)_ik (x_i - x_k)), so autograd stores nothing.
With precision="mixed" the same terms are computed by mixed.nonbonded.
"""
def tile_size(n, device="cpu"):
    """Rows per tile. On a GPU 2048 was fastest from 642 to 12,312 atoms (RTX 3060:
    1CRN, 2LZM, 1DUZ); a protein smaller than that is one tile. On a CPU smaller tiles
    stay in cache. PREPROCESS_TILE overrides it."""
    env = os.environ.get("PREPROCESS_TILE")
    if env:
        return max(16, int(env))
    return 2048 if str(device).startswith("cuda") else 512


def _pair_core(r2, rm_i, rm_k, ep_i, ep_k, ac_i, ac_k, q_i, q_k, kq, arith, geom):
    """vdW and charge energy and (dE/dr)/r for a block of pairs (broadcast)."""
    R = (rm_i + rm_k) if arith else 2.0 * torch.sqrt(rm_i * rm_k)
    e = torch.sqrt(ep_i * ep_k) if geom else 0.5 * (ep_i + ep_k)
    e = e * (ac_i * ac_k)
    inv2 = 1.0 / r2
    p6 = (R * R * inv2) ** 3
    ev = e * (p6 * p6 - 2.0 * p6)
    rinv = torch.sqrt(inv2)
    ec = kq * (q_i * q_k) * rinv
    cv = -12.0 * e * (p6 * p6 - p6) * inv2
    cc = -ec * inv2
    return ev, ec, cv, cc


def _r2d(xa, xb):
    """Squared distances from coordinate differences (accurate also for close pairs,
    unlike |a|^2 + |b|^2 - 2 a.b)."""
    d0 = xa[:, None, 0] - xb[None, :, 0]
    d1 = xa[:, None, 1] - xb[None, :, 1]
    d2 = xa[:, None, 2] - xb[None, :, 2]
    return d0 * d0 + d1 * d1 + d2 * d2


def _k_tile(xa, xb, code, rm_b, rm, ep_b, ep, ac_b, ac, q_b, q, rows, cols, kq, v14, c14,
            arith, geom, need):
    """vdW + charge for a tile. Pairs Tinker leaves out (code 1: 1-2, 1-3) are masked and
    1-4 pairs (code 2) scaled here, inside the tile, never summed and subtracted later:
    two atoms 0.03 Å apart would otherwise give terms of 1e30 and wipe out the sum."""
    r2 = _r2d(xa, xb)
    use = cols[None, :] != rows[:, None]
    if code is not None:
        use = use & (code != 1)
    r2 = torch.where(use, r2, torch.ones_like(r2))
    ev, ec, cv, cc = _pair_core(r2, rm_b[:, None], rm[None, :], ep_b[:, None], ep[None, :],
                                ac_b[:, None], ac[None, :], q_b[:, None], q[None, :], kq, arith, geom)
    if code is not None:
        s14 = code == 2
        ev = torch.where(s14, ev * v14, ev)
        cv = torch.where(s14, cv * v14, cv)
        ec = torch.where(s14, ec * c14, ec)
        cc = torch.where(s14, cc * c14, cc)
    z = torch.zeros_like(r2)
    ev = torch.where(use, ev, z)
    ec = torch.where(use, ec, z)
    if not need:
        return ev.sum(), ec.sum(), ev.sum(dim=1), ec.sum(dim=1), ev.sum(dim=0), ec.sum(dim=0)
    C = torch.where(use, cv + cc, z)
    return ev.sum(), ec.sum(), C


_TILE = Kernel(_k_tile, "vdw_charge_tile")


def _run(*args):
    return _TILE(*args)


def tiles(n, b):
    for lo in range(0, n, b):
        for jlo in range(lo, n, b):
            yield lo, min(lo + b, n), jlo, min(jlo + b, n)


class _TiledFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, model, kq):
        e, g = model.energy_grad(x.detach(), kq, need_grad=x.requires_grad)
        ctx.save_for_backward(g if g is not None else x.new_zeros(()))
        return e

    @staticmethod
    def backward(ctx, ge):
        g, = ctx.saved_tensors
        return ge * g, None, None


class TiledPairs:
    """Drop-in for DensePairs: same energies, memory linear in N."""

    def __init__(self, structure, params, sep, device="cpu", dtype=torch.float64, tile=None,
                 codes=None, tc=None):
        n = structure.n
        if tc is None:
            tc = TileCodes(n, sep, device)
        self.tc = tc                           # excluded / 1-4 pair codes per tile
        self.codes = codes                     # mixed precision when given (the same TileCodes)
        self.n, self.tile = n, tile or tile_size(n, device)
        self.device, self.dtype = device, dtype
        rmin, eps, q = [], [], []
        for i in range(n):
            r, e = params.vdw_site(structure.types[i])
            rmin.append(r)
            eps.append(e)
            q.append(params.charge[structure.types[i]])
        T = lambda v: torch.tensor(v, device=device, dtype=dtype)
        self.rmin, self.eps, self.q = T(rmin), T(eps), T(q)
        self.act = (self.rmin != 0.0).to(dtype)               # no vdW site, as kvdw.f
        rrule, erule = params.vdw_rule()
        self.arith, self.geom = rrule != "GEOMETRIC", erule == "GEOMETRIC"

        # excluded (1-2, 1-3) and scaled (1-4) pairs, i < k: for the interaction counts
        v14 = 1.0 / params.consts["vdw-14-scale"]
        c14 = 1.0 / params.consts["chg-14-scale"]
        self.v14, self.c14 = v14, c14
        f32 = lambda t: t.to(torch.float32)
        self.m32 = dict(rmin=f32(self.rmin), eps=f32(self.eps), act=f32(self.act), q=f32(self.q))
        ci, ck, fv, fc = [], [], [], []
        for i in range(n):
            for k, d in sep[i].items():
                if k <= i or d < 1 or d > 3:
                    continue
                ci.append(i)
                ck.append(k)
                fv.append(-1.0 if d < 3 else v14 - 1.0)
                fc.append(-1.0 if d < 3 else c14 - 1.0)

        # interaction counts, as Tinker reports them
        act = [r != 0.0 for r in rmin]
        chg = [v != 0.0 for v in q]
        na, nq = sum(act), sum(chg)
        near_v = sum(1 for i, k, f in zip(ci, ck, fv) if f == -1.0 and act[i] and act[k])
        near_q = sum(1 for i, k, f in zip(ci, ck, fc) if f == -1.0 and chg[i] and chg[k])
        self.nvdw = na * (na - 1) // 2 - near_v
        self.nchg = nq * (nq - 1) // 2 - near_q

    # ------------------------------------------------------------------
    def _args(self, x, cols, lo, hi, jlo, jhi, cmap):
        sl, sk = slice(lo, hi), slice(jlo, jhi)
        return (x[sl], x[sk], cmap.get((lo, jlo)), self.rmin[sl], self.rmin[sk], self.eps[sl],
                self.eps[sk], self.act[sl], self.act[sk], self.q[sl], self.q[sk], cols[sl], cols[sk])

    def _tail(self, kq, need):
        return (kq, self.v14, self.c14, self.arith, self.geom, need)

    @torch.no_grad()
    def energy_parts(self, x, kq):
        """(E_vdw, E_chg) as tensors."""
        if self.codes is not None:
            ev, ec, _ = nonbonded(self, self.codes, x, kq, need_grad=False)
            return ev, ec
        cols = torch.arange(self.n, device=x.device)
        cmap = self.tc.get(self.tile)
        ev = x.new_zeros(())
        ec = x.new_zeros(())
        for lo, hi, jlo, jhi in tiles(self.n, self.tile):
            v, c = _run(*self._args(x, cols, lo, hi, jlo, jhi, cmap), *self._tail(kq, False))[:2]
            w = 0.5 if lo == jlo else 1.0
            ev, ec = ev + w * v, ec + w * c
        return ev, ec

    @torch.no_grad()
    def energy_grad(self, x, kq, need_grad=True):
        if self.codes is not None:
            ev, ec, g = nonbonded(self, self.codes, x, kq, need_grad)
            return ev + ec, g
        if not need_grad:
            ev, ec = self.energy_parts(x, kq)
            return ev + ec, None
        cols = torch.arange(self.n, device=x.device)
        cmap = self.tc.get(self.tile)
        e = x.new_zeros(())
        g = torch.zeros_like(x)
        for lo, hi, jlo, jhi in tiles(self.n, self.tile):
            v, c, C = _run(*self._args(x, cols, lo, hi, jlo, jhi, cmap), *self._tail(kq, True))
            xi, xk = x[lo:hi], x[jlo:jhi]
            if lo == jlo:                  # diagonal tile: both orders inside the tile
                e = e + 0.5 * (v + c)
                g[lo:hi] += xi * C.sum(dim=1, keepdim=True) - C @ xi
            else:
                e = e + v + c
                g[lo:hi] += xi * C.sum(dim=1, keepdim=True) - C @ xk
                g[jlo:jhi] += xk * C.sum(dim=0)[:, None] - C.T @ xi
        return e, g

    # ---- the DensePairs interface ----------------------------------------
    def total(self, x, electric, dielectric):
        return _TiledFn.apply(x, self, electric / dielectric)

    def energy(self, x, electric, dielectric):
        return self.energy_parts(x.detach(), electric / dielectric)

    @torch.no_grad()
    def atom_shares(self, x, kq):
        """Per-atom vdW and charge energies (half of each pair to each atom), double precision."""
        cols = torch.arange(self.n, device=x.device)
        cmap = self.tc.get(self.tile)
        av = torch.zeros(self.n, device=x.device, dtype=x.dtype)
        ac = torch.zeros_like(av)
        for lo, hi, jlo, jhi in tiles(self.n, self.tile):
            _, _, vr, cr, vc, cc = _run(*self._args(x, cols, lo, hi, jlo, jhi, cmap),
                                         *self._tail(kq, False))
            av[lo:hi] += 0.5 * vr
            ac[lo:hi] += 0.5 * cr
            if lo != jlo:
                av[jlo:jhi] += 0.5 * vc
                ac[jlo:jhi] += 0.5 * cc
        return av, ac

    @torch.no_grad()
    def interaction(self, x, kq, a, b):
        """vdW and charge energy between atom groups a and b (0/1 vectors), double precision."""
        cols = torch.arange(self.n, device=x.device)
        cmap = self.tc.get(self.tile)
        ev = ec = 0.0
        for lo, hi, jlo, jhi in tiles(self.n, self.tile):
            r2 = _r2d(x[lo:hi], x[jlo:jhi])
            use = cols[jlo:jhi][None, :] != cols[lo:hi][:, None]
            code = cmap.get((lo, jlo))
            if code is not None:
                use = use & (code != 1)
            r2 = torch.where(use, r2, torch.ones_like(r2))
            v, c, _, _ = _pair_core(r2, self.rmin[lo:hi, None], self.rmin[None, jlo:jhi],
                                    self.eps[lo:hi, None], self.eps[None, jlo:jhi],
                                    self.act[lo:hi, None], self.act[None, jlo:jhi],
                                    self.q[lo:hi, None], self.q[None, jlo:jhi], kq,
                                    self.arith, self.geom)
            if code is not None:
                v = torch.where(code == 2, v * self.v14, v)
                c = torch.where(code == 2, c * self.c14, c)
            w = a[lo:hi, None] * b[None, jlo:jhi] + b[lo:hi, None] * a[None, jlo:jhi]
            w = torch.where(use, w, torch.zeros_like(w)) * (0.5 if lo == jlo else 1.0)
            ev += (v * w).sum().item()
            ec += (c * w).sum().item()
        return ev, ec
# ===== Mixed-precision vdW, charge and generalized-Born implementation =====
"""Mixed precision for the pair terms (precision="mixed").

The per-pair arithmetic of van der Waals, charge-charge and generalized Born
(distances, powers, exponentials, square roots) runs in single precision;
everything else stays in double precision: coordinates, Born radii, every
total and gradient, the bonded terms, the hydrophobic PMF (its exposure switch,
a tanh with slope 100, is too steep for single precision) and the minimizer.
This is the usual GPU arrangement (Tinker9 and OpenMM "mixed").
"""

F32 = torch.float32


def split(x):
    """x (double) -> (hi, lo) in single precision with hi + lo = x to ~1e-14."""
    hi = x.to(F32)
    return hi, (x - hi.to(x.dtype)).to(F32)


def _diff(ah, al, bh, bl):
    d0 = (ah[:, None, 0] - bh[None, :, 0]) + (al[:, None, 0] - bl[None, :, 0])
    d1 = (ah[:, None, 1] - bh[None, :, 1]) + (al[:, None, 1] - bl[None, :, 1])
    d2 = (ah[:, None, 2] - bh[None, :, 2]) + (al[:, None, 2] - bl[None, :, 2])
    return d0, d1, d2


def _gsums(C, d0, d1, d2):
    """Row sums sum_k C d_ik and column sums sum_i C d_ik of the three components."""
    c0, c1, c2 = C * d0, C * d1, C * d2
    return (c0.sum(dim=1), c1.sum(dim=1), c2.sum(dim=1),
            c0.sum(dim=0), c1.sum(dim=0), c2.sum(dim=0))


class TileCodes:
    """Per-pair codes for the tiles that contain excluded or scaled pairs:
    0 normal, 1 left out (1-2, 1-3), 2 scaled (1-4). Other tiles have none."""

    def __init__(self, n, sep, device):
        ci, ck, code = [], [], []
        for i in range(n):
            for k, d in sep[i].items():
                if k > i and 1 <= d <= 3:
                    ci.append(i)
                    ck.append(k)
                    code.append(1 if d < 3 else 2)
        self.n, self.device = n, device
        self.ci = torch.tensor(ci, dtype=torch.long)
        self.ck = torch.tensor(ck, dtype=torch.long)
        self.code = torch.tensor(code, dtype=torch.int8)
        self._tile, self._codes = None, None

    def get(self, tile):
        """{(lo, jlo): int8 tile} for this tile size (cached for the last size)."""
        if tile == self._tile:
            return self._codes
        n, out = self.n, {}
        bi, bk = self.ci // tile, self.ck // tile
        for a, b in torch.unique(torch.stack([bi, bk], dim=1), dim=0).tolist():
            lo, jlo = a * tile, b * tile
            m = torch.zeros(min(lo + tile, n) - lo, min(jlo + tile, n) - jlo, dtype=torch.int8)
            sel = (bi == a) & (bk == b)
            i, k, c = self.ci[sel], self.ck[sel], self.code[sel]
            m[i - lo, k - jlo] = c
            if a == b:
                m[k - lo, i - jlo] = c
            out[(lo, jlo)] = m.to(self.device)
        self._tile, self._codes = tile, out
        return out


# ---- kernels ---------------------------------------------------------------

def split_charge(q):
    """Charge q (double) -> (q1, q2): q1 keeps 12 significant bits, so q1_i q1_k is
    exact in single precision, and q2 = q - q1 is the small rest.

    Charges take few distinct values, so a rounded q_i q_k would carry the same
    rounding error into thousands of pairs and bias the large, cancelling charge
    sums. Multiplying each exact piece by the distance term instead (see _qr)
    leaves only rounding that varies from pair to pair."""
    m, e = torch.frexp(q)
    q1 = torch.ldexp(torch.round(torch.ldexp(m, torch.full_like(e, 12))), e - 12)
    return q1.to(F32), (q - q1).to(F32)


def _qr(q1_b, q2_b, q1, q2, rinv):
    """q_i q_k * rinv without a rounded charge product."""
    p1 = q1_b[:, None] * q1[None, :]                                    # exact
    p2 = q1_b[:, None] * q2[None, :] + q2_b[:, None] * q1[None, :]      # small
    return p1 * rinv + p2 * rinv


def _k_nb(ah, al, bh, bl, code, rm_b, rm, ep_b, ep, ac_b, ac, qh_b, ql_b, qh, ql, rows, cols,
          v14, c14, arith, geom):
    """vdW + charge for a tile: row sums of E_vdw and E_chg, and gradient sums."""
    d0, d1, d2 = _diff(ah, al, bh, bl)
    r2 = d0 * d0 + d1 * d1 + d2 * d2
    use = cols[None, :] != rows[:, None]
    if code is not None:
        use = use & (code != 1)
    r2 = torch.where(use, r2, torch.ones_like(r2))
    R = (rm_b[:, None] + rm[None, :]) if arith else 2.0 * torch.sqrt(rm_b[:, None] * rm[None, :])
    e = torch.sqrt(ep_b[:, None] * ep[None, :]) if geom else 0.5 * (ep_b[:, None] + ep[None, :])
    e = e * (ac_b[:, None] * ac[None, :])
    if code is not None:
        s14 = code == 2
        e = torch.where(s14, e * v14, e)
    inv2 = 1.0 / r2
    p6 = (R * R * inv2) ** 3
    ev = e * (p6 * p6 - 2.0 * p6)
    ec = _qr(qh_b, ql_b, qh, ql, torch.sqrt(inv2))   # charges carry sqrt(electric/dielectric)
    if code is not None:
        ec = torch.where(s14, ec * c14, ec)
    C = (-12.0 * e * (p6 * p6 - p6) - ec) * inv2
    z = torch.zeros_like(r2)
    ev = torch.where(use, ev, z)
    ec = torch.where(use, ec, z)
    C = torch.where(use, C, z)
    return (ev.sum(dim=1), ec.sum(dim=1)) + _gsums(C, d0, d1, d2)


P1, P2, P3, P4, P5 = 0.073, 0.921, 6.211, 15.236, 1.254


def _still(r2, rv2):
    """Still pair term T = P4 ccf / r^4 and dT/dr2, exact ccf."""
    ratio = r2 / rv2
    th = ratio * (math.pi * P5)
    term = 0.5 * (1.0 - torch.cos(th))
    far = ratio > 1.0 / P5
    ccf = torch.where(far, torch.ones_like(r2), term * term)
    dccf = torch.where(far, torch.zeros_like(r2), term * torch.sin(th) * (math.pi * P5) / rv2)
    inv2 = 1.0 / r2
    inv4 = inv2 * inv2
    return P4 * ccf * inv4, P4 * (dccf - 2.0 * ccf * inv2) * inv4


def _born_use(ah, al, bh, bl, code, rows, cols):
    d0, d1, d2 = _diff(ah, al, bh, bl)
    r2 = d0 * d0 + d1 * d1 + d2 * d2
    use = cols[None, :] != rows[:, None]
    if code is not None:
        use = use & (code != 1)
    return d0, d1, d2, torch.where(use, r2, torch.ones_like(r2)), use


def _k_born(ah, al, bh, bl, code, rs_b, rs, v_b, v, rows, cols):
    """Born-radius sums for a tile: sum_k v_k T_ik (rows), sum_i v_i T_ik (columns)."""
    _, _, _, r2, use = _born_use(ah, al, bh, bl, code, rows, cols)
    rv = rs_b[:, None] + rs[None, :]
    t, _ = _still(r2, rv * rv)
    t = torch.where(use, t, torch.zeros_like(t))
    return (t * v[None, :]).sum(dim=1), (t * v_b[:, None]).sum(dim=0)


def _k_chain(ah, al, bh, bl, code, rs_b, rs, v_b, v, w_b, w, rows, cols):
    """Gradient through the Born radii: C = 2 dT/dr2 (w_i v_k + v_i w_k)."""
    d0, d1, d2, r2, use = _born_use(ah, al, bh, bl, code, rows, cols)
    rv = rs_b[:, None] + rs[None, :]
    _, dt = _still(r2, rv * rv)
    C = 2.0 * dt * (w_b[:, None] * v[None, :] + v_b[:, None] * w[None, :])
    C = torch.where(use, C, torch.zeros_like(C))
    return _gsums(C, d0, d1, d2)


def _k_gb(ah, al, bh, bl, ib_b, ib, b_b, b, qh_b, ql_b, qh, ql, c):
    """GB pair sums for a tile (self pairs included): rows of M = q_i q_k / F,
    gradient sums, and dE/db for rows and columns."""
    d0, d1, d2 = _diff(ah, al, bh, bl)
    r2 = d0 * d0 + d1 * d1 + d2 * d2
    ibb = ib_b[:, None] * ib[None, :]
    y = 0.25 * r2 * ibb
    D = torch.exp(-y)
    rs = 1.0 / torch.sqrt(r2 + D / ibb)
    M = _qr(qh_b, ql_b, qh, ql, rs)
    h = 0.5 * M * rs * rs
    C = (-2.0 * c) * h * (1.0 - 0.25 * D)
    H = (-c) * h * D * (1.0 + y)
    return (M.sum(dim=1),) + _gsums(C, d0, d1, d2) + ((H * b[None, :]).sum(dim=1),
                                                      (H * b_b[:, None]).sum(dim=0))


_RAW = {"nb": _k_nb, "born": _k_born, "chain": _k_chain, "gb": _k_gb}
_K = {name: Kernel(fn, "mixed_" + name) for name, fn in _RAW.items()}


def run(name, *args):
    return _K[name](*args)


def _add_rows(out, idx, parts):
    """out[idx] += stack(parts) in double precision."""
    out[idx] += torch.stack(parts, dim=1).to(out.dtype)


# ---- the three pair terms ---------------------------------------------------

@torch.no_grad()
def nonbonded(tp, codes, x, kq, need_grad=True):
    """(E_vdw + E_chg, gradient) for a TiledPairs model, mixed precision."""
    n = tp.n
    xh, xl = split(x)
    cols = torch.arange(n, device=x.device)
    m = tp.m32
    qh, ql = split_charge(tp.q * math.sqrt(kq))
    cmap = codes.get(tp.tile)
    ev = x.new_zeros(())
    ec = x.new_zeros(())
    g = torch.zeros_like(x) if need_grad else None
    for lo, hi, jlo, jhi in tiles(n, tp.tile):
        a, b = slice(lo, hi), slice(jlo, jhi)
        out = run("nb", xh[a], xl[a], xh[b], xl[b], cmap.get((lo, jlo)),
                  m["rmin"][a], m["rmin"][b], m["eps"][a], m["eps"][b], m["act"][a], m["act"][b],
                  qh[a], ql[a], qh[b], ql[b], cols[a], cols[b], tp.v14, tp.c14, tp.arith, tp.geom)
        w = 0.5 if lo == jlo else 1.0
        ev = ev + w * out[0].to(x.dtype).sum()
        ec = ec + w * out[1].to(x.dtype).sum()
        if need_grad:
            _add_rows(g, a, out[2:5])
            if lo != jlo:
                _add_rows(g, b, [-t for t in out[5:8]])
    return ev, ec, g


@torch.no_grad()
def gb(sv, codes, x, need_grad=True):
    """(E_GB, gradient) for a GBHPMF model, mixed precision."""
    m = sv.m32
    n = x.shape[0]
    kappa = 0.5 * sv.electric
    c = -sv.electric * (1.0 - 1.0 / 78.3)
    xh, xl = split(x)
    cols = torch.arange(n, device=x.device)
    cmap = codes.get(sv.tile)
    G = sv.gpol.clone()
    for lo, hi, jlo, jhi in tiles(n, sv.tile):
        a, b = slice(lo, hi), slice(jlo, jhi)
        gi, gk = run("born", xh[a], xl[a], xh[b], xl[b], cmap.get((lo, jlo)),
                     m["rsolv"][a], m["rsolv"][b], m["vsolv"][a], m["vsolv"][b], cols[a], cols[b])
        G[a] += gi.to(x.dtype)
        if lo != jlo:
            G[b] += gk.to(x.dtype)
    braw = -kappa / G
    clip = (braw < 0) | (braw > 500.0)
    b_all = torch.where(clip, torch.full_like(braw, 500.0), braw)
    ion = sv.ion
    bi = b_all[ion]
    b32, ib32 = bi.to(F32), (1.0 / bi).to(F32)
    qh, ql = split_charge(sv.q)
    ih, il = xh[ion], xl[ion]
    ni = len(ion)
    e = x.new_zeros(())
    grad = torch.zeros_like(x) if need_grad else None
    dEdb = torch.zeros_like(bi)
    for lo, hi, jlo, jhi in tiles(ni, sv.tile):
        a, b = slice(lo, hi), slice(jlo, jhi)
        out = run("gb", ih[a], il[a], ih[b], il[b], ib32[a], ib32[b], b32[a], b32[b],
                  qh[a], ql[a], qh[b], ql[b], c)
        e = e + (1.0 if lo == jlo else 2.0) * out[0].to(x.dtype).sum()
        if need_grad:
            _add_rows(grad, ion[a], out[1:4])
            dEdb[a] += out[7].to(x.dtype)
            if lo != jlo:
                _add_rows(grad, ion[b], [-t for t in out[4:7]])
                dEdb[b] += out[8].to(x.dtype)
    e = 0.5 * c * e
    if not need_grad:
        return e, None
    wv = torch.zeros_like(G)
    wv[ion] = dEdb * bi * bi / kappa
    w32 = wv.to(F32)
    for lo, hi, jlo, jhi in tiles(n, sv.tile):
        a, b = slice(lo, hi), slice(jlo, jhi)
        out = run("chain", xh[a], xl[a], xh[b], xl[b], cmap.get((lo, jlo)),
                  m["rsolv"][a], m["rsolv"][b], m["vsolv"][a], m["vsolv"][b],
                  w32[a], w32[b], cols[a], cols[b])
        _add_rows(grad, a, out[0:3])
        if lo != jlo:
            _add_rows(grad, b, [-t for t in out[3:6]])
    return e, grad

# ============================================================================
# Tinker .prm parameter-file reader and supported-force-field validation
# ============================================================================

RADIAN = 57.29577951308232088
TWOSIX = 1.122462048309372981  # 2**(1/6): sigma -> R-min

STRING_KEYS = (
    "forcefield", "vdwindex", "vdwtype", "radiusrule", "radiustype",
    "radiussize", "epsilonrule",
)

DEFAULTS = {
    "vdw-14-scale": 1.0,
    "chg-14-scale": 1.0,
    "electric": 332.063713,
    "dielectric": 1.0,
    "bondunit": 1.0,
    "bond-cubic": 0.0,
    "bond-quartic": 0.0,
    "angleunit": 1.0 / RADIAN**2,
    "angle-cubic": 0.0,
    "angle-quartic": 0.0,
    "angle-pentic": 0.0,
    "angle-sextic": 0.0,
    "torsionunit": 1.0,
    "imptorunit": 1.0,
}


class Parameters:
    def __init__(self):
        self.consts = dict(DEFAULTS)
        self.rules, self.type_class, self.atomic = {}, {}, {}
        self.bond, self.angle, self.vdw, self.charge = {}, {}, {}, {}
        self.torsion, self.imptors, self.ureybrad = {}, {}, {}

    def cls(self, atom_type):
        try:
            return self.type_class[atom_type]
        except KeyError:
            raise KeyError(f"atom type {atom_type} not in parameter file") from None

    def bond_params(self, c1, c2):
        return self.bond.get((c1, c2) if c1 <= c2 else (c2, c1))

    def angle_params(self, c1, c2, c3):
        return self.angle.get((c1, c2, c3) if c1 <= c3 else (c3, c2, c1))

    @staticmethod
    def _tors_key(c1, c2, c3, c4):
        return ((c1, c2, c3, c4) if c2 < c3 or (c2 == c3 and c1 <= c4)
                else (c4, c3, c2, c1))

    def torsion_params(self, c1, c2, c3, c4):
        k = self._tors_key(c1, c2, c3, c4)
        value = self.torsion.get(k)
        if value is not None:
            return value
        ends = ((0,) + k[1:], k[:3] + (0,))
        for key, value in self.torsion.items():
            if key in ends:
                return value
        return self.torsion.get((0, k[1], k[2], 0))

    def vdw_site(self, atom_type):
        index = self.rules.get("vdwindex", "CLASS")
        key = atom_type if index == "TYPE" else self.cls(atom_type)
        try:
            radius, epsilon = self.vdw[key]
        except KeyError:
            raise KeyError(f"no vdw parameters for {index.lower()} {key}") from None
        if self.rules.get("radiustype", "R-MIN") == "SIGMA":
            radius *= TWOSIX
        if self.rules.get("radiussize", "RADIUS") == "DIAMETER":
            radius *= 0.5
        return radius, abs(epsilon)

    def vdw_rule(self):
        return (self.rules.get("radiusrule", "ARITHMETIC"),
                self.rules.get("epsilonrule", "GEOMETRIC"))

    def __repr__(self):
        return (f"<Parameters {len(self.type_class)} types, "
                f"{len(self.bond)} bond, {len(self.angle)} angle, "
                f"{len(self.torsion)} torsion, {len(self.imptors)} imptors, "
                f"{len(self.vdw)} vdw, {len(self.charge)} charge, "
                f"ff={self.rules.get('forcefield', '?')}>")


_ATOMIC = re.compile(r'"[^"]*"\s+(\d+)\s+[\d.]+')


def _parse_prm(path):
    params = Parameters()
    with open(path) as handle:
        for raw in handle:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.split()
            keyword = fields[0].lower()

            if keyword in STRING_KEYS and len(fields) >= 2:
                params.rules[keyword] = fields[1].upper()
            elif keyword in params.consts and len(fields) >= 2:
                try:
                    params.consts[keyword] = float(fields[1])
                except ValueError:
                    pass
            elif keyword == "atom" and len(fields) >= 3:
                try:
                    atom_type = int(fields[1])
                    try:
                        params.type_class[atom_type] = int(fields[2])
                    except ValueError:
                        params.type_class[atom_type] = atom_type
                    match = _ATOMIC.search(line)
                    if match:
                        params.atomic[atom_type] = int(match.group(1))
                except ValueError:
                    pass
            elif keyword == "bond" and len(fields) >= 5:
                c1, c2 = map(int, fields[1:3])
                key = (c1, c2) if c1 <= c2 else (c2, c1)
                params.bond[key] = tuple(map(float, fields[3:5]))
            elif keyword == "angle" and len(fields) >= 6:
                c1, c2, c3 = map(int, fields[1:4])
                key = (c1, c2, c3) if c1 <= c3 else (c3, c2, c1)
                params.angle[key] = tuple(map(float, fields[4:6]))
            elif keyword == "ureybrad" and len(fields) >= 6:
                c1, c2, c3 = map(int, fields[1:4])
                key = (c1, c2, c3) if c1 <= c3 else (c3, c2, c1)
                params.ureybrad[key] = tuple(map(float, fields[4:6]))
            elif keyword == "vdw" and len(fields) >= 4:
                try:
                    params.vdw[int(fields[1])] = tuple(map(float, fields[2:4]))
                except ValueError:
                    pass
            elif keyword == "charge" and len(fields) >= 3:
                try:
                    params.charge[int(fields[1])] = float(fields[2])
                except ValueError:
                    pass
            elif keyword in ("torsion", "imptors") and len(fields) >= 5:
                classes = tuple(map(int, fields[1:5]))
                terms = [
                    (float(fields[i]), float(fields[i + 1]), int(float(fields[i + 2])))
                    for i in range(5, len(fields) - 2, 3)
                ]
                if keyword == "torsion":
                    params.torsion[Parameters._tors_key(*classes)] = terms
                else:
                    params.imptors[classes] = terms
    return params


_REQUIRED = {
    "vdwtype": ("LENNARD-JONES",),
    "vdwindex": ("CLASS", "TYPE"),
    "radiusrule": ("ARITHMETIC", "GEOMETRIC"),
    "radiustype": ("R-MIN", "SIGMA"),
    "radiussize": ("RADIUS", "DIAMETER"),
    "epsilonrule": ("GEOMETRIC",),
}
_FIXED = {
    "vdw-12-scale": 0.0, "vdw-13-scale": 0.0, "vdw-15-scale": 1.0,
    "chg-12-scale": 0.0, "chg-13-scale": 0.0, "chg-15-scale": 1.0,
    "bondunit": 1.0, "bond-cubic": 0.0, "bond-quartic": 0.0,
    "angle-cubic": 0.0, "angle-quartic": 0.0,
    "angle-pentic": 0.0, "angle-sextic": 0.0,
}
_SUPPORTED_RECORDS = {
    "atom", "biotype", "bond", "angle", "torsion", "imptors",
    "vdw", "charge", "ureybrad",
}
_UNSUPPORTED_RECORDS = {
    "bond3", "bond4", "bond5", "angle3", "angle4", "angle5", "anglep",
    "anglef", "angang", "opbend", "opdist", "improper", "torsion4",
    "torsion5", "pitors", "bitors", "strbnd", "strtors", "angtors",
    "tortors", "vdw14", "vdwpair", "vdwpr", "hbond", "dipole", "dipole3",
    "dipole4", "dipole5", "multipole", "polarize", "chgtrn", "chgflx",
    "solute", "electneg", "piatom", "pibond", "angleunit",
    "repulsion", "dispersion", "chgpen", "metal",
}


def check_supported(path):
    """Validate that the parameter file uses only implemented conventions."""
    from collections import Counter

    found, unsupported, forcefield = {}, Counter(), "unnamed"
    with open(path, errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            key = fields[0].lower()
            if key in _UNSUPPORTED_RECORDS:
                unsupported[key] += 1
            elif key == "forcefield":
                forcefield = " ".join(fields[1:])
            elif len(fields) >= 2 and key not in _SUPPORTED_RECORDS:
                found.setdefault(key, fields[1])

    problems = []
    for key, allowed in _REQUIRED.items():
        value = found.get(key, allowed[0] if key == "vdwindex" else "not set").upper()
        if value not in allowed:
            problems.append(f"{key} is {value}; this program implements {' or '.join(allowed)}")
    for key, expected in _FIXED.items():
        if key in found:
            try:
                valid = abs(float(found[key]) - expected) < 1e-9
            except ValueError:
                valid = False
            if not valid:
                problems.append(f"{key} is {found[key]}; this program assumes {expected}")
    for key, count in sorted(unsupported.items()):
        problems.append(f"{count} '{key}' record(s): this energy term is not implemented")

    if problems:
        raise ValueError(
            f"{os.path.basename(path)} ({forcefield}) is not supported:\n  "
            + "\n  ".join(problems)
            + "\n  this program currently supports the Amber and OPLS (AA, AA/L, UA) families."
        )
    return forcefield


def read_prm(path):
    """Read a Tinker .prm file after checking supported conventions."""
    check_supported(path)
    return _parse_prm(path)


# ============================================================================
# Angle/torsion lists and bond separations from molecular connectivity
# ============================================================================

def angle_list(structure):
    """Return all angle triples (i, j, k) centered on each atom j."""
    angles = []
    for j, neighbors in enumerate(structure.bonds):
        neighbors = sorted(neighbors)
        for a in range(len(neighbors)):
            for b in range(a + 1, len(neighbors)):
                angles.append((neighbors[a], j, neighbors[b]))
    return angles


def torsion_list(structure):
    """Return all bonded four-atom torsion paths (i, j, k, l)."""
    torsions = []
    for j, k in structure.bond_list():
        for i in structure.bonds[j]:
            if i == k:
                continue
            for l in structure.bonds[k]:
                if l == j or l == i:
                    continue
                torsions.append((i, j, k, l))
    return torsions


def bond_separation(structure, maxd=4):
    """Return sep[i][j] = shortest bond distance for atoms within maxd bonds."""
    separations = []
    for i in range(structure.n):
        seen = {i: 0}
        queue = collections.deque([i])
        while queue:
            atom = queue.popleft()
            if seen[atom] >= maxd:
                continue
            for neighbor in structure.bonds[atom]:
                if neighbor not in seen:
                    seen[neighbor] = seen[atom] + 1
                    queue.append(neighbor)
        separations.append(seen)
    return separations


# ============================================================================
# Improper torsions
# ============================================================================

"""Improper torsion list construction.

For each atom with exactly three bonded neighbours, test the six permutations
of the substituent classes against the improper-torsion parameter table. The
amplitude is divided by the symmetry factor (2 for any repeated classes, 6
when all three substituent classes are identical).
"""

_PERM = ((0, 1, 2), (1, 0, 2), (0, 2, 1),
         (2, 0, 1), (1, 2, 0), (2, 1, 0))


def improper_torsion_list(structure, params):
    """Return ``[(quad, amplitude, phase, period), ...]`` for improper torsions."""
    out = []
    for c in range(structure.n):
        nb = structure.bonds[c]
        if len(nb) != 3:
            continue

        atoms = (nb[0], nb[1], nb[2])
        cl = tuple(params.cls(structure.types[a]) for a in atoms)
        cc = params.cls(structure.types[c])
        pa, pb, pd = cl

        symm = 1.0
        if pa == pb or pa == pd or pb == pd:
            symm = 2.0
        if pa == pb and pa == pd:
            symm = 6.0

        found = False
        for perm in _PERM:
            key = (cl[perm[0]], cl[perm[1]], cc, cl[perm[2]])
            terms = params.imptors.get(key)
            if terms is None:
                continue
            found = True
            quad = (atoms[perm[0]], atoms[perm[1]], c, atoms[perm[2]])
            for ampl, phase, period in terms:
                out.append((quad, ampl / symm, phase, period))
        if found:
            continue

        ia, ib, id_ = atoms
        cyclic = ((ia, ib, c, id_), (ib, id_, c, ia), (id_, ia, c, ib))
        one_end = {(0, 0, cc, pa), (0, 0, cc, pb), (0, 0, cc, pd)}
        for pass_keys in (one_end, {(0, 0, cc, 0)}):
            for key, terms in params.imptors.items():
                if key in pass_keys:
                    found = True
                    for quad in cyclic:
                        for ampl, phase, period in terms:
                            out.append((quad, ampl / 3.0, phase, period))
            if found:
                break
    return out


# Compatibility with the original module's public function name.
build_improper_torsions = improper_torsion_list


def build(structure, params):
    """Compatibility entry point matching the original imptors.build API."""
    return improper_torsion_list(structure, params)

# ============================================================================
# GB-HPMF implicit solvation and ForceField integration
# The implementation below is self-contained and uses differentiable PyTorch
# expressions. It retains the energy definitions and topology exclusions of
# the supplied solvation module. The dense reference sums are intended as a
# correctness-oriented integration; see the note at the end of this section.
# ============================================================================

import math as _math

try:
    from torch.utils.checkpoint import checkpoint as _checkpoint
except ImportError:  # pragma: no cover
    _checkpoint = None

# Still GB constants
# ---- Still GB constants -------------------------------------------------
P1, P2, P3, P4, P5 = 0.073, 0.921, 6.211, 15.236, 1.254
DOFFSET = 0.09
DWATER = 78.3
BORNMAX = 500.0

# ---- HPMF constants -----------------------------------------------------
RCARBON, RWATER = 1.7, 1.4
ACSURF, SAFACT = 120.7628, 0.3516
TGRAD, TOFFSET = 100.0, 6.0
HPMFCUT = 11.0
SKIN = 1.5            # neighbour-list skin for the HPMF sums (Å)
HD = (-0.7308004860404441194, 0.2001645051578760659, -0.0905499953418473502)
HC = (3.8167879266271396155, 5.4669162286016419472, 7.1167694861385353278)
HW = (1.6858993102248638341, 1.3906405621629980285, 1.5741657341338335385)

# van der Waals radius by element (Bondi-type consensus values; 0 -> 2.0)
_VDWRAD = [
    1.20, 1.43, 2.12, 1.98, 1.91, 1.77, 1.66, 1.50, 1.46, 1.58, 2.50, 2.51,
    2.25, 2.19, 1.90, 1.89, 1.82, 1.83, 2.73, 2.62, 2.58, 2.46, 2.42, 2.45,
    2.45, 2.44, 2.40, 2.40, 2.38, 2.39, 2.32, 2.29, 1.88, 1.82, 1.86, 2.25,
    3.21, 2.84, 2.75, 2.52, 2.56, 2.45, 2.44, 2.46, 2.44, 2.15, 2.53, 2.49,
    2.43, 2.42, 2.47, 1.99, 2.04, 2.06, 3.48, 3.03, 2.98, 2.88, 2.92, 2.95,
    0.00, 2.90, 2.87, 2.83, 2.79, 2.87, 2.81, 2.83, 2.79, 2.80, 2.74, 2.63,
    2.53, 2.57, 2.49, 2.48, 2.41, 2.29, 2.32, 2.45, 2.47, 2.60, 2.54, 0.00,
    0.00, 0.00, 0.00, 0.00, 2.80, 2.93, 2.88, 2.71, 2.82, 2.81, 2.83, 3.05,
    3.40, 3.05, 2.70]


def vdw_radius(z):
    if z <= 0:
        return 0.0
    r = _VDWRAD[z - 1] if z <= len(_VDWRAD) else 0.0
    return r if r != 0.0 else 2.0


# GB radii by element (Macromodel / OPLS-AA values; hydrogens by partner)
_RSOLV = {3: 1.432, 9: 1.47, 10: 1.39, 11: 1.992, 12: 1.70, 14: 1.80, 15: 1.87,
          16: 1.775, 17: 1.735, 18: 1.70, 19: 2.123, 20: 1.817, 35: 1.90,
          36: 1.812, 37: 2.26, 53: 2.10, 54: 1.967, 55: 2.507, 56: 2.188}


def gb_radius(z, nb, zfirst):
    """z: atomic number, nb: number of bonded atoms, zfirst: atomic number
    of the lowest-numbered bonded atom (used for hydrogens)."""
    if z == 1:
        return {7: 1.15, 8: 1.05}.get(zfirst, 1.25)
    if z == 6:
        return {3: 1.875, 2: 1.825}.get(nb, 1.90)
    if z == 7:
        return {4: 1.625, 1: 1.60}.get(nb, 1.7063)
    if z == 8:
        return 1.48 if nb == 1 else 1.535
    return _RSOLV.get(z, 2.0)


class GBHPMF:
    """Setup is done once per structure; energy(x) is differentiable."""

    name = "GB-HPMF"

    def __init__(self, ff, sep):
        s, p = ff.structure, ff.params
        n = s.n
        nb = [sorted(b) for b in s.bonds]
        try:
            z = [p.atomic[t] for t in s.types]
        except KeyError as e:
            raise KeyError(f"atomic number missing for atom type {e} in the parameter file") from None
        electric = p.consts["electric"]
        dev, dt = ff.device, ff.dtype
        T = lambda v: torch.tensor(v, device=dev, dtype=dt)

        # --- Still: radii, volumes, fixed polarization ------------------
        rsolv = [gb_radius(z[i], len(nb[i]), z[nb[i][0]] if nb[i] else 0) for i in range(n)]
        bi, bj = ff.bi.tolist(), ff.bj.tolist()
        bl = {}
        for a, b, r0 in zip(bi, bj, ff.br0.tolist()):
            bl[(a, b)] = bl[(b, a)] = r0
        vsolv = []
        for i in range(n):
            ri = rsolv[i]
            v = 4.0 * math.pi / 3.0 * ri ** 3
            for k in nb[i]:
                rk = rsolv[k]
                r = 1.01 * bl[(i, k)]
                ratio = (rk * rk - ri * ri - r * r) / (2.0 * ri * r)
                h = ri * (1.0 + ratio)
                v -= math.pi / 3.0 * h * h * (3.0 * ri - h)
            vsolv.append(v)
        gpol = [-0.5 * electric / (rsolv[i] - DOFFSET + P1) for i in range(n)]
        for a, b in zip(bi, bj):
            r4 = bl[(a, b)] ** 4
            gpol[a] += P2 * vsolv[b] / r4
            gpol[b] += P2 * vsolv[a] / r4
        nbset = [set(b) for b in nb]
        for ia, ib, ic, t0 in zip(ff.ai.tolist(), ff.aj.tolist(), ff.ak.tolist(), ff.at0.tolist()):
            factor = 1.0                       # 0: 3-ring, 0.5: 4-ring, as Tinker decides it
            for d in nb[ia]:
                if d == ic:
                    factor = 0.0
                elif d != ib and d in nbset[ic]:
                    factor = 0.5
            rab, rbc = bl[(ia, ib)], bl[(ib, ic)]
            r2 = rab * rab + rbc * rbc - 2.0 * rab * rbc * math.cos(math.radians(t0))
            r4 = r2 * r2
            gpol[ia] += factor * P3 * vsolv[ic] / r4
            gpol[ic] += factor * P3 * vsolv[ia] / r4

        self.n = n
        self.electric = electric
        self.rsolv, self.vsolv, self.gpol = T(rsolv), T(vsolv), T(gpol)
        # 1-2 and 1-3 pairs are left out of the Born-radius sum; the sum is
        # taken over all pairs in blocks and these few pairs are subtracted
        near = [(i, k) for i in range(n) for k, d in sep[i].items() if 1 <= d <= 2]
        self.near_i = torch.tensor([a for a, _ in near], device=dev, dtype=torch.long)
        self.near_k = torch.tensor([b for _, b in near], device=dev, dtype=torch.long)
        self.near_key = torch.sort(self.near_i * n + self.near_k).values

        # charged atoms for the GB double sum
        q = [p.charge.get(t, 0.0) for t in s.types]
        self.ion = torch.tensor([i for i in range(n) if q[i] != 0.0], device=dev, dtype=torch.long)
        self.q = T([q[i] for i in self.ion.tolist()])
        self.nion = len(self.ion)

        # --- HPMF: hydrophobic carbons and their screening factors -------
        pmf, acsa = [], []
        for i in range(n):
            if z[i] != 6 or len(nb[i]) <= 2:
                continue
            nh = sum(1 for k in nb[i] if z[k] == 1)
            if len(nb[i]) == 3 and any(z[k] == 8 for k in nb[i]):
                continue                       # carbonyl / carboxyl carbon
            a = 1.0
            if len(nb[i]) == 3:
                a = {0: 1.554, 1: 1.073}.get(nh, 1.0)
            elif len(nb[i]) == 4:
                a = {1: 1.276, 2: 1.045, 3: 0.880}.get(nh, 1.0)
            pmf.append(i)
            acsa.append(a * SAFACT / ACSURF)
        rpmf = []
        for i in range(n):
            r = vdw_radius(z[i])
            if z[i] == 5:
                r = 1.80
            elif z[i] == 8:
                r = 1.50
            elif z[i] == 35:
                r = 1.85
            rpmf.append(r)
        # pairs within three bonds are left out, except across a disulfide
        npmf = len(pmf)
        pos = {a: m for m, a in enumerate(pmf)}
        keep = ~torch.eye(npmf, dtype=torch.bool)          # symmetric
        for ii, i in enumerate(pmf):
            ss = next((k for k in nb[i] if z[k] == 16), None)
            for k, d in sep[i].items():
                if k not in pos or not 1 <= d <= 3:
                    continue
                if d == 3 and ss is not None and any(
                        z[m] == 16 and ss in nbset[m] for m in nb[k]):
                    continue                   # C-S-S-C across a disulfide: kept
                keep[ii, pos[k]] = False
                keep[pos[k], ii] = False
        self.npmf = npmf
        self.pmf = torch.tensor(pmf, device=dev, dtype=torch.long)
        self.acsa = T(acsa)
        self.rpmf = T(rpmf)
        self.keep = keep.to(dev)
        # rows per block: about 4 million matrix elements at a time
        self.block = max(16, 4_000_000 // max(n, 1))
        self.rbig = self.rpmf + (RCARBON + 2.0 * RWATER)
        self.rsm = self.rpmf - RCARBON
        self._list_x, self._lists, self.list_builds = None, None, 0
        # tile_size is provided by this standalone module.
        self.tile = tile_size(n, dev)                   # pair tiles for the GB passes
        self.codes = getattr(ff, "codes", None)         # mixed precision when set
        self.tc = getattr(ff, "tc", None)               # excluded pairs per tile (masked)
        f32 = lambda t: t.to(torch.float32)
        self.m32 = dict(rsolv=f32(self.rsolv), vsolv=f32(self.vsolv), q=f32(self.q))

    # ------------------------------------------------------------------
    # Every double sum is evaluated in blocks of rows. Each block runs under
    # activation checkpointing, so autograd keeps only the block inputs and
    # recomputes the block during the backward pass: memory grows with
    # block x n, not n x n.

    def _blocks(self, fn, nrows, *args):
        """Concatenate fn(lo, hi, *args) over row blocks (checkpointed only
        when there is more than one block)."""
        out = []
        grad = nrows > self.block and torch.is_grad_enabled() and any(
            isinstance(a, torch.Tensor) and a.requires_grad for a in args)
        for lo in range(0, nrows, self.block):
            hi = min(lo + self.block, nrows)
            if grad:
                out.append(checkpoint(fn, lo, hi, *args, use_reentrant=False))
            else:
                out.append(fn(lo, hi, *args))
        return torch.cat(out)

    def _born_block(self, lo, hi, x):
        r2 = torch.cdist(x[lo:hi], x, compute_mode="donot_use_mm_for_euclid_dist") ** 2
        rvdw = self.rsolv[lo:hi, None] + self.rsolv[None, :]
        not_self = torch.arange(x.shape[0], device=x.device)[None, :] != \
            torch.arange(lo, hi, device=x.device)[:, None]
        sel = (self.near_i >= lo) & (self.near_i < hi)       # 1-2 and 1-3 pairs: left out
        not_self = not_self.clone()
        not_self[self.near_i[sel] - lo, self.near_k[sel]] = False
        r4 = torch.where(not_self, r2 * r2, torch.ones_like(r2))
        t = self._still_term(r2, rvdw, r4) * not_self
        return t.sum(dim=1)

    def _still_term(self, r2, rvdw, r4):
        ratio = r2 / (rvdw * rvdw)
        term = 0.5 * (1.0 - torch.cos(ratio * (math.pi * P5)))
        ccf = torch.where(ratio > 1.0 / P5, torch.ones_like(ratio), term * term)
        return P4 * ccf * self.vsolv[None, :] / r4 if r2.dim() == 2 else P4 * ccf / r4

    def born_radii(self, x):
        """Still Born radii, set to 500 when negative or above 500."""
        g = self.gpol + self._blocks(self._born_block, self.n, x)
        b = -0.5 * self.electric / g
        return torch.where((b < 0) | (b > BORNMAX), torch.full_like(b, BORNMAX), b)

    def _gb_block(self, lo, hi, xi, b):
        r2 = torch.cdist(xi[lo:hi], xi) ** 2
        bb = b[lo:hi, None] * b[None, :]
        fgb = torch.sqrt(r2 + bb * torch.exp(-0.25 * r2 / bb))
        return (self.q[lo:hi, None] * self.q[None, :] / fgb).sum(dim=1)

    def gb_rows(self, x):
        """Per charged atom: f q_i sum_k q_k / f_GB(i,k). The GB energy is
        half the sum of these; half of each is that atom's share."""
        b = self.born_radii(x)[self.ion]
        f = -self.electric * (1.0 - 1.0 / DWATER)
        return f * self._blocks(self._gb_block, self.nion, x[self.ion], b)

    def gb_energy_autograd(self, x):
        """GB energy through autograd (reference for the hand-written gradient)."""
        if self.nion == 0:
            return x.new_zeros(())
        return 0.5 * self.gb_rows(x).sum()

    def gb_energy(self, x):
        """GB energy; its gradient is computed analytically together with the
        energy (_GBFunction), in row blocks, without autograd storage."""
        if self.nion == 0:
            return x.new_zeros(())
        return _GBFunction.apply(x, self)

    # --- analytic GB energy and gradient ---------------------------------
    #  E = 0.5 c sum_ik M_ik,  M = q_i q_k / F,  F = sqrt(r2 + B D),
    #  B = b_i b_k,  D = exp(-r2 / 4B),  c = -electric (1 - 1/78.3)
    #  dM/dr2 = -M (1 - D/4) / (2 F^2),  dM/dB = -M D (1 + r2/4B) / (2 F^2)
    #  Born radii: b_i = -kappa / G_i,  G_i = gpol_i + sum_k v_k T(r2_ik),
    #  T = P4 ccf / r2^2;  db/dG = b^2 / kappa (0 where b was set to 500).

    # Still pair term: T = P4 ccf / r^4 with ccf = 1 beyond r^2 = rvdw^2 / P5.
    # Over all pairs the simple form P4 / r^4 is summed (no trigonometry);
    # the few close pairs get the exact ccf as a correction, and the 1-2 and
    # 1-3 pairs, which do not enter the sum, are removed again.

    def _close_pairs(self, x, masks):
        """Ordered close pairs (i, k), not self and not 1-2 / 1-3."""
        idx = torch.cat(masks)
        if len(idx) == 0:
            return idx[:, 0], idx[:, 1]
        n = x.shape[0]
        key = idx[:, 0] * n + idx[:, 1]
        keep = ~torch.isin(key, self.near_key) if len(self.near_key) else torch.ones_like(key, dtype=torch.bool)
        return idx[keep, 0], idx[keep, 1]

    def _born_G(self, x):
        """G_i = gpol_i + sum_k v_k T_ik over all other atoms, each pair computed
        once in a tile on or above the diagonal; then the exact ccf for close
        pairs and removal of 1-2 / 1-3 pairs. Returns (G, close pairs)."""
        k = _gbhpmf_kernels()
        n = x.shape[0]
        cols = torch.arange(n, device=x.device)
        x2 = (x * x).sum(dim=1)
        g = self.gpol.clone()
        close = []
        cmap = self.tc.get(self.tile)
        for lo, hi, jlo, jhi in tiles(n, self.tile):
            gi, gk, m = k["born"](x[lo:hi] @ x[jlo:jhi].T, x2[lo:hi], x2[jlo:jhi], cmap.get((lo, jlo)),
                                  self.rsolv[lo:hi], self.rsolv[jlo:jhi], self.vsolv[lo:hi],
                                  self.vsolv[jlo:jhi], cols[lo:hi], cols[jlo:jhi])
            g[lo:hi] += gi
            nz = torch.nonzero(m)
            nz[:, 0] += lo
            nz[:, 1] += jlo
            close.append(nz)
            if lo != jlo:                     # the same pairs, seen from the other atom
                g[jlo:jhi] += gk
                close.append(nz[:, [1, 0]])
        ci, ck = self._close_pairs(x, close)
        if len(ci):                                  # exact ccf for close pairs
            r2 = ((x[ci] - x[ck]) ** 2).sum(dim=1)
            rv = self.rsolv[ci] + self.rsolv[ck]
            t, _ = _still_T(r2, rv * rv)
            g = g.index_add(0, ci, (t - P4 / (r2 * r2)) * self.vsolv[ck])
        return g, (ci, ck)

    @torch.no_grad()
    def gb_energy_grad(self, x, need_grad=True):
        """(E_GB, dE/dx or None); each pair once, in tiles on or above the diagonal."""
        if self.codes is not None:
            return gb(self, self.codes, x, need_grad)
        k = _gbhpmf_kernels()
        kappa = 0.5 * self.electric
        c = -self.electric * (1.0 - 1.0 / DWATER)
        G, (ci, ck) = self._born_G(x)
        braw = -kappa / G
        clip = (braw < 0) | (braw > BORNMAX)
        b_all = torch.where(clip, torch.full_like(braw, BORNMAX), braw)
        ion, q = self.ion, self.q
        xi, b = x[ion], b_all[ion]
        ib = 1.0 / b
        ni = xi.shape[0]
        xi2 = (xi * xi).sum(dim=1)
        e = x.new_zeros(())
        grad = torch.zeros_like(x) if need_grad else None
        dEdb = torch.zeros_like(b) if need_grad else None
        for lo, hi, jlo, jhi in tiles(ni, self.tile):
            w = 1.0 if lo == jlo else 2.0      # an off-diagonal tile stands for both orders
            ab = xi[lo:hi] @ xi[jlo:jhi].T
            if not need_grad:
                e = e + w * k["gb_e"](ab, xi2[lo:hi], xi2[jlo:jhi], ib[lo:hi], ib[jlo:jhi],
                                      q[lo:hi], q[jlo:jhi])
                continue
            m, C, dbi, dbk = k["gb"](ab, xi2[lo:hi], xi2[jlo:jhi], ib[lo:hi], ib[jlo:jhi],
                                     b[lo:hi], b[jlo:jhi], q[lo:hi], q[jlo:jhi], c)
            e = e + w * m
            a_, k_ = xi[lo:hi], xi[jlo:jhi]
            if lo == jlo:
                grad[ion[lo:hi]] += a_ * C.sum(dim=1, keepdim=True) - C @ a_
                dEdb[lo:hi] += dbi
            else:
                grad[ion[lo:hi]] += a_ * C.sum(dim=1, keepdim=True) - C @ k_
                grad[ion[jlo:jhi]] += k_ * C.sum(dim=0)[:, None] - C.T @ a_
                dEdb[lo:hi] += dbi
                dEdb[jlo:jhi] += dbk
        e = 0.5 * c * e
        if not need_grad:
            return e, None
        # chain through the Born radii: w_i = dE/dG_i = dE/db_i * b_i^2 / kappa,
        # with b as used (also where it was set to 500), as Tinker's born1 does
        wv = torch.zeros_like(G)
        wv[ion] = dEdb * b * b / kappa
        n = x.shape[0]
        cols = torch.arange(n, device=x.device)
        x2 = (x * x).sum(dim=1)
        cmap = self.tc.get(self.tile)
        for lo, hi, jlo, jhi in tiles(n, self.tile):
            C = k["chain"](x[lo:hi] @ x[jlo:jhi].T, x2[lo:hi], x2[jlo:jhi], cmap.get((lo, jlo)),
                           self.vsolv[lo:hi],
                           self.vsolv[jlo:jhi], wv[lo:hi], wv[jlo:jhi], cols[lo:hi], cols[jlo:jhi])
            a_, k_ = x[lo:hi], x[jlo:jhi]
            if lo == jlo:
                grad[lo:hi] += a_ * C.sum(dim=1, keepdim=True) - C @ a_
            else:
                grad[lo:hi] += a_ * C.sum(dim=1, keepdim=True) - C @ k_
                grad[jlo:jhi] += k_ * C.sum(dim=0)[:, None] - C.T @ a_

        def pair_grad(i, j, dt):
            d = x[i] - x[j]
            cc = (2.0 * dt * wv[i] * self.vsolv[j])[:, None] * d
            grad.index_add_(0, i, cc).index_add_(0, j, -cc)

        if len(ci):
            d = x[ci] - x[ck]
            r2 = (d * d).sum(dim=1)
            rv = self.rsolv[ci] + self.rsolv[ck]
            _, dt = _still_T(r2, rv * rv)
            pair_grad(ci, ck, dt + 2.0 * P4 / (r2 * r2 * r2))
        return e, grad

    def _sasa_block(self, lo, hi, x):
        r = torch.cdist(x[self.pmf[lo:hi]], x)
        rbig = self.rpmf + (RCARBON + 2.0 * RWATER)
        not_self = torch.arange(x.shape[0], device=x.device)[None, :] != self.pmf[lo:hi, None]
        inside = (r <= rbig[None, :]) & not_self
        rs = torch.where(inside, r, torch.ones_like(r))
        part = math.pi * (RCARBON + RWATER) * (rbig[None, :] - rs) \
            * (1.0 + (self.rpmf[None, :] - RCARBON) / rs)
        fac = torch.where(inside, 1.0 - self.acsa[lo:hi, None] * part, torch.ones_like(r))
        sasa = ACSURF * torch.prod(fac, dim=1)
        return 0.5 * (1.0 + torch.tanh(TGRAD * (sasa - TOFFSET)))

    def _hpmf_block(self, lo, hi, xp, cut):
        r = torch.cdist(xp[lo:hi], xp)
        s = sum(d * torch.exp(-((r - c) * w) ** 2) for d, c, w in zip(HD, HC, HW))
        use = self.keep[lo:hi] & (r <= HPMFCUT)
        return torch.where(use, s * cut[lo:hi, None] * cut[None, :], torch.zeros_like(r)).sum(dim=1)

    def hpmf_rows(self, x):
        """Per hydrophobic carbon: sum of its HPMF pair energies (each pair
        appears in two rows, so the energy is half the sum)."""
        cut = self._blocks(self._sasa_block, self.npmf, x)
        return self._blocks(self._hpmf_block, self.npmf, x[self.pmf], cut)

    # --- HPMF over neighbour lists -----------------------------------------
    # Both HPMF sums have short ranges: the exposure of carbon i only involves
    # atoms within rbig_k = r_k + 1.7 + 2.8 (at most about 6.5 Å), and the
    # carbon-carbon potential stops at 11 Å. Pairs inside those distances plus a
    # skin are listed once and the list is rebuilt when any atom has moved more
    # than half the skin, so the result is the same as summing over all pairs
    # (Verlet list); the cost is then about linear in the number of atoms.

    def _hpmf_lists(self, x):
        ref = self._list_x
        if ref is not None and ref.shape == x.shape and ref.device == x.device and \
                bool(((x - ref) ** 2).sum(dim=1).max() <= (0.5 * SKIN) ** 2):
            return self._lists
        n, npmf = x.shape[0], self.npmf
        xp = x[self.pmf]
        cols = torch.arange(n, device=x.device)
        pcol = torch.arange(npmf, device=x.device)
        reach = (self.rbig + SKIN) ** 2
        a1, b1, a2, b2 = [], [], [], []
        for lo, hi in self._ranges(npmf):
            d2 = torch.cdist(xp[lo:hi], x) ** 2
            nz = torch.nonzero((d2 <= reach[None, :]) & (cols[None, :] != self.pmf[lo:hi, None]))
            a1.append(nz[:, 0] + lo)
            b1.append(nz[:, 1])
            d2 = torch.cdist(xp[lo:hi], xp) ** 2
            m = self.keep[lo:hi] & (d2 <= (HPMFCUT + SKIN) ** 2) & (pcol[None, :] > pcol[lo:hi, None])
            nz = torch.nonzero(m)
            a2.append(nz[:, 0] + lo)
            b2.append(nz[:, 1])
        self._lists = (torch.cat(a1), torch.cat(b1), torch.cat(a2), torch.cat(b2))
        self._list_x = x.clone()
        self.list_builds += 1
        return self._lists

    @torch.no_grad()
    def hpmf_energy_grad(self, x, need_grad=True):
        """(E_HPMF, dE/dx or None) over neighbour lists; same sums as hpmf_energy_grad_full."""
        if self.npmf < 2:
            return x.new_zeros(()), (torch.zeros_like(x) if need_grad else None)
        i1, k1, i2, k2 = self._hpmf_lists(x)
        npmf = self.npmf
        # exposure of each hydrophobic carbon: product over its neighbours
        p1 = self.pmf[i1]
        d = x[p1] - x[k1]
        r2 = (d * d).sum(dim=1)
        rb = self.rbig[k1]
        inside = r2 <= rb * rb
        r = torch.sqrt(torch.where(inside, r2, torch.ones_like(r2)))
        part = (math.pi * (RCARBON + RWATER)) * (rb - r) * (1.0 + self.rsm[k1] / r)
        a = self.acsa[i1]
        fac = torch.where(inside, 1.0 - a * part, torch.ones_like(r))
        sasa = ACSURF * _segment_prod(fac, i1, npmf)
        tv = torch.tanh(TGRAD * (sasa - TOFFSET))
        cut = 0.5 * (1.0 + tv)
        # carbon-carbon pairs, each once
        q1, q2 = self.pmf[i2], self.pmf[k2]
        dd = x[q1] - x[q2]
        rr2 = (dd * dd).sum(dim=1)
        use = rr2 <= HPMFCUT * HPMFCUT
        rr = torch.sqrt(torch.where(use, rr2, torch.ones_like(rr2)))
        z = [(rr - HC[m]) * HW[m] for m in range(3)]
        g3 = [HD[m] * torch.exp(-z[m] * z[m]) for m in range(3)]
        sp = torch.where(use, g3[0] + g3[1] + g3[2], torch.zeros_like(rr))
        cc = cut[i2] * cut[k2]
        e = (sp * cc).sum()
        if not need_grad:
            return e, None
        ds = -2.0 * (g3[0] * z[0] * HW[0] + g3[1] * z[1] * HW[1] + g3[2] * z[2] * HW[2])
        grad = torch.zeros_like(x)
        gp = torch.where(use, ds * cc / rr, torch.zeros_like(rr))[:, None] * dd
        grad.index_add_(0, q1, gp).index_add_(0, q2, -gp)
        u = torch.zeros_like(cut)
        u.index_add_(0, i2, sp * cut[k2]).index_add_(0, k2, sp * cut[i2])
        wt = u * (0.5 * TGRAD) * (1.0 - tv * tv)          # dE/dsasa_i
        t1b = -(math.pi * (RCARBON + RWATER)) * (1.0 + rb * self.rsm[k1] / torch.where(inside, r2, torch.ones_like(r2)))
        t1a = -sasa[i1] / (1.0 / a - part)
        c2 = torch.where(inside, wt[i1] * t1a * t1b / r, torch.zeros_like(r))[:, None] * d
        grad.index_add_(0, p1, c2).index_add_(0, k1, -c2)
        return e, grad

    @torch.no_grad()
    def hpmf_energy_grad_full(self, x, need_grad=True):
        """(E_HPMF, dE/dx or None) with the gradient written out, as Tinker's ehpmf1."""
        k = _gbhpmf_kernels()
        n, npmf = x.shape[0], self.npmf
        cols = torch.arange(n, device=x.device)
        x2 = (x * x).sum(dim=1)
        rbig = self.rpmf + (RCARBON + 2.0 * RWATER)
        rsm = self.rpmf - RCARBON
        xp, xp2 = x[self.pmf], x2[self.pmf]
        sasa = torch.cat([k["sasa"](xp[lo:hi] @ x.T, xp2[lo:hi], x2, rbig, rsm, self.acsa[lo:hi],
                                    self.pmf[lo:hi], cols)
                          for lo, hi in self._ranges(npmf)])
        tv = torch.tanh(TGRAD * (sasa - TOFFSET))
        cut = 0.5 * (1.0 + tv)
        e = x.new_zeros(())
        grad = torch.zeros_like(x) if need_grad else None
        u = torch.zeros_like(cut)
        for lo, hi in self._ranges(npmf):
            es, C, uu = k["hpmf"](xp[lo:hi] @ xp.T, xp2[lo:hi], xp2, cut[lo:hi], cut, self.keep[lo:hi])
            e = e + es.sum()
            if need_grad:
                grad[self.pmf[lo:hi]] += xp[lo:hi] * C.sum(dim=1, keepdim=True) - C @ xp
                u[lo:hi] = uu
        e = 0.5 * e
        if not need_grad:
            return e, None
        wt = u * (0.5 * TGRAD) * (1.0 - tv * tv)          # dE/dsasa_i
        for lo, hi in self._ranges(npmf):
            C2 = k["sasa_grad"](xp[lo:hi] @ x.T, xp2[lo:hi], x2, rbig, rsm, self.acsa[lo:hi],
                                self.pmf[lo:hi], cols, sasa[lo:hi], wt[lo:hi])
            grad[self.pmf[lo:hi]] += xp[lo:hi] * C2.sum(dim=1, keepdim=True) - C2 @ x
            grad += x * C2.sum(dim=0)[:, None] - C2.T @ xp[lo:hi]
        return e, grad

    def _ranges(self, nrows):
        return [(lo, min(lo + self.block, nrows)) for lo in range(0, nrows, self.block)]

    def hpmf_energy_autograd(self, x):
        """HPMF energy through autograd (reference for the hand-written gradient)."""
        if self.npmf < 2:
            return x.new_zeros(())
        return 0.5 * self.hpmf_rows(x).sum()

    def hpmf_energy(self, x):
        if self.npmf < 2:
            return x.new_zeros(())
        return _HPMFFunction.apply(x, self)

    def energy(self, x):
        return self.gb_energy(x) + self.hpmf_energy(x)

    @torch.no_grad()
    def count(self, x):
        """Interaction count as Tinker's analyze reports it: every charged
        pair (self included) plus the carbon pairs inside the HPMF cutoff."""
        xp = x[self.pmf]
        both = 0                                   # keep is symmetric: each pair twice
        for lo in range(0, self.npmf, self.block):
            hi = min(lo + self.block, self.npmf)
            both += int((self.keep[lo:hi] & (torch.cdist(xp[lo:hi], xp) <= HPMFCUT)).sum())
        return self.nion * (self.nion + 1) // 2 + both // 2

    @torch.no_grad()
    def atom_energies(self, x):
        """Per-atom split as Tinker's analyze A: half of each pair to each atom."""
        out = torch.zeros(self.n, device=x.device, dtype=x.dtype)
        if self.nion:
            out.index_add_(0, self.ion, 0.5 * self.gb_rows(x))
        if self.npmf >= 2:
            out.index_add_(0, self.pmf, 0.5 * self.hpmf_rows(x))
        return out

# ---- elementwise kernels (fused by torch.compile when available) ----------
#  E = 0.5 c sum_ik M_ik,  M = q_i q_k / F,  F = sqrt(r2 + B D),
#  B = b_i b_k,  D = exp(-r2 / 4B),  c = -electric (1 - 1/78.3)
#  dM/dr2 = -M (1 - D/4) / (2 F^2),  dM/dB = -M D (1 + r2/4B) / (2 F^2)
#  Born radii: b_i = -kappa / G_i,  G_i = gpol_i + sum_k v_k T(r2_ik),
#  T = P4 ccf / r2^2;  db/dG = b^2 / kappa.

def tiles(n, b):
    """Tiles (lo, hi, jlo, jhi) covering the pair table on and above the diagonal."""
    for lo in range(0, n, b):
        for jlo in range(lo, n, b):
            yield lo, min(lo + b, n), jlo, min(jlo + b, n)


def _still_T(r2, rvdw2):
    """Still pair term T (without the volume) and dT/dr2."""
    ratio = r2 / rvdw2
    th = ratio * (math.pi * P5)
    term = 0.5 * (1.0 - torch.cos(th))
    far = ratio > 1.0 / P5
    ccf = torch.where(far, torch.ones_like(r2), term * term)
    dccf = torch.where(far, torch.zeros_like(r2), term * torch.sin(th) * (math.pi * P5) / rvdw2)
    inv4 = 1.0 / (r2 * r2)
    return P4 * ccf * inv4, P4 * (dccf - 2.0 * ccf / r2) * inv4


def _r2(ab, a2, b2):
    """Squared distances from x_i.x_k and the squared norms (as cdist does)."""
    return torch.clamp(a2[:, None] + b2[None, :] - 2.0 * ab, min=0.0)


def _gh_k_born(ab, a2, b2, code, rs_b, rs, v_b, v, rows, cols):
    """Simple Still term P4 / r^4 for a tile: sums with v_k for the rows and with
    v_i for the columns, and the close-pair mask. 1-2 and 1-3 pairs (code 1) are masked."""
    r2 = _r2(ab, a2, b2)
    other = cols[None, :] != rows[:, None]
    if code is not None:
        other = other & (code != 1)
    r2 = torch.where(other, r2, torch.ones_like(r2))
    rv = rs_b[:, None] + rs[None, :]
    close = other & (r2 * P5 <= rv * rv)
    inv2 = 1.0 / r2
    t = torch.where(other, P4 * inv2 * inv2, torch.zeros_like(r2))
    return (t * v[None, :]).sum(dim=1), (t * v_b[:, None]).sum(dim=0), close


def _gh_k_chain(ab, a2, b2, code, v_b, v, w_b, w, rows, cols):
    """Coefficient of (x_i - x_k) from the simple Still term (symmetric); 1-2, 1-3 masked."""
    r2 = _r2(ab, a2, b2)
    other = cols[None, :] != rows[:, None]
    if code is not None:
        other = other & (code != 1)
    r2 = torch.where(other, r2, torch.ones_like(r2))
    inv2 = 1.0 / r2
    dt = -2.0 * P4 * inv2 * inv2 * inv2
    C = 2.0 * dt * (w_b[:, None] * v[None, :] + v_b[:, None] * w[None, :])
    return torch.where(other, C, torch.zeros_like(C))


def _gh_k_gb(ab, a2, a2k, ib_b, ib, b_b, b, q_b, q, c):
    """ib = 1/b: B^-1 = ib_i ib_k, so no division per pair except one rsqrt.
    Returns sum M, the gradient coefficient, and dE/db for rows and columns."""
    r2 = _r2(ab, a2, a2k)
    y = 0.25 * r2 * (ib_b[:, None] * ib[None, :])          # r2 / 4B
    D = torch.exp(-y)
    F2 = r2 + D / (ib_b[:, None] * ib[None, :])
    rs = torch.rsqrt(F2)
    M = q_b[:, None] * q[None, :] * rs
    h = 0.5 * M * rs * rs                                   # M / (2 F^2)
    C = (-2.0 * c) * h * (1.0 - 0.25 * D)                  # coefficient of (x_i - x_k)
    H = (-c) * h * D * (1.0 + y)                            # symmetric
    return M.sum(), C, (H * b[None, :]).sum(dim=1), (H * b_b[:, None]).sum(dim=0)


def _gh_k_gb_e(ab, a2, a2k, ib_b, ib, q_b, q):
    r2 = _r2(ab, a2, a2k)
    D = torch.exp(-0.25 * r2 * (ib_b[:, None] * ib[None, :]))
    F2 = r2 + D / (ib_b[:, None] * ib[None, :])
    return (q_b[:, None] * q[None, :] * torch.rsqrt(F2)).sum()


# ---- HPMF: exposure (SASA) and pair kernels ---------------------------------
#  sasa_i = A prod_k f_ik,  f = 1 - a_i part,  part = pi (rc+rw)(rbig_k - r)(1 + rsm_k / r)
#  cut_i = (1 + tanh(T (sasa_i - 6))) / 2,  dcut/dsasa = T (1 - tanh^2) / 2
#  d sasa_i / dr_ik = -sasa_i / (1/a_i - part) * (-pi (rc+rw) (1 + rbig rsm / r^2))

def _sasa_terms(ab, a2, b2, rbig, rsm, acsa_b, prow, cols):
    r2 = _r2(ab, a2, b2)
    inside = (r2 <= (rbig * rbig)[None, :]) & (cols[None, :] != prow[:, None])
    r = torch.sqrt(torch.where(inside, r2, torch.ones_like(r2)))
    part = (math.pi * (RCARBON + RWATER)) * (rbig[None, :] - r) * (1.0 + rsm[None, :] / r)
    return inside, r, r2, part


def _gh_k_sasa(ab, a2, b2, rbig, rsm, acsa_b, prow, cols):
    inside, r, r2, part = _sasa_terms(ab, a2, b2, rbig, rsm, acsa_b, prow, cols)
    fac = torch.where(inside, 1.0 - acsa_b[:, None] * part, torch.ones_like(r))
    return ACSURF * torch.prod(fac, dim=1)


def _gh_k_sasa_grad(ab, a2, b2, rbig, rsm, acsa_b, prow, cols, sasa_b, wt_b):
    """Coefficient of (x_i - x_j): wt_i * (d sasa_i / dr_ij) / r_ij."""
    inside, r, r2, part = _sasa_terms(ab, a2, b2, rbig, rsm, acsa_b, prow, cols)
    t1b = -(math.pi * (RCARBON + RWATER)) * (1.0 + rbig[None, :] * rsm[None, :] / r2)
    t1a = -sasa_b[:, None] / (1.0 / acsa_b[:, None] - part)
    return torch.where(inside, wt_b[:, None] * t1a * t1b / r, torch.zeros_like(r))


def _gh_k_hpmf(ab, a2, b2, cut_b, cut, keep_b):
    r2 = _r2(ab, a2, b2)
    use = keep_b & (r2 <= HPMFCUT * HPMFCUT)
    r = torch.sqrt(torch.where(use, r2, torch.ones_like(r2)))
    a1 = (r - HC[0]) * HW[0]
    a2_ = (r - HC[1]) * HW[1]
    a3 = (r - HC[2]) * HW[2]
    e1 = HD[0] * torch.exp(-a1 * a1)
    e2 = HD[1] * torch.exp(-a2_ * a2_)
    e3 = HD[2] * torch.exp(-a3 * a3)
    s = torch.where(use, e1 + e2 + e3, torch.zeros_like(r))
    ds = -2.0 * (e1 * a1 * HW[0] + e2 * a2_ * HW[1] + e3 * a3 * HW[2])
    cc = cut_b[:, None] * cut[None, :]
    C = torch.where(use, ds * cc / r, torch.zeros_like(r))  # coefficient of (x_i - x_k)
    return (s * cc).sum(dim=1), C, (s * cut[None, :]).sum(dim=1)


_GBHPMF_RAW = {"born": _gh_k_born, "chain": _gh_k_chain, "gb": _gh_k_gb, "gb_e": _gh_k_gb_e,
        "sasa": _gh_k_sasa, "sasa_grad": _gh_k_sasa_grad, "hpmf": _gh_k_hpmf}
_GBHPMF_K = {name: Kernel(fn, "gbhpmf_" + name) for name, fn in _GBHPMF_RAW.items()}


def _gbhpmf_kernels():
    return _GBHPMF_K


def _segment_prod(v, idx, n):
    """out[j] = product of v[idx == j] (1 where there is none)."""
    out = torch.ones(n, device=v.device, dtype=v.dtype)
    try:
        return out.scatter_reduce(0, idx, v, reduce="prod")
    except (RuntimeError, NotImplementedError):          # older builds: through logs
        neg = torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, (v < 0).to(v.dtype))
        lg = torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, torch.log(v.abs()))
        return torch.exp(lg) * (1.0 - 2.0 * torch.remainder(neg, 2.0))


class _HPMFFunction(torch.autograd.Function):
    """HPMF energy with the analytic gradient computed in the forward pass."""

    @staticmethod
    def forward(ctx, x, model):
        e, g = model.hpmf_energy_grad(x.detach(), need_grad=x.requires_grad)
        ctx.save_for_backward(g if g is not None else x.new_zeros(()))
        return e

    @staticmethod
    def backward(ctx, grad_out):
        g, = ctx.saved_tensors
        return grad_out * g, None


class _GBFunction(torch.autograd.Function):
    """GB energy with the analytic gradient computed in the forward pass."""

    @staticmethod
    def forward(ctx, x, model):
        e, g = model.gb_energy_grad(x.detach(), need_grad=x.requires_grad)
        ctx.save_for_backward(g if g is not None else x.new_zeros(()))
        return e

    @staticmethod
    def backward(ctx, grad_out):
        g, = ctx.saved_tensors
        return grad_out * g, None


MODELS = {"gb-hpmf": GBHPMF}


def make(name, ff, sep):
    key = name.lower()
    if key not in MODELS:
        raise ValueError(f"unknown implicit solvent '{name}'; available: {', '.join(MODELS)}")
    return MODELS[key](ff, sep)



# ============================================================================
# Force field: index arrays and bonded energy terms (ff.py)
# ============================================================================
def _sorted3(c1, c2, c3):
    return (c1, c2, c3) if c1 <= c3 else (c3, c2, c1)


def _pair_index(structure, params):
    """Bond term index arrays and parameters."""
    ii, jj, kf, r0 = [], [], [], []
    missing = set()
    for (i, j) in structure.bond_list():
        c1 = params.cls(structure.types[i])
        c2 = params.cls(structure.types[j])
        pr = params.bond_params(c1, c2)
        if pr is None:
            missing.add((min(c1, c2), max(c1, c2)))
            continue
        ii.append(i); jj.append(j)
        kf.append(pr[0]); r0.append(pr[1])
    if missing:
        raise KeyError(f"missing bond parameters for classes: {sorted(missing)}")
    return ii, jj, kf, r0


def _angle_index(structure, params):
    ii, jj, kk, kf, t0 = [], [], [], [], []
    missing = set()
    for (i, j, k) in angle_list(structure):
        c1 = params.cls(structure.types[i])
        c2 = params.cls(structure.types[j])
        c3 = params.cls(structure.types[k])
        pr = params.angle_params(c1, c2, c3)
        if pr is None:
            missing.add((c1, c2, c3))
            continue
        ii.append(i); jj.append(j); kk.append(k)
        kf.append(pr[0]); t0.append(pr[1])
    if missing:
        raise KeyError(f"missing angle parameters for classes: {sorted(missing)}")
    return ii, jj, kk, kf, t0


def _torsion_index(structure, params):
    """Proper torsions with parameters, flattened to (index, ampl, phase, period)."""
    quads, terms = [], []
    nmiss = 0
    for (i, j, k, l) in torsion_list(structure):
        cs = tuple(params.cls(structure.types[a]) for a in (i, j, k, l))
        pr = params.torsion_params(*cs)
        if pr is None:
            nmiss += 1
            continue
        q = len(quads)
        quads.append((i, j, k, l))
        for (ampl, phase, period) in pr:
            terms.append((q, ampl, phase, period))
    return quads, terms, nmiss


def _imptors_index(structure, params):
    """Improper torsions, flattened to (index, ampl, phase, period)."""
    recs = improper_torsion_list(structure, params)
    quads, terms = [], []
    seen = {}
    for (quad, ampl, phase, period) in recs:
        q = seen.get(quad)
        if q is None:
            q = len(quads)
            seen[quad] = q
            quads.append(quad)
        terms.append((q, ampl, phase, period))
    return quads, terms


class ForceField:
    """Index arrays and parameters of every energy term for one structure.

    precision: "double", or "mixed" (pair arithmetic of vdW, charge and GB in
    single precision, sums in double; see mixed.py). Switch later with
    set_precision. compile: fuse kernels with torch.compile when available.
    """

    def __init__(self, structure, params, device="cpu", dtype=torch.float64,
                 compile=True, solvent=None, precision="double"):
        if precision not in ("double", "mixed"):
            raise ValueError("precision must be 'double' or 'mixed'")
        if precision == "mixed" and dtype != torch.float64:
            raise ValueError("precision='mixed' needs dtype=torch.float64")
        self.precision = precision
        self.structure = structure
        self.params = params
        self.device = device
        self.dtype = dtype
        t = lambda v, d=dtype: torch.tensor(v, device=device, dtype=d)
        L = lambda v: torch.tensor(v, device=device, dtype=torch.long)

        i, j, kf, r0 = _pair_index(structure, params)
        self.bi, self.bj = L(i), L(j)
        self.bk, self.br0 = t(kf), t(r0)
        self.nbond = len(i)

        i, j, k, kf, t0 = _angle_index(structure, params)
        self.ai, self.aj, self.ak = L(i), L(j), L(k)
        self.afk, self.at0 = t(kf), t(t0)
        self.nangle = len(i)

        quads, terms, self.ntors_missing = _torsion_index(structure, params)
        if self.ntors_missing:
            raise KeyError(f"missing torsion parameters for {self.ntors_missing} torsions")
        if params.ureybrad:
            ub = [a for a in angle_list(structure) if params.ureybrad.get(
                  _sorted3(*(params.cls(structure.types[i]) for i in a)))]
            if ub:
                raise NotImplementedError(
                    f"{len(ub)} angles need Urey-Bradley terms (first: atoms "
                    f"{[i + 1 for i in ub[0]]}); this term is not implemented yet")
        self.ntors = len(quads)
        if quads:
            qi, qj, qk, ql = zip(*quads)
            self.ti, self.tj = L(qi), L(qj)
            self.tk, self.tl = L(qk), L(ql)
            tq, ta, tp, tn = zip(*terms)
            self.tq = L(tq)
            self.tampl = t(ta)
            self.tphase = t(tp)
            self.tperiod = t(tn)

        quads, terms = _imptors_index(structure, params)
        self.nimptor = len(terms)
        if quads:
            qi, qj, qk, ql = zip(*quads)
            self.ii_, self.ij_ = L(qi), L(qj)
            self.ik_, self.il_ = L(qk), L(ql)
            iq, ia_, ip_, in_ = zip(*terms)
            self.iq = L(iq)
            self.iampl = t(ia_)
            self.iphase = t(ip_)
            self.iperiod = t(in_)

        sep = bond_separation(structure)
        self.tc = TileCodes(structure.n, sep, device)      # pairs left out / scaled, per tile
        self.codes = self.tc if precision == "mixed" else None
        self.solvent = None
        if solvent:
            self.solvent = make(solvent, self, sep)
        self.dense = TiledPairs(structure, params, sep, device=device, dtype=dtype,
                                codes=self.codes, tc=self.tc)
        self.nvdw = self.dense.nvdw
        self.ncharge = self.dense.nchg
        if compile:
            for name in ("bond_energy", "angle_energy", "torsion_energy", "imptors_energy"):
                setattr(self, name, Kernel(getattr(self, name), name, dynamic=None, register=False))

    def coords(self, requires_grad=False):
        return torch.tensor(self.structure.xyz, device=self.device,
                            dtype=self.dtype, requires_grad=requires_grad)

    # ---- energy terms ------------------------------------------------

    def bond_energy(self, x):
        return self.bond_terms(x).sum()

    def bond_terms(self, x):
        """Tinker ebond, one value per bond:
        E = bondunit * k * dt^2 * (1 + cubic*dt + quartic*dt^2)"""
        c = self.params.consts
        d = x[self.bi] - x[self.bj]
        r = torch.linalg.norm(d, dim=1)
        dt = r - self.br0
        dt2 = dt * dt
        return c["bondunit"] * self.bk * dt2 * (
            1.0 + c["bond-cubic"] * dt + c["bond-quartic"] * dt2)

    def angle_energy(self, x):
        return self.angle_terms(x).sum()

    def angle_terms(self, x):
        """Tinker eangle, harmonic, one value per angle."""
        c = self.params.consts
        u = x[self.ai] - x[self.aj]
        v = x[self.ak] - x[self.aj]
        nu = torch.linalg.norm(u, dim=1)
        nv = torch.linalg.norm(v, dim=1)
        cosang = (u * v).sum(dim=1) / (nu * nv)
        cosang = torch.clamp(cosang, -1.0, 1.0)
        ang = torch.rad2deg(torch.arccos(cosang))
        dt = ang - self.at0
        dt2 = dt * dt
        return c["angleunit"] * self.afk * dt2 * (
            1.0 + c["angle-cubic"] * dt + c["angle-quartic"] * dt2
            + c["angle-pentic"] * dt2 * dt + c["angle-sextic"] * dt2 * dt2)

    def _dihedral(self, x, ia, ib, ic, id_):
        """Signed dihedral in radians, following Tinker's convention."""
        b1 = x[ib] - x[ia]
        b2 = x[ic] - x[ib]
        b3 = x[id_] - x[ic]
        n1 = torch.cross(b1, b2, dim=1)
        n2 = torch.cross(b2, b3, dim=1)
        m = torch.cross(n1, b2 / torch.linalg.norm(b2, dim=1, keepdim=True), dim=1)
        yv = (m * n2).sum(dim=1)
        xv = (n1 * n2).sum(dim=1)
        return torch.atan2(yv, xv)

    def torsion_energy(self, x):
        if self.ntors == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        return self.torsion_terms(x).sum()

    def torsion_terms(self, x):
        """Tinker etors, one value per Fourier term (torsion index in self.tq):
        torsionunit * ampl * (1 + cos(n*phi - phase))."""
        phi = self._dihedral(x, self.ti, self.tj, self.tk, self.tl)
        ph = phi[self.tq]
        ang = self.tperiod * ph - torch.deg2rad(self.tphase)
        return self.params.consts["torsionunit"] * self.tampl * (1.0 + torch.cos(ang))

    def imptors_energy(self, x):
        if self.nimptor == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        return self.imptors_terms(x).sum()

    def imptors_terms(self, x):
        """Tinker eimptor, one value per term (improper index in self.iq)."""
        phi = self._dihedral(x, self.ii_, self.ij_, self.ik_, self.il_)
        ang = self.iperiod * phi[self.iq] - torch.deg2rad(self.iphase)
        return self.params.consts["imptorunit"] * self.iampl * (1.0 + torch.cos(ang))

    def vdw_energy(self, x):
        """Lennard-Jones 6-12 with R-MIN radii: eps*((rm/r)^12 - 2*(rm/r)^6). No gradient."""
        c = self.params.consts
        return self.dense.energy(x, c["electric"], c["dielectric"])[0]

    def charge_energy(self, x):
        """Coulomb: electric * qi*qj / (dielectric * r). No gradient."""
        c = self.params.consts
        return self.dense.energy(x, c["electric"], c["dielectric"])[1]

    def set_precision(self, precision):
        """Switch the pair terms between 'mixed' and 'double'."""
        if precision not in ("double", "mixed"):
            raise ValueError("precision must be 'double' or 'mixed'")
        codes = self.tc if precision == "mixed" else None
        self.dense.codes = codes
        if self.solvent is not None:
            self.solvent.codes = codes
        self.precision = precision

    def nonbonded_energy(self, x):
        """vdW + charge, differentiable (gradient written out in pairtile)."""
        c = self.params.consts
        return self.dense.total(x, c["electric"], c["dielectric"])

    def solvation_energy(self, x):
        if self.solvent is None:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        return self.solvent.energy(x)

    def energy(self, x):
        e = (self.bond_energy(x) + self.angle_energy(x)
             + self.torsion_energy(x) + self.imptors_energy(x)
             + self.nonbonded_energy(x))
        if self.solvent is not None:
            e = e + self.solvent.energy(x)
        return e


# ============================================================================
# Tinker's L-BFGS minimizer (minimize.py)
# ============================================================================


SCALE = 12.0
MSAV = 20
STPMAX, STPMIN = 5.0, 1.0e-16
CAPPA, SLPMAX, ANGMAX, INTMAX = 0.9, 10000.0, 180.0, 5
MAXERR = 2


class _Objective:
    """f(u), gradient in scaled coordinates, and the call counter."""

    def __init__(self, fun, shape):
        self.fun, self.shape, self.ncalls = fun, shape, 0

    def __call__(self, u):
        x = (u / SCALE).reshape(self.shape)
        e, g = self.fun(x)
        self.ncalls += 1
        u.copy_((x * SCALE).reshape(-1))          # as Tinker writes xx = x * scale back
        return e.item(), (g.reshape(-1) / SCALE)


def _search(obj, f, g, x, p, f_move):
    """Tinker's line search. x and g are updated in place.
    Returns (f, angle, status)."""
    status = ""
    s = p.clone()
    g_norm = torch.linalg.norm(g).item()
    s_norm = torch.linalg.norm(s).item()
    f_0 = f
    x_0 = x.clone()
    s /= s_norm
    sg_0 = torch.dot(s, g).item()
    cosang = min(1.0, max(-1.0, -sg_0 / g_norm))
    angle = math.degrees(math.acos(cosang))
    if angle > ANGMAX:
        return f, angle, "WideAngle"

    step = 2.0 * abs(f_move / sg_0)
    step = min(step, s_norm)
    step = min(step, STPMAX)
    step = max(step, STPMIN)

    def take(gn):
        g.copy_(gn)

    while True:                                   # label 10: parabolic extrapolation
        restart = True
        intpln = 0
        f_b, sg_b = f_0, sg_0
        rescale = False
        while True:                               # label 20
            f_a, sg_a = f_b, sg_b
            x.add_(step * s)
            f_b, gn = obj(x)
            take(gn)
            sg_b = torch.dot(s, g).item()
            if abs(sg_b / sg_a) >= SLPMAX and restart:
                x.copy_(x_0)
                step /= 10.0
                status = "ScaleStep"
                rescale = True
                break
            restart = False
            if abs(sg_b / sg_0) <= CAPPA and f_b < f_a:
                return f_b, angle, status or "Success"
            if sg_b * sg_a < 0.0 or f_b > f_a:
                break                             # to cubic interpolation
            step = 2.0 * step
            if sg_b > sg_a:
                parab = (f_a - f_b) / (sg_b - sg_a)
                parab = min(parab, 2.0 * step)
                parab = max(parab, 0.5 * step)
                step = parab
            step = min(step, STPMAX)
        if rescale:
            continue

        while True:                               # label 30: cubic interpolation
            intpln += 1
            sss = 3.0 * (f_b - f_a) / step - sg_a - sg_b
            ttt = sss * sss - sg_a * sg_b
            if ttt < 0.0:
                return f_b, angle, "IntplnErr"
            ttt = math.sqrt(ttt)
            cube = step * (sg_b + ttt + sss) / (sg_b - sg_a + 2.0 * ttt)
            if cube < 0.0 or cube > step:
                return f_b, angle, "IntplnErr"
            x.sub_(cube * s)
            f_c, gn = obj(x)
            take(gn)
            sg_c = torch.dot(s, g).item()
            if abs(sg_c / sg_0) <= CAPPA:
                return f_c, angle, status or "Success"
            if f_c <= f_a or f_c <= f_b:
                cubstp = min(abs(cube), abs(step - cube))
                if cubstp >= STPMIN and intpln < INTMAX:
                    if sg_a * sg_b < 0.0:
                        if sg_a * sg_c < 0.0:
                            f_b, sg_b, step = f_c, sg_c, step - cube
                        else:
                            f_a, sg_a, step = f_c, sg_c, cube
                            x.add_(cube * s)
                    else:
                        if sg_a * sg_c < 0.0 or f_a <= f_c:
                            f_b, sg_b, step = f_c, sg_c, step - cube
                        else:
                            f_a, sg_a, step = f_c, sg_c, cube
                            x.add_(cube * s)
                    continue
            break                                 # interpolation failed

        f_1 = min(f_a, f_b, f_c)
        if f_1 == f_a:
            sg_1 = sg_a
            x.add_((cube - step) * s)
        elif f_1 == f_b:
            sg_1 = sg_b
            x.add_(cube * s)
        else:
            sg_1 = sg_c
        if f_1 > f_0:
            f, gn = obj(x)
            take(gn)
            return f, angle, "IntplnErr"
        f_0, sg_0 = f_1, sg_1
        if sg_1 > 0.0:
            s.neg_()
            sg_0 = -sg_1
        step = max(cube, step - cube) / 10.0
        step = max(step, STPMIN)
        if status == "ReSearch":
            f, gn = obj(x)
            take(gn)
            return f, angle, "BadIntpln"
        status = "ReSearch"


def lbfgs(fun, x0, grdmin=0.01, maxiter=1000000, verbose=True, every=None, trace=None,
          maxerr=MAXERR, banner=True):
    """Minimize fun(x) -> (energy, gradient) from x0.

    Returns (x, energy, rms_gradient, niter, status).
    every: print interval (default: iterations 1-20, then every 50).
    maxerr: consecutive line-search failures (BadIntpln / IntplnErr) that end the run.
    banner: print the final termination summary (off for the first stage of a mixed run).
    trace: optional list; (iteration, energy, rms gradient, calls, status)
    is appended for every iteration.
    """
    shape = x0.shape
    nvar = x0.numel()
    rms_n = math.sqrt(nvar / 3.0)                 # RMS per atom
    obj = _Objective(fun, shape)
    x = (x0.detach().reshape(-1) * SCALE).clone()
    f, g = obj(x)
    msav = min(nvar, MSAV)
    S = torch.zeros((msav, nvar), device=x.device, dtype=x.dtype)
    Y = torch.zeros_like(S)
    # the two-loop recursion stays on the device (no host synchronisation)
    rho = [None] * msav
    alpha = [None] * msav
    gamma = None
    g_norm = torch.linalg.norm(g).item()
    g_rms = torch.linalg.norm(g * SCALE).item() / rms_n
    f_move = 0.5 * STPMAX * g_norm
    f_old = f
    m, niter, nerr = 0, 0, 0
    status = ""
    if verbose:
        print("\n Limited Memory BFGS Quasi-Newton Optimization :\n")
        print(" QN Iter     F Value      G RMS      F Move   X Move   Angle  FG Call  Comment\n")
        print(f"{0:6d}{f:14.4f}{g_rms:11.4f}{'':29s}{obj.ncalls:7d}")
    done = g_rms <= grdmin
    if done:
        status = "SmallGrad"

    while not done:
        niter += 1
        muse = min(niter - 1, msav)
        m += 1
        if m > msav:
            m = 1
        q = g.clone()
        k = m
        for _ in range(muse):
            k -= 1
            if k == 0:
                k = msav
            alpha[k - 1] = torch.dot(S[k - 1], q) * rho[k - 1]
            q.sub_(alpha[k - 1] * Y[k - 1])
        r = q if gamma is None else gamma * q
        for _ in range(muse):
            beta = torch.dot(Y[k - 1], r) * rho[k - 1]
            r.add_((alpha[k - 1] - beta) * S[k - 1])
            k += 1
            if k > msav:
                k = 1
        p = -r
        x_old = x.clone()
        g_old = g.clone()

        f, angle, status = _search(obj, f, g, x, p, f_move)

        S[m - 1] = x - x_old
        Y[m - 1] = g - g_old
        ys = torch.dot(Y[m - 1], S[m - 1])
        yy = torch.dot(Y[m - 1], Y[m - 1])
        gamma = torch.abs(ys / yy)
        rho[m - 1] = 1.0 / ys

        f_move = f_old - f
        f_old = f
        g_rms = torch.linalg.norm(g * SCALE).item() / rms_n

        if status in ("BadIntpln", "IntplnErr"):
            nerr += 1
            if nerr >= maxerr:
                done = True
        else:
            nerr = 0
        if niter >= maxiter:
            status, done = "IterLimit", True
        if g_rms <= grdmin:
            status, done = "SmallGrad", True

        if trace is not None:
            trace.append((niter, f, g_rms, obj.ncalls, status))
        if verbose:
            show = (niter % every == 0) if every else (niter <= 20 or niter % 50 == 0)
            if done or show:
                x_move = torch.linalg.norm((x - x_old) / SCALE).item() / rms_n
                print(f"{niter:6d}{f:14.4f}{g_rms:11.4f}{f_move:12.4f}{x_move:9.4f}"
                      f"{angle:8.2f}{obj.ncalls:7d}   {status}")

    if verbose and banner:
        kind = "Normal Termination" if status == "SmallGrad" else "Incomplete Convergence"
        print(f"\n LBFGS  --  {kind} due to {status}\n")
        print(f" Final Function Value :  {f:16.4f}")
        print(f" Final RMS Gradient :    {g_rms:16.4f}")
        print(f" Final Gradient Norm :   {torch.linalg.norm(g * SCALE).item():16.4f}")
    return (x / SCALE).reshape(shape), f, g_rms, niter, status


# ============================================================================
# Structure object and Tinker .xyz reader (stands in for the xyzfile module)
# ============================================================================

class Structure:
    """Atoms, Tinker types and (symmetric) connectivity of one molecule."""

    def __init__(self, title, names, xyz, types, nbrs):
        nb = [list(dict.fromkeys(int(j) for j in lst)) for lst in nbrs]
        for i, lst in enumerate(nb):               # make the bond table symmetric
            for j in list(lst):
                if i not in nb[j]:
                    nb[j].append(i)
        self.title = title
        self.n = len(names)
        self.names = list(names)
        self.types = [int(t) for t in types]
        self.xyz = [[float(v) for v in p] for p in xyz]
        self.bonds = nb

    def bond_list(self):
        return sorted({(i, j) for i, lst in enumerate(self.bonds) for j in lst if i < j})


def read_xyz(path):
    """Tinker .xyz: atom count + title, then index name x y z type bonded atoms."""
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    title = lines[0][len(lines[0].split()[0]):].strip()
    start, f = 1, lines[1].split()
    if len(f) == 6:
        try:
            [float(v) for v in f]
            raise ValueError(f"{os.path.basename(path)}: periodic box found; "
                             "this program handles isolated systems only")
        except ValueError as ex:
            if "periodic" in str(ex):
                raise
    names, xyz, types, nbrs = [], [], [], []
    for i in range(n):
        t = lines[start + i].split()
        names.append(t[1])
        xyz.append([float(t[2]), float(t[3]), float(t[4])])
        types.append(int(t[5]))
        nbrs.append([int(v) - 1 for v in t[6:]])
    return Structure(title, names, xyz, types, nbrs)


# ============================================================================
# PROTEIN PREPARATION from PDB / mmCIF, following Tinker's pdbxyz
# (structio, tinkerh, atomtyping, hydrogens: read, complete, type, bond)
# ============================================================================

# --- alternative residue and atom names (pdbnames): converted to the names used here
_PN_RESIDUE = {
    # histidine
    "HSD": "HID", "HSE": "HIE", "HSP": "HIP", "HSH": "HIP", "HIH": "HIP",
    # other amino acids
    "CYN": "CYS", "CYM": "CYD", "LYP": "LYS", "LYN": "LYD",
    # caps
    "NMA": "NME",
    # water
    "H2O": "HOH", "WAT": "HOH", "TIP": "HOH", "DOD": "HOH",
    # ions
    "LI+": "LI", "F-": "F", "NA+": "NA", "SOD": "NA", "MG+": "MG", "CL-": "CL",
    "CLA": "CL", "K+": "K", "POT": "K", "CA+": "CA", "CAL": "CA", "FE+": "FE",
    "ZN+": "ZN", "BR-": "BR", "RB+": "RB", "SR+": "SR", "I-": "I", "CS+": "CS",
    "CES": "CS", "BA+": "BA",
}

# residues treated as protein for the generic atom conversions
_PN_PROTEIN = {"GLY", "ALA", "VAL", "LEU", "ILE", "SER", "THR", "CYS", "CYX", "CYD", "PRO",
           "PHE", "TYR", "TYD", "TRP", "HIS", "HID", "HIE", "HIP", "ASP", "ASH", "ASN",
           "GLU", "GLH", "GLN", "MET", "LYS", "LYD", "ARG", "ORN", "AIB", "PCA", "H2N",
           "FOR", "ACE", "COH", "NH2", "NME", "UNK"}

_PN_PROTEIN_ATOM = {
    "HN": "H", "D": "H",
    "1H": "H1", "HN1": "H1", "HT1": "H1",
    "2H": "H2", "HN2": "H2", "HT2": "H2",
    "3H": "H3", "HN3": "H3", "HT3": "H3",
    "O1": "O", "OT1": "O", "OCT1": "O",
    "O2": "OXT", "OT2": "OXT", "OCT2": "OXT", "OT": "OXT",
}

_B = {"1HB": "HB2", "HB1": "HB3", "2HB": "HB3"}
_G = {"1HG": "HG2", "HG1": "HG3", "2HG": "HG3"}
_D = {"1HD": "HD2", "HD1": "HD3", "2HD": "HD3"}

_PN_RESIDUE_ATOM = {
    "GLY": {"1HA": "HA2", "HA1": "HA3", "2HA": "HA3"},
    "ALA": {"1HB": "HB1", "2HB": "HB2", "3HB": "HB3"},
    "VAL": {"1HG1": "HG11", "2HG1": "HG12", "3HG1": "HG13",
            "1HG2": "HG21", "2HG2": "HG22", "3HG2": "HG23"},
    "LEU": {**_B, "1HD1": "HD11", "2HD1": "HD12", "3HD1": "HD13",
            "1HD2": "HD21", "2HD2": "HD22", "3HD2": "HD23"},
    "ILE": {"CD": "CD1", "1HG1": "HG12", "HG11": "HG13", "2HG1": "HG13",
            "1HG2": "HG21", "2HG2": "HG22", "3HG2": "HG23",
            "1HD1": "HD11", "HD1": "HD11", "2HD1": "HD12", "HD2": "HD12",
            "3HD1": "HD13", "HD3": "HD13"},
    "SER": {"OG1": "OG", **_B, "HG1": "HG", "HOG": "HG"},
    "THR": {"OG": "OG1", "CG": "CG2", "HOG": "HG1", "HOG1": "HG1",
            "1HG2": "HG21", "2HG2": "HG22", "3HG2": "HG23"},
    "CYS": {"SG1": "SG", **_B, "HG1": "HG", "HSG": "HG"},
    "PRO": {**_B, **_G, **_D, "HT1": "H2", "HT2": "H3"},
    "PHE": dict(_B),
    "TYR": {"HOH": "HH", **_B},
    "TRP": {**_B, "HNE": "HE1"},
    "HIS": {**_B, "HD": "HD2", "HE": "HE1", "HND": "HD1", "HND1": "HD1",
            "HNE": "HE2", "HNE2": "HE2"},
    "HID": {**_B, "HD": "HD2", "HE": "HE1", "HND": "HD1", "HND1": "HD1"},
    "HIE": {**_B, "HD": "HD2", "HE": "HE1", "HNE": "HE2", "HNE2": "HE2"},
    "ASP": dict(_B),
    "ASN": {"OD": "OD1", "ND": "ND2", **_B, "1HD2": "HD21", "HND1": "HD21",
            "2HD2": "HD22", "HND2": "HD22"},
    "GLU": {**_B, **_G},
    "GLN": {"OE": "OE1", "NE": "NE2", **_B, **_G, "1HE2": "HE21", "HNE1": "HE21",
            "2HE2": "HE22", "HNE2": "HE22"},
    "MET": {**_B, **_G, "1HE": "HE1", "2HE": "HE2", "3HE": "HE3"},
    "LYS": {**_B, **_G, **_D, "1HE": "HE2", "HE1": "HE3", "2HE": "HE3",
            "1HZ": "HZ1", "HNZ1": "HZ1", "2HZ": "HZ2", "HNZ2": "HZ2",
            "3HZ": "HZ3", "HNZ3": "HZ3"},
    "ARG": {**_B, **_G, **_D, "1HH1": "HH11", "HN11": "HH11", "2HH1": "HH12",
            "HN12": "HH12", "1HH2": "HH21", "HN21": "HH21", "2HH2": "HH22",
            "HN22": "HH22"},
    "ACE": {"CY": "C", "CAY": "CH3", "CA": "CH3", "OY": "O",
            "1H": "H1", "HY1": "H1", "1HH3": "H1", "HH31": "H1",
            "2H": "H2", "HY2": "H2", "2HH3": "H2", "HH32": "H2",
            "3H": "H3", "HY3": "H3", "3HH3": "H3", "HH33": "H3"},
    "NME": {"NT": "N", "CT": "CH3", "CAT": "CH3", "CA": "CH3", "HNT": "H",
            "1H": "H1", "1HA": "H1", "HT1": "H1", "1HH3": "H1", "HH31": "H1",
            "2H": "H2", "2HA": "H2", "HT2": "H2", "2HH3": "H2", "HH32": "H2",
            "3H": "H3", "3HA": "H3", "HT3": "H3", "3HH3": "H3", "HH33": "H3"},
    "NH2": {"NT": "N", "1H": "H1", "2H": "H2", "HT1": "H1", "HT2": "H2"},
    "HOH": {"OT": "O", "OW": "O", "OH2": "O", "OD2": "O", "HT": "H", "HW": "H",
            "HW1": "H", "HW2": "H", "H1": "H", "H2": "H", "DT": "H", "DW": "H",
            "DW1": "H", "DW2": "H", "D1": "H", "D2": "H"},
}


def _pn_residue(name):
    """Standard residue name for a residue name read from a file."""
    return _PN_RESIDUE.get(name, name)


def _pn_atom(resname, name):
    """Standard atom name; resname must already be converted with residue()."""
    if resname in _PN_PROTEIN:
        name = _PN_PROTEIN_ATOM.get(name, name)
    return _PN_RESIDUE_ATOM.get(resname, {}).get(name, name)


_PN_RESIDUE_ATOM["HIP"] = _PN_RESIDUE_ATOM["HIS"]       # Tinker's HIS is HIP here


class _names:
    residue = staticmethod(_pn_residue)
    atom = staticmethod(_pn_atom)


class Atom:
    __slots__ = ("name", "resname", "chain", "resseq", "icode", "element", "xyz", "seg")

    def __init__(self, name, resname, chain, resseq, icode, element, xyz, seg=None):
        self.name, self.resname, self.chain = name, resname, chain
        self.resseq, self.icode = resseq, icode
        self.element, self.xyz = element, xyz
        self.seg = chain if seg is None else seg

    def __repr__(self):
        return f"<Atom {self.name} {self.resname} {self.chain}{self.resseq}{self.icode}>"


CAPS_HET = ("ACE", "NME", "NH2")      # caps often written as HETATM
# water and ions are hetero groups even when written as ATOM records (as in Tinker)
WATER_IONS = {"HOH", "LI", "F", "NA", "MG", "CL", "K", "CA", "FE", "ZN", "BR", "I",
              "RB", "SR", "CS", "BA"}
_BLANK_ALT = ("", " ", ".", "?")


class _AltFilter:
    """Keep one alternate location per residue: the first label seen in it,
    whatever that label is (A, B, 1...). Choosing per residue rather than per
    atom avoids hybrids when alternates are different residue types."""

    def __init__(self):
        self.chosen = {}

    def keep(self, residue, alt):
        if alt in _BLANK_ALT:
            return True
        return self.chosen.setdefault(residue, alt) == alt


def _element(name, given):
    g = (given or "").strip().upper()
    if g and g not in (".", "?"):
        return g
    for ch in name:
        if ch.isalpha():
            return ch.upper()
    return "X"


def _accept(record, resname, name, element, skipped):
    resname = _names.residue(resname)          # alternative names, as Tinker reads them
    name = _names.atom(resname, name)
    if resname in WATER_IONS:
        record = "HETATM"
    if record == "HETATM":
        if resname in CAPS_HET:
            return resname, name, element
        skipped[resname] += 1
        return None
    return resname, name, element


def read_pdb(path):
    """Read ATOM/HETATM records. Chains are told apart by the chain letter AND by TER
    records / letter changes, so a file whose chains share one letter (or have none) is
    still read as separate chains instead of being merged into one."""
    atoms, skipped, alt = [], Counter(), _AltFilter()
    with open(path) as fh:
        lines = fh.readlines()
    used = {l[21].strip() for l in lines if l[:6].strip() in ("ATOM", "HETATM") and l[21].strip()}
    spare = iter([c for c in string.ascii_uppercase + string.ascii_lowercase + string.digits
                  if c not in used])
    block, prev_letter = 0, None         # block = run of records between TER / chain changes
    blk_chain, owners = {}, {}           # block -> chain id given; original letter -> first block
    for l in lines:
        rec = l[:6].strip()
        if rec == "ENDMDL":
            break
        if rec == "TER":
            block += 1
            continue
        if rec not in ("ATOM", "HETATM"):
            continue
        letter = l[21].strip()
        if letter != prev_letter:
            if prev_letter is not None:
                block += 1
            prev_letter = letter
        if not alt.keep((block, l[21], l[22:27]), l[16]):
            continue
        name, res = l[12:16].strip(), l[17:20].strip()
        r = _accept(rec, res, name, _element(name, l[76:78] if len(l) > 76 else ""), skipped)
        if r is None:
            continue
        res, name, elem = r
        if block not in blk_chain:
            if letter in owners and owners[letter] != block and res not in CAPS_HET:
                blk_chain[block] = next(spare, letter)     # same letter reused by a new chain
            else:
                owners.setdefault(letter, block)
                blk_chain[block] = letter
        atoms.append(Atom(name, res, blk_chain[block], int(l[22:26]), l[26].strip(),
                          elem, (float(l[30:38]), float(l[38:46]), float(l[46:54]))))
    return atoms, skipped


def _cif_atom_rows(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) \
                and lines[i + 1].startswith("_atom_site."):
            cols, i = [], i + 1
            while i < len(lines) and lines[i].startswith("_atom_site."):
                cols.append(lines[i].split(".", 1)[1].strip())
                i += 1
            rows = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or s.startswith(("#", "loop_", "_", "data_")):
                    break
                rows.append(dict(zip(cols, shlex.split(s))))
                i += 1
            return rows
        i += 1
    raise ValueError(f"{path}: no _atom_site loop found")


def read_cif(path):
    rows = _cif_atom_rows(path)
    model = rows[0].get("pdbx_PDB_model_num") if rows else None
    atoms, skipped, alt = [], Counter(), _AltFilter()
    for r in rows:
        if r.get("pdbx_PDB_model_num") != model:
            continue
        residue = (r.get("auth_asym_id", r.get("label_asym_id")),
                   r.get("auth_seq_id", r.get("label_seq_id")),
                   r.get("pdbx_PDB_ins_code", "?"))
        if not alt.keep(residue, r.get("label_alt_id", ".")):
            continue
        name = r.get("auth_atom_id", r.get("label_atom_id"))
        res = r.get("auth_comp_id", r.get("label_comp_id"))
        acc = _accept(r.get("group_PDB", "ATOM"), res, name,
                      _element(name, r.get("type_symbol", "")), skipped)
        if acc is None:
            continue
        res, name, elem = acc
        ic = r.get("pdbx_PDB_ins_code", "?")
        atoms.append(Atom(name, res, r.get("auth_asym_id", r.get("label_asym_id")),
                          int(r.get("auth_seq_id", r.get("label_seq_id"))),
                          "" if ic in ("?", ".") else ic, elem,
                          (float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"]))))
    return atoms, skipped


def read_structure(path):
    """(atoms, skipped residue counts) from a .pdb/.ent or .cif/.mmcif file."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pdb", ".ent"):
        return read_pdb(path)
    if ext in (".cif", ".mmcif"):
        return read_cif(path)
    raise ValueError(f"{path}: unsupported format (expected .pdb or .cif)")


# ----- hydrogen placement as Tinker's pdbxyz (tinkerh)
EPS = 1e-8


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _unit(a):
    r = math.sqrt(_dot(a, a))
    return (a[0] / r, a[1] / r, a[2] / r)


def xyzatm(pa, bond, pb, angle1, pc, angle2, chiral):
    """Position of a new atom bonded to pa, from internal coordinates.
    chiral 0: angle2 is the dihedral (new, pa, pb, pc).
    chiral +-1: angle2 is a second bond angle (new, pa, pc); sign picks the side."""
    s1, c1 = math.sin(math.radians(angle1)), math.cos(math.radians(angle1))
    s2, c2 = math.sin(math.radians(angle2)), math.cos(math.radians(angle2))
    if chiral == 0:
        ab, bc = _unit(_sub(pa, pb)), _unit(_sub(pb, pc))
        t = _cross(bc, ab)
        sine = math.sqrt(max(1.0 - _dot(ab, bc) ** 2, EPS))
        t = (t[0] / sine, t[1] / sine, t[2] / sine)
        u = _cross(t, ab)
        return tuple(pa[i] + bond * (u[i] * s1 * c2 + t[i] * s1 * s2 - ab[i] * c1) for i in range(3))
    ba, ac = _unit(_sub(pb, pa)), _unit(_sub(pa, pc))
    t = _cross(ac, ba)
    cosine = _dot(ba, ac)
    sine2 = max(1.0 - cosine ** 2, EPS)
    a = (-c2 - cosine * c1) / sine2
    b = (c1 + cosine * c2) / sine2
    c = (1.0 + a * c2 - b * c1) / sine2
    if c > EPS:
        c = chiral * math.sqrt(c)
    elif c < -EPS:
        n = math.sqrt(sum((a * ac[i] + b * ba[i]) ** 2 for i in range(3)))
        a, b, c = a / n, b / n, 0.0
    else:
        c = 0.0
    return tuple(pa[i] + bond * (a * ac[i] + b * ba[i] + c * t[i]) for i in range(3))


# Side-chain build sequences from pdbxyz.f "addside".
# ("old", name)                               heavy atom from the file
# ("new", name, ia, bond, ib, a1, ic, a2, ch)  hydrogen; refs are "cai", "ni",
#                                             "ci", or -k for "n-k" (k steps back)
def _o(*names): return [("old", n) for n in names]
def _n(name, ia, bond, ib, a1, ic, a2, ch): return ("new", name, ia, bond, ib, a1, ic, a2, ch)

_CH2_B = lambda k: [_n("HB2", -k, 1.10, "cai", 107.9, -k + 1, 110.0, 1),
                    _n("HB3", -k - 1, 1.10, "cai", 107.9, -k, 110.0, -1)]

SIDE = {
    "GLY": [_n("HA3", "cai", 1.10, "ni", 109.5, "ci", 109.5, 1)],
    "ALA": _o("CB") + [_n("HB1", -1, 1.10, "cai", 110.2, "ni", 180.0, 0),
                       _n("HB2", -2, 1.10, "cai", 110.2, "ni", 60.0, 0),
                       _n("HB3", -3, 1.10, "cai", 110.2, "ni", -60.0, 0)],
    "VAL": _o("CB", "CG1", "CG2") + [
        _n("HB", -3, 1.10, "cai", 107.0, -2, 108.2, 1),
        _n("HG11", -3, 1.10, -4, 111.6, "cai", 180.0, 0), _n("HG12", -4, 1.10, -5, 111.6, "cai", 60.0, 0),
        _n("HG13", -5, 1.10, -6, 111.6, "cai", -60.0, 0), _n("HG21", -5, 1.10, -7, 111.6, "cai", 180.0, 0),
        _n("HG22", -6, 1.10, -8, 111.6, "cai", 60.0, 0), _n("HG23", -7, 1.10, -9, 111.6, "cai", -60.0, 0)],
    "LEU": _o("CB", "CG", "CD1", "CD2") + [
        _n("HB2", -4, 1.10, "cai", 107.9, -3, 110.0, 1), _n("HB3", -5, 1.10, "cai", 107.9, -4, 110.0, -1),
        _n("HG", -5, 1.10, -6, 107.0, -4, 108.2, 1),
        _n("HD11", -5, 1.10, -6, 111.6, -7, 180.0, 0), _n("HD12", -6, 1.10, -7, 111.6, -8, 60.0, 0),
        _n("HD13", -7, 1.10, -8, 111.6, -9, -60.0, 0), _n("HD21", -7, 1.10, -9, 111.6, -10, 180.0, 0),
        _n("HD22", -8, 1.10, -10, 111.6, -11, 60.0, 0), _n("HD23", -9, 1.10, -11, 111.6, -12, -60.0, 0)],
    "ILE": _o("CB", "CG1", "CG2", "CD1") + [
        _n("HB", -4, 1.10, "cai", 107.0, -3, 108.2, -1),
        _n("HG12", -4, 1.10, -5, 109.5, -2, 109.5, 1), _n("HG13", -5, 1.10, -6, 109.5, -3, 109.5, -1),
        _n("HG21", -5, 1.10, -7, 111.6, "cai", 180.0, 0), _n("HG22", -6, 1.10, -8, 111.6, "cai", 60.0, 0),
        _n("HG23", -7, 1.10, -9, 111.6, "cai", -60.0, 0), _n("HD11", -7, 1.10, -9, 111.6, -10, 180.0, 0),
        _n("HD12", -8, 1.10, -10, 111.6, -11, 60.0, 0), _n("HD13", -9, 1.10, -11, 111.6, -12, -60.0, 0)],
    "SER": _o("CB", "OG") + [
        _n("HB2", -2, 1.10, "cai", 109.2, -1, 109.5, 1), _n("HB3", -3, 1.10, "cai", 109.2, -2, 109.5, -1),
        _n("HG", -3, 0.94, -4, 106.9, "cai", 180.0, 0)],
    "THR": _o("CB", "OG1", "CG2") + [
        _n("HB", -3, 1.10, "cai", 107.0, -2, 108.2, -1), _n("HG1", -3, 0.94, -4, 106.9, "cai", 180.0, 0),
        _n("HG21", -3, 1.10, -5, 111.6, "cai", 180.0, 0), _n("HG22", -4, 1.10, -6, 111.6, "cai", 60.0, 0),
        _n("HG23", -5, 1.10, -7, 111.6, "cai", -60.0, 0)],
    "CYS": _o("CB", "SG") + [
        _n("HB2", -2, 1.10, "cai", 109.5, -1, 107.5, 1), _n("HB3", -3, 1.10, "cai", 109.5, -2, 107.5, -1),
        _n("HG", -3, 1.34, -4, 96.0, "cai", 180.0, 0)],
    "CYX": _o("CB", "SG") + [
        _n("HB2", -2, 1.10, "cai", 109.5, -1, 107.5, 1), _n("HB3", -3, 1.10, "cai", 109.5, -2, 107.5, -1)],
    "PRO": _o("CB", "CG", "CD") + [
        _n("HB2", -3, 1.10, "cai", 111.2, -2, 111.2, 1), _n("HB3", -4, 1.10, "cai", 111.2, -3, 111.2, -1),
        _n("HG2", -4, 1.10, -5, 111.2, -3, 111.2, 1), _n("HG3", -5, 1.10, -6, 111.2, -4, 111.2, -1),
        _n("HD2", -5, 1.10, -6, 111.2, "ni", 111.2, 1), _n("HD3", -6, 1.10, -7, 111.2, "ni", 111.2, -1)],
    "PHE": _o("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ") + [
        _n("HB2", -7, 1.10, "cai", 107.9, -6, 110.0, 1), _n("HB3", -8, 1.10, "cai", 107.9, -7, 110.0, -1),
        _n("HD1", -7, 1.09, -8, 120.0, -9, 0.0, 0), _n("HD2", -7, 1.09, -9, 120.0, -10, 0.0, 0),
        _n("HE1", -7, 1.09, -9, 120.0, -10, 180.0, 0), _n("HE2", -7, 1.09, -9, 120.0, -11, 180.0, 0),
        _n("HZ", -7, 1.09, -8, 120.0, -10, 180.0, 0)],
    "TYR": _o("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH") + [
        _n("HB2", -8, 1.10, "cai", 107.9, -7, 110.0, 1), _n("HB3", -9, 1.10, "cai", 107.9, -8, 110.0, -1),
        _n("HD1", -8, 1.09, -9, 120.0, -10, 0.0, 0), _n("HD2", -8, 1.09, -10, 120.0, -11, 0.0, 0),
        _n("HE1", -8, 1.09, -10, 120.0, -11, 180.0, 0), _n("HE2", -8, 1.09, -10, 120.0, -12, 180.0, 0),
        _n("HH", -7, 0.97, -8, 108.0, -9, 0.0, 0)],
    "TRP": _o("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2") + [
        _n("HB2", -10, 1.10, "cai", 107.9, -9, 110.0, 1), _n("HB3", -11, 1.10, "cai", 107.9, -10, 110.0, -1),
        _n("HD1", -10, 1.09, -11, 126.0, -12, 0.0, 0), _n("HE1", -9, 1.01, -11, 126.3, -12, 180.0, 0),
        _n("HE3", -8, 1.09, -6, 120.0, -5, 180.0, 0), _n("HZ2", -8, 1.09, -6, 120.0, -7, 180.0, 0),
        _n("HZ3", -8, 1.09, -7, 120.0, -9, 180.0, 0), _n("HH2", -8, 1.09, -9, 120.0, -11, 180.0, 0)],
    "HIP": _o("CB", "CG", "ND1", "CD2", "CE1", "NE2") + [
        _n("HB2", -6, 1.10, "cai", 107.9, -5, 110.0, 1), _n("HB3", -7, 1.10, "cai", 107.9, -6, 110.0, -1),
        _n("HD1", -6, 1.02, -4, 126.0, -3, 180.0, 0), _n("HD2", -6, 1.09, -4, 126.0, -5, 180.0, 0),
        _n("HE1", -6, 1.09, -5, 126.0, -7, 180.0, 0), _n("HE2", -6, 1.02, -7, 126.0, -9, 180.0, 0)],
    "HID": _o("CB", "CG", "ND1", "CD2", "CE1", "NE2") + [
        _n("HB2", -6, 1.10, "cai", 107.9, -5, 110.0, 1), _n("HB3", -7, 1.10, "cai", 107.9, -6, 110.0, -1),
        _n("HD1", -6, 1.02, -4, 126.0, -3, 180.0, 0), _n("HD2", -6, 1.09, -4, 126.0, -5, 180.0, 0),
        _n("HE1", -6, 1.09, -5, 126.0, -7, 180.0, 0)],
    "HIE": _o("CB", "CG", "ND1", "CD2", "CE1", "NE2") + [
        _n("HB2", -6, 1.10, "cai", 107.9, -5, 110.0, 1), _n("HB3", -7, 1.10, "cai", 107.9, -6, 110.0, -1),
        _n("HD2", -5, 1.09, -3, 126.0, -4, 180.0, 0), _n("HE1", -5, 1.09, -4, 126.0, -6, 180.0, 0),
        _n("HE2", -5, 1.02, -6, 126.0, -8, 180.0, 0)],
    "ASP": _o("CB", "CG", "OD1", "OD2") + _CH2_B(4),
    "ASN": _o("CB", "CG", "OD1", "ND2") + _CH2_B(4) + [
        _n("HD21", -3, 1.01, -5, 120.9, -6, 0.0, 0), _n("HD22", -4, 1.01, -6, 120.3, -7, 180.0, 0)],
    "GLU": _o("CB", "CG", "CD", "OE1", "OE2") + _CH2_B(5) + [
        _n("HG2", -6, 1.10, -7, 109.5, -5, 109.5, 1), _n("HG3", -7, 1.10, -8, 109.5, -6, 109.5, -1)],
    "GLN": _o("CB", "CG", "CD", "OE1", "NE2") + _CH2_B(5) + [
        _n("HG2", -6, 1.10, -7, 109.5, -5, 109.5, 1), _n("HG3", -7, 1.10, -8, 109.5, -6, 109.5, -1),
        _n("HE21", -5, 1.01, -7, 120.9, -8, 0.0, 0), _n("HE22", -6, 1.01, -8, 120.3, -9, 180.0, 0)],
    "MET": _o("CB", "CG", "SD", "CE") + _CH2_B(4) + [
        _n("HG2", -5, 1.10, -6, 109.5, -4, 109.5, 1), _n("HG3", -6, 1.10, -7, 109.5, -5, 109.5, -1),
        _n("HE1", -5, 1.10, -6, 110.2, -7, 180.0, 0), _n("HE2", -6, 1.10, -7, 110.2, -8, 60.0, 0),
        _n("HE3", -7, 1.10, -8, 110.2, -9, -60.0, 0)],
    "LYS": _o("CB", "CG", "CD", "CE", "NZ") + _CH2_B(5) + [
        _n("HG2", -6, 1.10, -7, 109.5, -5, 109.5, 1), _n("HG3", -7, 1.10, -8, 109.5, -6, 109.5, -1),
        _n("HD2", -7, 1.10, -8, 109.5, -6, 109.5, 1), _n("HD3", -8, 1.10, -9, 109.5, -7, 109.5, -1),
        _n("HE2", -8, 1.10, -9, 110.9, -7, 107.3, 1), _n("HE3", -9, 1.10, -10, 110.9, -8, 107.3, -1),
        _n("HZ1", -9, 1.04, -10, 110.5, -11, 180.0, 0), _n("HZ2", -10, 1.04, -11, 110.5, -12, 60.0, 0),
        _n("HZ3", -11, 1.04, -12, 110.5, -13, -60.0, 0)],
    "ARG": _o("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2") + _CH2_B(7) + [
        _n("HG2", -8, 1.10, -9, 109.5, -7, 109.5, 1), _n("HG3", -9, 1.10, -10, 109.5, -8, 109.5, -1),
        _n("HD2", -9, 1.10, -10, 109.5, -8, 109.5, 1), _n("HD3", -10, 1.10, -11, 109.5, -9, 109.5, -1),
        _n("HE", -10, 1.01, -11, 118.5, -9, 120.0, 1),
        _n("HH11", -9, 1.01, -10, 122.5, -11, 0.0, 0), _n("HH12", -10, 1.01, -11, 118.8, -12, 180.0, 0),
        _n("HH21", -10, 1.01, -12, 122.5, -13, 0.0, 0), _n("HH22", -11, 1.01, -13, 118.8, -14, 180.0, 0)],
}
_REF = {"cai": "CA", "ni": "N", "ci": "C"}


def place_cap(rn, pos, prev_c, prev_ca):
    """Missing hydrogens of an ACE, NME or NH2 cap, as pdbxyz builds them.
    prev_c / prev_ca: C and CA of the residue before an NME or NH2 cap."""
    pos = dict(pos)
    out = []
    if prev_c is not None:
        pos["-C"] = prev_c
    if prev_ca is not None:
        pos["-CA"] = prev_ca

    def put(name, ia, bond, ib, a1, ic, a2, ch):
        if name in pos or any(x not in pos for x in (ia, ib, ic)):
            return
        xyz = xyzatm(pos[ia], bond, pos[ib], a1, pos[ic], a2, ch)
        pos[name] = xyz
        out.append((name, "H", xyz))

    if rn == "ACE":
        if "H" in pos and "H1" not in pos:
            pos["H1"] = pos["H"]
        for nm, tor in (("H1", 180.0), ("H2", 60.0), ("H3", -60.0)):
            put(nm, "CH3", 1.10, "C", 109.5, "O", tor, 0)
    elif rn == "NME":
        m = "CH3" if "CH3" in pos else "C"                 # CCD names the methyl carbon C
        put("H", "N", 1.01, "-C", 119.0, m, 119.0, 1)
        for nm, tor in (("H1", 180.0), ("H2", 60.0), ("H3", -60.0)):
            put(nm, m, 1.10, "N", 109.5, "-C", tor, 0)
    elif rn == "NH2":
        if "H" in pos and "H1" not in pos:
            pos["H1"] = pos["H"]
        put("H1", "N", 1.01, "-C", 120.9, "-CA", 0.0, 0)
        put("H2", "N", 1.01, "-C", 120.3, "-CA", 180.0, 0)
    return out


def place(tkey, pos, prev_c, nterm, cterm):
    """Missing hydrogens (and OXT) of one residue, built as pdbxyz builds them.
    pos: {name: xyz} of atoms present; prev_c: C of the preceding residue.
    Returns [(name, element, xyz)]."""
    pos = dict(pos)
    out = []

    def put(name, ia, bond, ib, a1, ic, a2, ch, elem="H"):
        if name in pos:                                    # in the file: kept, as newatm does
            return
        xyz = xyzatm(pos[ia], bond, pos[ib], a1, pos[ic], a2, ch)
        pos[name] = xyz
        out.append((name, elem, xyz))

    # backbone (ribosome)
    if nterm:
        if tkey == "PRO":
            put("H2", "N", 1.01, "CA", 109.5, "C", 0.0, 0)
            put("H3", "N", 1.01, "CA", 109.5, "C", -120.0, 0)
        else:
            if "H" in pos and "H1" not in pos:
                pos["H1"] = pos["H"]                        # pdbxyz accepts H as H1
            put("H1", "N", 1.01, "CA", 109.5, "C", 180.0, 0)
            put("H2", "N", 1.01, "CA", 109.5, "C", 60.0, 0)
            put("H3", "N", 1.01, "CA", 109.5, "C", -60.0, 0)
    elif tkey != "PRO" and prev_c is not None:              # proline has no amide H
        pos["-C"] = prev_c
        put("H", "N", 1.01, "-C", 119.0, "CA", 119.0, 1)
    put("HA2" if tkey == "GLY" else "HA", "CA", 1.10, "N", 109.5, "C", 109.5, -1)

    # side chain (addside)
    seq = []
    for op in SIDE.get(tkey, []):
        if op[0] == "old":
            seq.append(op[1])
            continue
        _, name, ia, bond, ib, a1, ic, a2, ch = op
        r = lambda x: _REF[x] if isinstance(x, str) else seq[x]
        put(name, r(ia), bond, r(ib), a1, r(ic), a2, ch)
        seq.append(name)

    if cterm:
        put("OXT", "C", 1.25, "CA", 117.0, "O", 126.0, 1, elem="O")
    return out


_tinker_place, _tinker_cap = place, place_cap        # names used by add_hydrogens

# ----- atom types and bonds (atomtyping)
RES = {"GLY": "Glycine", "ALA": "Alanine", "VAL": "Valine", "LEU": "Leucine",
       "ILE": "Isoleucine", "SER": "Serine", "THR": "Threonine", "PRO": "Proline",
       "PHE": "Phenylalanine", "TYR": "Tyrosine", "TRP": "Tryptophan",
       "ASP": "Aspartic Acid", "GLU": "Glutamic Acid", "ASN": "Asparagine",
       "GLN": "Glutamine", "MET": "Methionine", "LYS": "Lysine", "ARG": "Arginine"}
BACKBONE = {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HN", "HA", "HA2", "HA3"}
RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}

CAPS = {"ACE": "Acetyl N-Terminus", "NME": "N-MeAmide C-Terminus", "NH2": "Amide C-Terminus"}
# Explicit names for caps: in this parameter file NME's methyl hydrogens are
# 'H' and its amide hydrogen is 'HN', so the generic rules would swap them.
CAP_NAMES = {
    "ACE": {"C": "C", "O": "O", "CH3": "CH3", "H1": "H", "H2": "H", "H3": "H",
            "HH31": "H", "HH32": "H", "HH33": "H"},
    "NME": {"N": "N", "H": "HN", "C": "CH3", "CH3": "CH3", "H1": "H", "H2": "H",
            "H3": "H", "HH31": "H", "HH32": "H", "HH33": "H"},
    "NH2": {"N": "N", "H1": "HN", "H2": "HN"},
}


def cyclic_pairs(atoms, order, groups):
    """(first, last) residue keys of cyclic segments: the first residue's N
    within 3.0 A of the last residue's C, as pdbxyz tests it."""
    first, last = {}, {}
    for k in order:
        sg = atoms[groups[k][0]].seg
        first.setdefault(sg, k)
        last[sg] = k
    out = []
    for sg, k0 in first.items():
        k1 = last[sg]
        if k0 == k1:
            continue
        n = next((i for i in groups[k0] if atoms[i].name == "N"), None)
        c = next((i for i in groups[k1] if atoms[i].name == "C"), None)
        if n is not None and c is not None and _dist(atoms[n].xyz, atoms[c].xyz) <= 3.0:
            out.append((k0, k1, n, c))
    return out


def segment_ends(atoms, order, groups):
    """N- and C-terminal residue keys: first/last residue of each segment,
    unless that residue is a cap or the segment is cyclic."""
    first, last = {}, {}
    for k in order:
        sg = atoms[groups[k][0]].seg
        first.setdefault(sg, k)
        last[sg] = k
    cyc = {k for p in cyclic_pairs(atoms, order, groups) for k in p[:2]}
    is_cap = lambda k: atoms[groups[k][0]].resname in CAPS
    return ({k for k in first.values() if not is_cap(k) and k not in cyc},
            {k for k in last.values() if not is_cap(k) and k not in cyc})


def _linkable(a, b):
    """Bonds allowed between different residues: peptide C-N and S-S."""
    if a.name == "SG" and b.name == "SG":
        return True
    return ((a.name == "C" and a.resname != "NME" and b.name == "N") or
            (b.name == "C" and b.resname != "NME" and a.name == "N"))


class Biotypes:
    def __init__(self, prmfile):
        self.res, self.names = defaultdict(dict), {}
        with open(prmfile) as fh:
            lines = fh.readlines()
        for line in lines:
            m = re.match(r'biotype\s+\d+\s+(\S+)\s+"([^"]+)"\s+(\d+)', line)
            if m:
                self.res[m.group(2)][m.group(1)] = int(m.group(3))
                continue
            m = re.match(r'atom\s+(\d+)\s+(?:\d+\s+)?(\S+)', line)
            if m:
                self.names[int(m.group(1))] = m.group(2)


def _dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def _lookup(table, name):
    if name in table:
        return table[name]
    cands = []
    if name in ("H", "H1", "H2", "H3"):
        cands.append("HN")
    if name == "O":
        cands.append("OXT")
    n = name
    while n and n[-1].isdigit():
        n = n[:-1]
        cands.append(n)
    for c in cands:
        if c in table:
            return table[c]
    return None


def terminal_desc(bt, which, code, desc):
    """Exact terminal description, e.g. 'N-Terminal HIS (+)' or 'N-Terminal GLY'."""
    base = f"{which}-Terminal {code}"
    m = re.search(r"\(([^)]+)\)", desc)
    if m and f"{base} ({m.group(1)})" in bt.res:
        return f"{base} ({m.group(1)})"
    return base if base in bt.res else None


def _describe(rn, names, bridged):
    if rn in ("HIS", "HID", "HIE", "HIP"):
        fixed = {"HID": "Histidine (HD)", "HIE": "Histidine (HE)", "HIP": "Histidine (+)"}
        if rn in fixed:
            return fixed[rn], "HIS"
        d, e = "HD1" in names, "HE2" in names
        if d and e:
            return "Histidine (+)", "HIS"
        if d or e:
            return ("Histidine (HD)" if d else "Histidine (HE)"), "HIS"
        return None, "no ring hydrogen, protonation state unknown"
    if rn in ("CYS", "CYX"):
        return (("Cystine (SS)", "CYX") if (rn == "CYX" or bridged)
                else ("Cysteine (SH)", "CYS"))
    if rn in RES:
        return RES[rn], rn
    return None, "residue not supported"


def _residues(atoms):
    order, groups = [], {}
    for i, a in enumerate(atoms):
        k = (a.chain, a.resseq, a.icode)
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(i)
    return order, groups


def assign_types(atoms, bt):
    """Tinker atom types for every atom, as pdbxyz assigns them. Returns
    (types, problems)."""
    order, groups = _residues(atoms)
    nt_keys, ct_keys = segment_ends(atoms, order, groups)

    sg = [(k, atoms[i].xyz) for k in order for i in groups[k]
          if atoms[i].name == "SG" and atoms[i].resname in ("CYS", "CYX")]
    bridged = set()
    for a in range(len(sg)):
        for b in range(a + 1, len(sg)):
            if _dist(sg[a][1], sg[b][1]) <= 3.0:
                bridged |= {sg[a][0], sg[b][0]}

    types, problems = [None] * len(atoms), []
    for k in order:
        idx = groups[k]
        rn = atoms[idx[0]].resname
        tag = f"{rn} {k[0]}{k[1]}{k[2]}"
        if rn in CAPS:
            table = bt.res.get(CAPS[rn], {})
            for i in idx:
                t = table.get(CAP_NAMES[rn].get(atoms[i].name, atoms[i].name))
                if t is None:
                    problems.append(f"{tag} atom {atoms[i].name}: no biotype")
                types[i] = t
            continue
        desc, code = _describe(rn, {atoms[i].name for i in idx}, k in bridged)
        if desc is None:
            problems.append(f"{tag}: {code}")
            continue
        main = bt.res.get(desc)
        nterm = cterm = None
        if k in nt_keys:
            nterm = bt.res.get(terminal_desc(bt, "N", code, desc))
            if nterm is None:
                problems.append(f"{tag}: no N-terminal parameters for {desc}")
                continue
        if k in ct_keys:
            cterm = bt.res.get(terminal_desc(bt, "C", code, desc))
            if cterm is None:
                problems.append(f"{tag}: no C-terminal parameters for {desc}")
                continue
        for i in idx:
            nm, t = atoms[i].name, None
            if rn == "GLY" and nm == "HA3":
                # pdbxyz (addside): HA3 takes the N-terminal type in the first
                # residue of the file and the C-terminal type in the last one,
                # whatever the chain ends or cyclisation; elsewhere the mid type
                which = "C" if k == order[-1] else "N" if k == order[0] else None
                tab = bt.res.get(terminal_desc(bt, which, code, desc)) if which else None
                t = _lookup(tab, nm) if tab else None
                if t is None and main:
                    t = _lookup(main, nm)
                if t is None:
                    problems.append(f"{tag} atom {nm}: no biotype")
                types[i] = t
                continue
            if rn == "PRO" and nm in ("CD", "HD2", "HD3") and k == order[0]:
                # pdbxyz (addside): CD and HD2/HD3 of proline take the N-terminal PRO
                # types (469, 470) when it is residue 1 of the file (ires .eq. 1)
                tab = bt.res.get(terminal_desc(bt, "N", code, desc))
                t = _lookup(tab, nm) if tab else None
                if t is not None:
                    types[i] = t
                    continue
            if nm in BACKBONE:
                for tab in (nterm, cterm):
                    if tab and t is None:
                        t = _lookup(tab, nm)
            if t is None and main:
                t = _lookup(main, nm)
            if t is None:
                problems.append(f"{tag} atom {nm}: no biotype")
            types[i] = t
    return types, problems


def build_bonds(atoms, tol=0.4, cell=2.6, same_chain=False):
    """Bonds from geometry. same_chain=True: no peptide bond between different
    chains, however close (pdbxyz bonds residues only along a chain)."""
    rk = [(a.chain, a.resseq, a.icode) for a in atoms]
    grid = defaultdict(list)
    key = lambda p: (int(p[0] // cell), int(p[1] // cell), int(p[2] // cell))
    for i, a in enumerate(atoms):
        grid[key(a.xyz)].append(i)
    nb = [[] for _ in atoms]
    for i, a in enumerate(atoms):
        cx, cy, cz = key(a.xyz)
        ri = RADII.get(a.element, 0.8)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if j <= i:
                            continue
                        b = atoms[j]
                        if a.element == "H" and b.element == "H":
                            continue
                        if rk[i] != rk[j] and not _linkable(a, b):
                            continue
                        if same_chain and a.seg != b.seg and a.name != "SG":
                            continue
                        d = _dist(a.xyz, b.xyz)
                        if 0.4 < d < ri + RADII.get(b.element, 0.8) + tol:
                            nb[i].append((d, j))
                            nb[j].append((d, i))
    # a hydrogen keeps only its nearest partner
    for i, a in enumerate(atoms):
        if a.element == "H" and len(nb[i]) > 1:
            keep = min(nb[i])
            for _, j in nb[i]:
                if j != keep[1]:
                    nb[j] = [p for p in nb[j] if p[1] != i]
            nb[i] = [keep]
    return [sorted(j for _, j in lst) for lst in nb]


def disulfide_residues(atoms, order=None, groups=None):
    """Residue keys whose SG lies within 3.0 A of another SG (disulfide, as pdbxyz)."""
    if order is None:
        order, groups = _residues(atoms)
    sg = [(k, atoms[i].xyz) for k in order for i in groups[k]
          if atoms[i].name == "SG" and atoms[i].resname in ("CYS", "CYX")]
    bridged = set()
    for a in range(len(sg)):
        for b in range(a + 1, len(sg)):
            if _dist(sg[a][1], sg[b][1]) <= 3.0:
                bridged |= {sg[a][0], sg[b][0]}
    return bridged


def structure_from_atoms(atoms, prmfile, title="structure", return_kept=False, delete=()):
    """Typed, bonded Structure from a complete atom list.

    With return_kept, also returns the indices of the atoms kept (atoms whose
    biotype maps to type 0 are removed, as pdbxyz does)."""
    bt = Biotypes(prmfile)
    types, problems = assign_types(atoms, bt)
    if problems:
        raise ValueError(f"{len(problems)} atoms/residues could not be typed:\n  "
                         + "\n  ".join(problems[:15]))
    bonds = build_bonds(atoms, same_chain=True)
    # bonds defined by the residue template are always present, whatever the
    # distance -- Tinker builds bonds from residue definitions, not geometry
    T = templates()
    order, groups = _residues(atoms)
    for k in order:
        idx = groups[k]
        rn = atoms[idx[0]].resname
        key = {"HIS": "HIP", "HID": "HIP", "HIE": "HIP", "CYX": "CYS"}.get(rn, rn)
        if key not in T:
            continue
        at = {atoms[i].name: i for i in idx}
        # pdbxyz takes bonds inside a residue from its definition only: two
        # template atoms that happen to be close (a distorted structure)
        # are not bonded unless the template bonds them
        names = {a["name"] for a in T[key]["atoms"]}
        tb = {frozenset(b) for b in T[key]["bonds"]}
        # terminal atoms belong to the definition too (N-H1/H2/H3, C-OXT): an
        # N-terminal H that pdbxyz builds 0.7 A from proline's CD is not bonded to it
        names |= {"H1", "H2", "H3", "OXT"}
        tb |= {frozenset(("N", h)) for h in ("H1", "H2", "H3")} | {frozenset(("C", "OXT"))}
        inres = set(idx)
        for i in idx:
            if atoms[i].name not in names:
                continue
            drop = [j for j in bonds[i] if j in inres and atoms[j].name in names
                    and frozenset((atoms[i].name, atoms[j].name)) not in tb]
            if drop:
                bonds[i] = [j for j in bonds[i] if j not in drop]
                for j in drop:
                    bonds[j] = [x for x in bonds[j] if x != i]
        ends = [("N", h) for h in ("H1", "H2", "H3")] + [("C", "OXT")]
        for a, b in list(T[key]["bonds"]) + ends:
            if a in at and b in at and at[b] not in bonds[at[a]]:
                bonds[at[a]] = sorted(bonds[at[a]] + [at[b]])
                bonds[at[b]] = sorted(bonds[at[b]] + [at[a]])
    sg = [i for i, a in enumerate(atoms) if a.name == "SG" and a.resname in ("CYS", "CYX")]
    for x in range(len(sg)):                  # disulfides: S-S within 3.0 A, as in pdbxyz
        for y in range(x + 1, len(sg)):
            p, q = sg[x], sg[y]
            if q not in bonds[p] and _dist(atoms[p].xyz, atoms[q].xyz) <= 3.0:
                bonds[p] = sorted(bonds[p] + [q])
                bonds[q] = sorted(bonds[q] + [p])
    # Tinker bonds consecutive residues in a chain, whatever the gap
    order, groups = _residues(atoms)
    for k0, k1 in zip(order, order[1:]):
        a0, a1 = atoms[groups[k0][0]], atoms[groups[k1][0]]
        if a0.seg != a1.seg or a0.resname in CAPS or a1.resname in CAPS:
            continue
        c = next((i for i in groups[k0] if atoms[i].name == "C"), None)
        n = next((i for i in groups[k1] if atoms[i].name == "N"), None)
        if c is not None and n is not None and n not in bonds[c]:
            bonds[c] = sorted(bonds[c] + [n])
            bonds[n] = sorted(bonds[n] + [c])
    for _, _, n, c in cyclic_pairs(atoms, *_residues(atoms)):    # close cyclic peptides
        if n not in bonds[c]:
            bonds[c] = sorted(bonds[c] + [n])
            bonds[n] = sorted(bonds[n] + [c])
    lonely = [atoms[i] for i, b in enumerate(bonds) if atoms[i].element == "H" and len(b) != 1]
    if lonely:
        raise ValueError(f"{len(lonely)} hydrogens not bonded to exactly one atom, e.g. {lonely[:3]}")
    xyz = [a.xyz for a in atoms]
    keep = list(range(len(atoms)))
    if delete:                       # residues pdbxyz builds and then removes
        types = [0 if i in delete else t for i, t in enumerate(types)]
    if 0 in types:
        # biotype type 0: the force field has no such atom (e.g. nonpolar
        # hydrogens in a united-atom model); Tinker's pdbxyz deletes them
        keep = [i for i, t in enumerate(types) if t != 0]
        new = {old: k for k, old in enumerate(keep)}
        types = [types[i] for i in keep]
        xyz = [xyz[i] for i in keep]
        bonds = [sorted(new[j] for j in bonds[i] if j in new) for i in keep]
    st = Structure(title, [bt.names.get(t, "X") for t in types], xyz, types, bonds)
    return (st, keep) if return_kept else st


# ----- missing atoms, termini, chain breaks (hydrogens)
BREAK_GAP = 2.0          # C(i)-N(i+1) distance above which the chain is broken
BACKBONE_HEAVY = ("N", "CA", "C", "O")
INCOMPLETE = ("error", "truncate", "drop")
_T = None


def templates():
    """Residue templates (atoms, bonds): Tinker's residue definitions, embedded below."""
    global _T
    if _T is None:
        _T = json.loads(zlib.decompress(base64.b64decode("".join(_TEMPLATES_B64))))
    return _T


def template_key(rn, bridged):
    """Template name of a residue: HIS -> HIP (as pdbxyz), CYS -> CYX when bridged."""
    if rn in ("HID", "HIE", "HIP"):
        return rn
    if rn == "HIS":
        return "HIP"
    if rn in ("CYS", "CYX"):
        return "CYX" if (rn == "CYX" or bridged) else "CYS"
    return rn if rn in templates() else None


def _missing_heavy(tkey, res):
    names = {a.name for a in res}
    return [a["name"] for a in templates()[tkey]["atoms"]
            if a["role"] == "core" and a["element"] != "H" and a["name"] not in names]


def add_hydrogens(atoms, incomplete="error", log=None, gaps="join"):
    """Return (completed atoms, number added, problems). Notes go to `log`.
    gaps: "join" bonds the two sides of a chain break as Tinker's pdbxyz does; "cap" makes
    each side a chain end (N-terminal NH3+ / C-terminal carboxylate)."""
    if incomplete not in INCOMPLETE:
        raise ValueError(f"incomplete must be one of {INCOMPLETE}")
    note = log.append if log is not None else (lambda m: None)

    order, groups = _residues(atoms)
    bridged = disulfide_residues(atoms, order, groups)

    # 1. template per residue; histidine variants; incomplete residues
    residues, problems = [], []
    for k in order:
        res = [atoms[i] for i in groups[k]]
        rn = res[0].resname
        tag = f"{rn} {k[0]}{k[1]}{k[2]}"
        if rn in CAPS:
            residues.append((k, rn, tag, None, res, True))
            continue
        names = {a.name for a in res}
        tkey = template_key(rn, k in bridged)
        if tkey is None:
            problems.append(f"{tag}: no template")
            residues.append((k, rn, tag, None, res, False))
            continue
        drop = {"HID": {"HE2"}, "HIE": {"HD1"}}.get(tkey, set()) & names
        if drop:
            res = [a for a in res if a.name not in drop]
            note(f"{tag}: removed {sorted(drop)} to make {tkey}")
        known = {a["name"] for a in templates()[tkey]["atoms"]} | {"H1", "H2", "H3"}
        odd = [a for a in res if a.element == "H" and a.name not in known]
        if odd:                                   # unrecognised hydrogen names: rebuild them
            res = [a for a in res if a not in odd]
            note(f"{tag}: {len(odd)} hydrogens with unrecognised names "
                 f"({', '.join(sorted(a.name for a in odd))}) rebuilt")
        miss = _missing_heavy(tkey, res)
        if miss:
            have = {a.name for a in res}
            if incomplete == "truncate" and set(BACKBONE_HEAVY) <= have:
                new_rn = "ALA" if "CB" in have else "GLY"
                keep = set(BACKBONE_HEAVY) | {"OXT", "H", "H1", "H2", "H3"}
                keep |= {"CB"} if new_rn == "ALA" else set()
                res = [Atom(a.name, new_rn, a.chain, a.resseq, a.icode, a.element, a.xyz, a.seg)
                       for a in res if a.name in keep]
                note(f"{tag}: side chain incomplete (missing {miss}), truncated to {new_rn}")
                rn, tkey, miss = new_rn, new_rn, []
            elif incomplete in ("truncate", "drop"):
                note(f"{tag}: dropped, missing heavy atoms {miss}")
                continue
            else:
                problems.append(f"{tag}: missing heavy atoms {miss}")
        residues.append((k, rn, tag, tkey, res, not miss))

    # 2. chain breaks: joined by a C-N bond, as pdbxyz does
    prev = {}
    for k, rn, tag, tkey, res, ok in residues:
        ch, pos = k[0], {a.name: a.xyz for a in res}
        if ch in prev:
            prn, pp = prev[ch]
            if (rn not in CAPS and prn not in CAPS and "C" in pp and "N" in pos
                    and _dist(pp["C"], pos["N"]) > BREAK_GAP):
                what = ("joined by a C-N bond, as Tinker's pdbxyz does" if gaps == "join" else
                        "capped: both sides become chain ends (NH3+ / COO-)")
                note(f"{tag}: chain break ({_dist(pp['C'], pos['N']):.2f} A) {what}")
        prev[ch] = (rn, pos)

    # 3. termini: first and last residue of each segment, unless a cap or cyclic. A segment is a
    #    chain; with gaps="cap" every chain break starts a new one.
    segof, prevpos, nseg = {}, {}, {}
    for k, rn, tag, tkey, res, ok in residues:
        ch, pos = k[0], {a.name: a.xyz for a in res}
        sg = ch
        if ch in prevpos:
            prn, pp, psg = prevpos[ch]
            sg = psg
            if (gaps == "cap" and rn not in CAPS and prn not in CAPS and "C" in pp and "N" in pos
                    and _dist(pp["C"], pos["N"]) > BREAK_GAP):
                nseg[ch] = nseg.get(ch, 0) + 1
                sg = f"{ch}~{nseg[ch]}"
        prevpos[ch] = (rn, pos, sg)
        segof[k] = sg
    first, last = {}, {}
    for k, rn, tag, tkey, res, ok in residues:
        for a in res:
            a.seg = segof[k]
        first.setdefault(segof[k], (k, rn))
        last[segof[k]] = (k, rn)
    nterm = {k for k, rn in first.values() if rn not in CAPS}
    cterm = {k for k, rn in last.values() if rn not in CAPS}
    atoms_of = {k: res for k, _, _, _, res, _ in residues}
    cyclic = set()
    for ch, (k0, rn0) in first.items():
        k1, rn1 = last[ch]
        if k0 == k1 or rn0 in CAPS or rn1 in CAPS:
            continue
        n = next((a.xyz for a in atoms_of[k0] if a.name == "N"), None)
        c = next((a.xyz for a in atoms_of[k1] if a.name == "C"), None)
        if n is not None and c is not None and _dist(n, c) <= 3.0:
            cyclic.add(k0)
            nterm.discard(k0)
            cterm.discard(k1)
            note(f"chain {ch}: cyclic peptide, residues {k0[1]} and {k1[1]} joined (as pdbxyz)")

    # 4. build the missing atoms, residue by residue
    out, added, prev_c, prev_ca = [], 0, {}, {}
    for k, rn, tag, tkey, res, ok in residues:
        ch = k[0]
        if k in cyclic:
            # pdbxyz builds this H from x(ci(kres)), an atom not yet built at that
            # point, i.e. from the origin; reproduced here
            prev_c[ch] = (0.0, 0.0, 0.0)
        if k in nterm and rn == "PRO":
            # pdbxyz reads only H2 and H3 of an N-terminal proline (findatm ' H2 ', ' H3 ');
            # an H1 or H in the file is ignored, so it is dropped here too
            dropped = [a for a in res if a.name in ("H1", "H")]
            if dropped:
                res = [a for a in res if a.name not in ("H1", "H")]
                added -= len(dropped)
        present = {a.name: a.xyz for a in res}
        out.extend(res)
        if rn in CAPS:                              # hydrogens of caps
            new = _tinker_cap(rn, present, prev_c.get(ch), prev_ca.get(ch))
            out += [Atom(nm, rn, k[0], k[1], k[2], el, xyz, segof[k]) for nm, el, xyz in new]
            added += len(new)
        if tkey is None or not ok:
            prev_c[ch] = present.get("C") if rn not in ("NME", "NH2") else None
            prev_ca[ch] = present.get("CA")
            continue
        new = _tinker_place(tkey, present, prev_c.get(ch), k in nterm, k in cterm)
        out += [Atom(nm, rn, k[0], k[1], k[2], el, xyz, segof[k]) for nm, el, xyz in new]
        added += len(new)
        prev_c[ch] = present.get("C")
        prev_ca[ch] = present.get("CA")
    return out, added, problems


def _choose_histidines(atoms, mode, log):
    """Name the protonation state of plain HIS residues: "keep" (from the ring hydrogens in the
    file: HD1 only -> HID, HE2 only -> HIE, both -> HIP, none -> HIE), "hid" / "hie" / "hip", or
    "pdbxyz" (leave HIS: the builder then makes it HIP, as Tinker's pdbxyz does)."""
    if mode == "pdbxyz":
        return
    order, groups = _residues(atoms)
    made = Counter()
    for k in order:
        idx = groups[k]
        if atoms[idx[0]].resname != "HIS":
            continue
        if mode == "keep":
            names = {atoms[i].name for i in idx}
            d, e = "HD1" in names, "HE2" in names
            new = "HIP" if d and e else "HID" if d else "HIE"
        else:
            new = mode.upper()
        for i in idx:
            atoms[i].resname = new
        made[new] += 1
    if made:
        log.append("histidines: " + ", ".join(f"{n} {v}" for v, n in sorted(made.items())))


def prepare_structure(path, prmfile, incomplete="error", gaps="join", his="keep"):
    """PDB / mmCIF -> typed, bonded structure, following Tinker's pdbxyz: water, ions and ligands
    are skipped, missing hydrogens and the C-terminal OXT are built from residue templates,
    atom types come from the parameter file's biotype records, and bonds from the templates.
    Returns {title, names, xyz, types, nbrs, atoms (the atoms kept), log}."""
    if gaps not in ("join", "cap"):
        raise ValueError("gaps must be 'join' or 'cap'")
    if his not in ("keep", "pdbxyz", "hid", "hie", "hip"):
        raise ValueError("his must be keep, pdbxyz, hid, hie or hip")
    log = []
    atoms, skipped = read_structure(path)
    if not atoms:
        raise ValueError(f"{os.path.basename(path)}: no protein ATOM records found")
    if skipped:
        log.append("skipped (as Tinker's pdbxyz): " + ", ".join(f"{n} x{c}" for n, c in sorted(skipped.items())))
    _choose_histidines(atoms, his, log)
    full, added, problems = add_hydrogens(atoms, incomplete, log, gaps)
    if problems:
        raise ValueError(f"{len(problems)} residues cannot be completed:\n  " + "\n  ".join(problems[:15])
                         + ("\n  ..." if len(problems) > 15 else "")
                         + "\n  (use --incomplete truncate or drop to handle residues with missing heavy atoms)")
    log.append(f"{len(full)} atoms in {len(_residues(full)[0])} residues ({added} built: hydrogens, terminal atoms)")
    st, kept = structure_from_atoms(full, prmfile, title=os.path.basename(path), return_kept=True)
    return dict(title=st.title, names=st.names, xyz=st.xyz, types=st.types, nbrs=st.bonds,
                atoms=[full[i] for i in kept], log=log)




def _name_field(name, element):
    """PDB atom-name columns 13-16: one-letter elements start in column 14."""
    if len(name) >= 4:
        return name[:4]
    return (" " + name).ljust(4) if len(element) == 1 else name.ljust(4)


def write_pdb_atoms(path, atoms, coords, title=None):
    """Write every atom from its own residue records -- hydrogens and caps included."""
    lines = []
    if title:
        lines.append(f"REMARK   1 {title}\n")
    lines.append("REMARK   3 MINIMIZED WITH PREPROCESS_MULTI\n")
    ter = lambda n, a: (f"TER   {n:5d}      {a.resname:>3s} {a.chain[:1]:1s}"
                        f"{a.resseq:4d}{(a.icode or ' ')[:1]:1s}\n")
    serial, prev = 0, None
    for a, (x, y, z) in zip(atoms, coords):
        if prev is not None and a.seg != prev.seg:
            serial += 1
            lines.append(ter(serial, prev))
        serial += 1
        el = a.element.upper()
        lines.append(f"ATOM  {serial:5d} {_name_field(a.name, el)} {a.resname:>3s} "
                     f"{a.chain[:1]:1s}{a.resseq:4d}{(a.icode or ' ')[:1]:1s}   "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n")
        prev = a
    if prev is not None:
        serial += 1
        lines.append(ter(serial, prev))
    lines.append("END\n")
    with open(path, "w") as f:
        f.writelines(lines)
    return len(atoms)


def _cif_q(v):
    """Quote an mmCIF value if it needs it."""
    v = str(v)
    if v == "":
        return "?"
    if any(c in v for c in " '\"") or v[0] in "_#$;[]":
        return f'"{v}"' if '"' not in v else f"'{v}'"
    return v


def write_cif_atoms(path, atoms, coords, title="preprocess_multi"):
    """Write every atom as a standard mmCIF _atom_site table."""
    block = "".join(c if c.isalnum() else "_" for c in str(title)) or "preprocess_multi"
    cols = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
            "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
            "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
            "B_iso_or_equiv", "auth_seq_id", "auth_comp_id", "auth_asym_id",
            "auth_atom_id", "pdbx_PDB_model_num")
    lines = [f"data_{block}\n", "# minimized with preprocess_multi\n", "#\n",
             f"_entry.id {block}\n", "#\n", "loop_\n"]
    lines += [f"_atom_site.{c}\n" for c in cols]
    for i, (a, (x, y, z)) in enumerate(zip(atoms, coords), 1):
        nm, rn, ch = _cif_q(a.name), _cif_q(a.resname), _cif_q(a.chain)
        lines.append(f"ATOM {i} {a.element.upper()} {nm} . {rn} {ch} 1 {a.resseq} "
                     f"{a.icode or '?'} {x:.3f} {y:.3f} {z:.3f} 1.00 0.00 "
                     f"{a.resseq} {rn} {ch} {nm} 1\n")
    lines.append("#\n")
    with open(path, "w") as f:
        f.writelines(lines)
    return len(atoms)
# Tinker's residue templates (residues.json), compressed: zlib + base64
_TEMPLATES_B64 = (
    "eNrtXV1vHTeS/SsDPc1gFIEsfudNtgTdAJ6rwEoGsQd+0NrCxIAtB7IGGE+Q/76sU7xXTfqLt27W6+zqxRYjN9PNJuucOvXR"
    "vx6cPXpy8O2vB8/fvLg6+Bajw4MXV2+f8+DVu+cvr6/qf7i8ffP67cG3//j14PryNf+7df2PV6+uXl9d37bRzZtX/Ivnb274"
    "gn+/+0/95/aoOHtojkw5/Kb+6fyz3w63Uzw87uZ4+JE5zFGKli9PRWYxuZtlapJ6nS+Z74TaJGE5yXk3yfknJqmX2yNyAZOQ"
    "6yb56YePTnN7dfP6bh57FEviGULyfE+2e6JVN8vq40vLK5tclj+7GehjU1x3N0JHKWe+D+9JXlDqpjmmqVup//9Ur7d1Gp4l"
    "59LP4mZnKQ6z2FAfKRf77Ldnhwf/9eb6Be+8f2CT1T3z7FB+XN39RPgR++nh3Y98+4uBk0H9+fzup/rKntWbPTh+dLw4BDza"
    "HoLjV5fXex2CuiQlxkPega5unqA6AxQSz2D5bcdCqhNgiuw2bL1ko+IE2CMTIl8eM3ZM6Y/AwwdT91JPkMFWicSnqUTVMaqX"
    "Rz4C3hXeNsnT7qeoXueywxGgUO/FZ9IcJH6UxK+Y74iOfOhnOZ49AD7We3CFDrHA3RwP7KRZ8AEWzrl6I65/yasH0we6nsG6"
    "NqHumHpDpjcLD+YONB1Zi6VtS1PSnge67q7Fef7YceafeRvyii0GtBw4OfV/P360OPU82p76v1++2hP5QpQt7vlt+qCDPuuB"
    "NFGwKxXduXc48UbMK+W8+8GvO8I4BprseY4YveLYN7NR7yTzPjelB/IzOw/lgp6U+bDl1E9Ds9NQtab1PXm2ytYWLZYbIrmb"
    "eu6oPlvRgHkmBj3nZLMEjRGqr4Ww5UpgkuKtwgbVq219OWxOHR9a07/o1YNZq9ou94w4gyU7s3Z2FpMZ9UzlkK6+LT9MQ7OP"
    "lOtGYWtWUbjulzTeziw/CQGH0WeeJsX+JZ2RnZwmO0aakANsfRpmmX4ozFIyI6B1wyRuemUMHyFr+AhkH76ogeYDvxh0Blp+"
    "hkXAfumG1A8bscO5x2vohtQPm+V/dPrjwvLzaGv5H139az+nB/aRX0skmClvosL2s30ybBO8h/fjY9rd+PNphukPgPPsosrr"
    "CUUcsHoOv+EDpDH+9XEIs4TMQFK3f2+1ZxdF2GuFQt79qV/ZEzvNpmHjbGWhjl3CfhaanCUQwxgFX48QBRV8MP1kk8+T1KV1"
    "XuEJMugkrAolQaKiI7F1g2TY68BsYwChWQ5Lda+wXbNyQ1bDP5lyyo4jXpzgNfQT/3thsY6fyvW4fDaLQQBmE9hOGuof52QW"
    "ycyGJKTK53x1wcowz7TVJ+wTPs9Uj7MbpnGzy+uw/8mzk1Byv74nNOtqRBNBnfhmqFdU6iyzvgYRAcn86BzXOWahmXyqV8fq"
    "b1Si4O0XxrFP+RkAH/5XJ3Y5oLvBql0P64U91Q2pH7YpYaTwqroh9cOGdt89Ol2gHY+2aPfd27qe+wNeAdFzoos573SA50H3"
    "ghUHNhYN4JkYRcqCIhVD0ul8uTHpzMeNjFMhnsUkVJ+nGtWevu7i7RCTCedZWbBEGmeHF0KIACV4cVmJmwaLW1lrPWfOaDHP"
    "Jn6iYGDL7ECBZzHPWljUKHrU4O3MQh6BCjBVA9Ak0vlMFKDsiSZGpWh8JnbQSRx0CLte6e7U+zCgFIZ5iR0WZtbbgSPI7rE3"
    "jBF2oBRn0xiRwQeME2Kh83bYQ4FlCYFBIjqr8ncYN4tofaBL1jstnNvCJNZUluKPaFDNd0BzQ8BhHxm2XFCiOWVhfxFuco5f"
    "oxd3B3+/jxO3E2AyBl6cPl5gII+2GHhxdbOv1geSyPo+W6QhQDWt9fEUERuUglLhD7It+ZTY5FQ6XxDmzcwu+qKU+SSe5DOU"
    "edsTzPOzaRQuguUeylpwQS3Rwa/xvCxlEEtmzVgUX96LARlM/LRCJwG/ZJKo604HN87y2/EJb8qN7tG8L0Fwjzz7arxGVuVm"
    "cTATixJMkpCQxs+q16UswYI6WXXKmaJ8QTN2/jkSf76h6mxMflgtjQmPtsbkh59vrt5c72tPPCxJApCr2LRhqihzQIgNURk6"
    "ENqIc+xMUVkUiNoI4te9kp3SpCQ2sRambQiEnA9c+vzTuM1xamY2dmD184GDYEXJIgT7YlSbJSfWJMPLsFZlmBx7F9QioV5p"
    "liQ0ZBADdTkoWbAPEjlAjGdISZiPHFDBi+YHymbU6qcjqaCuCKcGHXWFSZSjU2mVLV4r1OeE0xN84t0yKHxn0xJHEEwNlpWo"
    "xEbhi5rHz7C88w2RU4jx3z8+X1hTHm2t6fd1LfZNvshAS4uXSco4rBE90hoIFEahTPB2xHZC2o4q/4i9+HptgUlOKekMKQdy"
    "2csUHwjuwu46fLVWUSAqSPaEGzT02WlIMlos0yJKOktKG7k5QSnx5FXKtZEsNYd4cOjZ8y6sChFyJ7aQYlRq15F1LF7mAPM+"
    "Os6zKom3kq7jslC9IVLoZufJXnKzEBowo2A8PUtiqdeJtzo439O3EkKBs4Wp+FY+ZQfrTvxyCu9S0+0E3o3DKqrscrAxgaul"
    "QsujOxP489X1u1eX+2ah1bWybLwKcq6M9TqJVhgpAl9OxSitKdhBDIYpRA2hBKAaPI+rBy3q7KDYv4zbGYjTDtHILMHZRp80"
    "qqpFfkNLUAVD1kQj2eSI3GysTDNk15zO3k3TVTkBrLphtg/Tnk7fDSHx1zmHaVy/NE+ntxvggSJuJharZdoV5phUIj7k+nzD"
    "6XRbOCDkJP9Xx7NdDIcSdkYepo5mJw512SyOkDK/z7eEGIBvKErHn6II1mBFsT+IqxM7nccMbTcLcNqBrs+DC98NksxFc+rh"
    "5dTOSsTASzLYt2GYhOaDE1FWFrP0C/N0lo943nCBkdtXp8r/YYKaePNscDoddhGZZDPSxSllhHdUbcPdYLWZBCu//RWu2szB"
    "y1nXVHSZJ50u82Spy7y7efN2XwTlDVYCA6inrARQWDSpI0gD7MxjKGTewtkrZKwKQ7Ps88BzpFK0GCoZ/7D1xSQtiDZRNUqM"
    "pyhhtOVhiuhMtmhxVLIorRHj1sfhdsBRIzyXg4KVtPZ0dxcg9WxdCalXYch1ncdRbF3L1MCN0YXz1eSekWxOliE8C9lqLE4Q"
    "eDLvvKxJ2mcsxppAroqx7APGJjphtEowjoLGkBWH1N95NE7gj5ISOgLgLnCc287naQYtcB6OJdRajITXBxzdBY5b0VdzzZMS"
    "jyXi4jhBrhLJlLWIjBMQCLhuh0Su1XTcl5wkQNSbChxOvgflj4LyuTw9zEtdYQHox98vAbqO7gD65t0vt29++fnyeh+IpgRp"
    "H8q8GZBkHqOh1HmbkGOqrDZEwQZLx06Tg1T3mIHOV10Wf0S6jFsbMUWOWJNoFfDMJFZiHcIX+jzXeXAuJIWGko8chzSmE5rn"
    "Co23IHFicOXWg1X5RFlqanEtqHQlWA04s5YKMdcikWms8Tl1sxDfSoVIImSDy/109maQZgYRoDI6OzjcblaQFZDnCh3W64YT"
    "tJpmLTY5JK2BcAzMcBeykCV8aTi1JaoCZEVE4cJpTMFmZWWNtfD7AfZWGbZHUIoziTl2r6QKEkoyjPBRSRQ4/6+dHlRhBQ1P"
    "4NJhifpHETNIB+9JwiEO283HYZZpTZh8My9ORL2e+zydXV2oRBzWZYY7EKinkzdT2QVqclh4f6+4YLWaz+KLiDVl0O2cwx+L"
    "aaynmQbbSdy7MI32u/UHqcaGkziM3GK0arOIuXy4WQSMVpvr8ArvfofrNrPgxfDrkXrwiyVP4dFdPfjbXy5vbl8+/9Px85cv"
    "9gpMOhCMmBFSicoiIfEOBRWd1+gJFgThm22tECmyPJCeBe8QxfspRxVhCZIQEYR+OQVf4Y4T8jAlSCpc9zAnc5ki1MIUUeT9"
    "PjPqfGArH5+kFBJlE2bFK7tF0JFL0DSpld4HTaG7AQWrlrKJLUNEcb7Q3YNhpwLnOSjdZkKNuy1FGj5oVWxblqX7QQOHXGiA"
    "bDzoADbFr9DOni/tLG8/2KizRz92jVt+XDZu+dft5eu9bZTFG9omP9o+YjFpo1iKQD0ZLIMPirBhPQGNIUtRsULx5FAWNFMc"
    "oWKVQcPW0UC6pUTS6J0sPGE50NBjcMqm8yaC5BpbSf02fezl/NTOWu16ahAuaS12+rdzfjpn6SrPySA9rPkwGiVlHkdyaZM8"
    "wXmDScP3haTnFgYiVaROim4IhQLmvQqV48k7MejaEKTJgDKbxEq9K96zXhtsG3cTlaVBqDybJqUupFa5U58pWFUyCQ4AL0lG"
    "nt/XKaHNpHKcbzkuBlvquO6o43qgjpf/3DehjZDEGuGsmKJM5PBYfhKG4pS80cOa2rRRenXEEf45EktS0QldIbbQD4ijsTri"
    "KA8jvUVMn8yxA3GEztz6ew2O6HpgjutPgBWWNHsUylFSM8fgNoW+yKF2OuaIUjKSZ/KkZo6okksoLTFZyxwl8tM6hTklcWz1"
    "KcFCi4lK4iiRxujAHMf0B5qVQHKG7hcC0lT79J/pMmpXOY34TpIOnr92GrtucsG6r2ReLyqZheSuO5K7fo/k7hfSz1IXa6Ui"
    "gHTN2RqXw26yVle6RdIwh4jbdvV+/HTVsjEgcxwyY+3WKoP6TqquhOpaF1Rhg4A0fi+a9lBSMEtzWRJ3Ai3QB2OftThNc9l1"
    "bsXCiKL3MYM5m8yWB6bHQdfLTt0vSlJ6OWeCE2JVrR+5RoJnkl3rkq75oyTFmQQioMuZjga9jEC5TSlKkuta6hf2G6nD305q"
    "YGSasXx6FhoiRLlgsijkWUNxuSDUtw6hmCaFIWo9XWgsnmZADlgcs9Fmu6mImJU447XihPu/QbjXW6W4RZ5tP2wA8rfTHxYA"
    "wqMtgPzt6vbnl3vW6jELRq6f9SSOtFLHla6PvrTkJa/pfUEtWCYZR0YHIs38lyx1mE7X+sI5SaKS/oVj/u/ZfIIZwohoaEd9"
    "xctFDyIXH0eipngablMT05AWPf1+UKLCfNqPsucOnS9IvANWW9yo+U93LM0Sks9RVGFSdr6wyFFwUrxLQ13aPB/PadP6gvWJ"
    "rOz3VCRmJo7kwIGnCTkJLFLr8ZyzVuXYpFdyUr2uYkaSLyw8DZ5QlY28bZxtD8ORUSU+GWRn1/uop9qPvbOnA6ws2SChpTrY"
    "FUHy1+hdXHwOQmAw6oGXoGEXXVymLp1uoonoE/jkYtkn8MnFok/gu33TiT0aX6UC+ChZpa27ImYJ2nr2Gm09hlYJ6D9gqmfV"
    "dQcQRMM1LtDRhf+s3AJJcg6ZqNPXrfS/QWM9PyQlTwvsTjwPJ+0waChbn4QNV91xsGsklLk+srp+Oscw/KYBvpe+zqTCngo3"
    "0u0BzZi9V9XAcEMPaenzgSyLaW1d6uYtyjV89Cpt3aFhE5+foAweSjdKLkRDTrIScaz4t+GDwDWPOJak1FzaeihldcvymkMc"
    "k4ak6B3SdiWiZEkCMVlZpEkSV/KOGg1UoZc7irT51AK6SnoVfPE0aNWZkXk+dCh5OumMeTQ1RjAGz+aGZLLJLCPMI4sjVi6o"
    "0oxC9b23Cdbsxds/rFu3weQPl8duMHn99FNgzc8mlUB2OaDloGH68eOzZYDm8dkiQHPzz5d7f+yBezixDggvqjhlvwFR3MHw"
    "k/KLJ8VwkW2Q0pGiqRNiZ4OYPibxBqkv15j+3INP7HtZqG+Wkio8w61TrXy9wg0drydRnXuIo4ALKbKhT8ten069X88nDWKK"
    "ZCz2hQSTBTkBe8RIv3Z+Q937Xa/mspjjEUklvMEu8b0hWa9ochYRAJOXxOGkzFKS6Jvb1jz29UHToSaD3K8itVPWFGUjY0NI"
    "RgvyWZrila3wDdcLW5ll+HrRLNGg9rWDkqU4x2mIBotMaFVdygeKyWZ5BjMExJgSq4ljZuq0tumRcmikY/VQZj5LNBxSwzm6"
    "4Phe3qMrbnKWAMqUIY+aMXt4co6Inmxo1v5+YvZqsidk4l7XKHgHIRxcsTrN3LqE1nzbSS+1MTS5mhSOwxEaARYuZvZj2KTO"
    "QpPPZBBQ59ZbHPJI/g9LMdafoxgw/62WaS2s4q6SiS3yYtBIBcw0Nkg33Py25RPbfthU6dV3y/zi1XcLXWH18u3tyxeVhPzp"
    "z3/9y15ERHABmGeC06XuyYe9kmTDarpScqgfNXfSJaBoGh/JozjpfECk5CCtpXPCdzNUuXuVRWFJDX8AxPVLuj6xk7kdDt3e"
    "TL0PLkRUVSm7lqxCAXVuQwuUyRLlahik7VsxDNzOJk1cNEh0iuUAvpcYSZn7x3XObGUg24zdj+cRu+nQUsMalJkqSVpSJKTf"
    "RKeTKEqUrw+0ztu64mA+v0hkh8yeU9HpFDlIB8eI5nFJWfKD7+jwdwd4v4ShX+Ek8vvWiS2iY/8It6ez+OaEOfMZyoM/Pyku"
    "RAmUcY4CL0qk9BWi2/pDFTbrrpZ3/YEKm/Unanm3v+sqbNZ39buCTycT+LQ6uQeoe4C6B6h7gLoHqM8B1P9TaBEwOZ0Bk9N7"
    "MLkHk3swuQeT/2EwufdT/lfA5HfyTB52GTkPlxk5D9+9vb0Cllys/rJPYg434uJ0Gsk976u/d/h0M9KR8dWCrPz6Qqthx7dY"
    "jKpXbsztbBM+BqX8+EJwWArp9Z360M7F2VQe5jemdbIz8tmvQSHfKYE+yddcuKMLDad7uimM9AsJaF4yhFPmu8LgK1BRch9N"
    "1H42AUDvvdQ2k7pQFGDd+jRFp/2Wi/GbD23xX8Pqnu1SMcZ/SeNe+4W/LHzxOZt1sfyYy8MnP3UW5afeoohBubg3KPcG5d6g"
    "/C4G5auxBM9+++2/AetLbfI="
)


# ============================================================================
# STEP 1 -- SETTINGS: Tinker keyfile (-k) and command line
# ============================================================================

__version__ = "2.0 (single file: minimize + per-atom energy report)"
SOLVENTS = ("gb-hpmf", "vacuum")

# Tinker's analyze term columns, in Tinker's order. Amber uses only EB, EA, EIT, ET, EV, EC
# (and ES with the implicit solvent); every other column is 0.
TINKER_TERMS = ("EB", "EA", "EBA", "EUB", "EAA", "EOPB", "EOPD", "EID", "EIT", "ET", "EPT",
                "EBT", "EAT", "ETT", "EV", "ER", "EDSP", "EC", "ECD", "ED", "EM", "EP", "ECT",
                "ERXF", "ES", "ELF", "EG", "EX")
_TO_TINKER = {"bond": "EB", "angle": "EA", "imptors": "EIT", "torsion": "ET", "vdw": "EV",
              "charge": "EC", "solvation": "ES"}

# ----------------------------------------------------------------------------
# The 28 energy terms of Tinker's analyze. All 28 are carried through the energy, the minimization,
# the screen table and the reports; a term that the parameter file does not define is exactly 0.
# Parameter files or keyfiles that would switch on a term that is not implemented are rejected.
# ----------------------------------------------------------------------------
TINKER_LABELS = {
    "EB": "Bond Stretching", "EA": "Angle Bending", "EBA": "Stretch-Bend", "EUB": "Urey-Bradley",
    "EAA": "Angle-Angle", "EOPB": "Out-of-Plane Bend", "EOPD": "Out-of-Plane Distance",
    "EID": "Improper Dihedral", "EIT": "Improper Torsion", "ET": "Torsional Angle",
    "EPT": "Pi-Orbital Torsion", "EBT": "Stretch-Torsion", "EAT": "Angle-Torsion",
    "ETT": "Torsion-Torsion", "EV": "Van der Waals", "ER": "Repulsion", "EDSP": "Dispersion",
    "EC": "Charge-Charge", "ECD": "Charge-Dipole", "ED": "Dipole-Dipole", "EM": "Atomic Multipoles",
    "EP": "Polarization", "ECT": "Charge Transfer", "ERXF": "Reaction Field", "ES": "Implicit Solvation",
    "ELF": "Metal Ligand Field", "EG": "Geometric Restraints", "EX": "Extra Energy Terms"}
# keyfile keywords that would switch on terms that are not implemented (EG, EX)
UNSUPPORTED_KEYWORDS = ("restrain-position", "restrain-distance", "restrain-angle", "restrain-torsion",
                        "restrain-groups", "restrain-planes", "restrain-ellipsoid", "extra-term")


def describe_terms(forcefield, solvent):
    """One line for the log: which of the 28 terms are active for this force field."""
    active = ["EB", "EA", "EIT", "ET", "EV", "EC"] + (["ES"] if solvent else [])
    return (f"energy terms: all 28 are evaluated; active for {forcefield}: {' '.join(active)}; "
            f"the other {28 - len(active)} have no parameters here and are exactly 0")


def print_term_table(values, parts=None):
    """values: {Tinker term: (energy, interactions)}. Prints all 28 terms and the total."""
    total = sum(e for e, _ in values.values())
    print(f"\n   Total Potential Energy : {total:16.4f} kcal/mol\n")
    print(f"   {'term':<6}{'energy component':<24}{'kcal/mol':>14}{'interactions':>14}")
    for t in TINKER_TERMS:
        e, n = values.get(t, (0.0, 0))
        print(f"   {t:<6}{TINKER_LABELS[t]:<24}{e:14.4f}{n:>14}")
    if parts:
        print(f"\n   Implicit solvation (gb-hpmf):  polar (GB) {parts[0]:.4f}   nonpolar (HPMF) {parts[1]:.4f}")

# (key, label printed on screen, ForceField attribute holding the interaction count)
_TERMS = (("bond", "Bond Stretching", "nbond"), ("angle", "Angle Bending", "nangle"),
          ("imptors", "Improper Torsion", "nimptor"), ("torsion", "Torsional Angle", "ntors"),
          ("vdw", "Van der Waals", "nvdw"), ("charge", "Charge-Charge", "ncharge"))

_ERRORS = (ValueError, FileNotFoundError, KeyError, NotImplementedError)


def _stem(path):
    return os.path.splitext(path)[0]


def _message(ex):
    if isinstance(ex, KeyError) and ex.args:
        if isinstance(ex.args[0], int):          # a bare atom type: a record is missing for it
            return (f"atom type {ex.args[0]} is missing a record (atom, charge, vdw or biotype) in "
                    "the parameter file")
        return ex.args[0]
    return str(ex)


def read_key(path):
    """Tinker keyfile -> {keyword (lower case): [value tokens]}; '#' starts a comment."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Keyfile not found: {path}")
    kw = {}
    for raw in open(path):
        t = raw.split("#")[0].split()
        if t:
            kw[t[0].lower()] = t[1:]
    return kw


def _key_prms(kw, keypath):
    """{keyword: path} for 'parameters' / 'forcefield' lines that name an existing file
    (relative paths are tried beside the keyfile too, and '.prm' may be left off)."""
    found, base = {}, os.path.dirname(os.path.abspath(keypath))
    for word in ("parameters", "forcefield"):
        vals = kw.get(word)
        if not vals:
            continue
        name = os.path.expanduser(vals[0])
        for cand in (name, name + ".prm", os.path.join(base, name), os.path.join(base, name + ".prm")):
            if os.path.isfile(cand):
                found[word] = cand
                break
        else:
            if word == "parameters":
                raise FileNotFoundError(f"parameters {vals[0]} (from {keypath}) not found")
    return found


@dataclass
class Settings:
    """Everything a run needs, decided once in step 1."""
    prmfile: str = ""
    solvent: str = "gb-hpmf"            # "gb-hpmf" or "vacuum"
    precision: str = "mixed"            # "mixed" or "double"
    device: str = "auto"
    incomplete: str = "error"           # residues missing heavy atoms: error, truncate, drop
    gaps: str = "join"                  # chain breaks: join (as Tinker's pdbxyz) or cap
    his: str = "keep"                   # protonation of plain HIS: keep, pdbxyz, hid, hie, hip
    grdmin: float = 0.01
    maxiter: int = 1000000
    notes: list = field(default_factory=list)


def make_settings(args):
    """Step 1. The keyfile decides the parameter file and the solvent:
         parameters <file>  (or forcefield <file>)   -> the .prm, read once
         solvate GB-HPMF                              -> implicit solvent (none = vacuum)
       A .prm typed on the command line is used only when there is no keyfile (or it names
       none); --solvent overrides the keyfile. Returns Settings; removes the .prm from
       args.input when it was given as the last positional."""
    prm, key = args.prmfile, args.key
    # argparse hands every positional to `input`: the last one is the .prm (or a keyfile)
    if prm is None and len(args.input) >= 2 and (not key or args.input[-1].lower().endswith(".prm")):
        prm = args.input.pop()
    if prm and prm.lower().endswith(".key") and not key:
        prm, key = None, prm
    if prm is None and not key:
        raise ValueError("give the keyfile with -k (or the parameter file after the structures)")

    kw = read_key(key) if key else {}
    notes = []
    kprms = _key_prms(kw, key) if key else {}
    if kprms:
        kprm = kprms.get("parameters") or kprms["forcefield"]
        if len({os.path.abspath(v) for v in kprms.values()}) > 1:
            notes.append("'parameters' and 'forcefield' name different files: using 'parameters'")
        if prm and os.path.abspath(prm) != os.path.abspath(kprm):
            notes.append(f"{prm} given on the command line is ignored: the keyfile decides")
        prm = kprm
    elif prm is None:
        raise ValueError(f"keyfile {key} has no 'parameters' or 'forcefield' line that points "
                         "to a .prm file: also give the .prm")

    solvent = args.solvent
    if solvent is None:
        if "solvate" in kw:
            v = (kw["solvate"] or [""])[0].upper()
            if v != "GB-HPMF":
                raise ValueError(f"solvate {v or '(empty)'} is not supported; use GB-HPMF")
            solvent = "gb-hpmf"
        else:
            solvent = "vacuum" if key else "gb-hpmf"       # Tinker: no solvate = vacuum

    blocked = sorted(k for k in kw if k in UNSUPPORTED_KEYWORDS)
    if blocked:
        raise ValueError(f"keyfile {key}: {', '.join(blocked)} would switch on energy terms (restraints / "
                         "extra terms) that are not implemented here; remove them from the keyfile")
    ignored = sorted(k for k in kw if k not in ("parameters", "forcefield", "solvate"))
    if key:
        notes.insert(0, f"keyfile {key}: parameters {prm}, solvent {solvent}"
                     + (f"  (ignored keywords: {', '.join(ignored)})" if ignored else ""))
    if args.keep_water or args.force or args.add_h:
        notes.append("--keep-water, --force and --add-h are not used any more: proteins are prepared "
                     "as Tinker's pdbxyz does (see --incomplete, --gaps, --his)")
    return Settings(prmfile=prm, solvent=solvent, precision=args.precision, device=args.device,
                    incomplete=args.incomplete, gaps=args.gaps, his=args.his,
                    grdmin=getattr(args, "grdmin", 0.01), maxiter=getattr(args, "maxiter", 1000000),
                    notes=notes)


def resolve_device(device="auto"):
    """'auto' -> CUDA if usable, else CPU. Apple MPS is refused: no double precision."""
    dev = "auto" if device is None else str(device).strip().lower()
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if dev.startswith("mps"):
        raise ValueError("device 'mps' (Apple GPU) is not supported: it has no double "
                         "precision. Use 'cpu' (or 'auto').")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"device '{device}' requested, but PyTorch sees no CUDA GPU. "
                         "Use 'cpu' or 'auto'.")
    if not (dev == "cpu" or dev.startswith("cuda")):
        raise ValueError(f"unknown device '{device}': use 'auto', 'cpu' or 'cuda' (e.g. 'cuda:1')")
    return dev


# ============================================================================
# STEP 2 -- LOAD a structure and build its force field
# ============================================================================

@dataclass
class Result:
    energy: float
    rms_gradient: float
    iterations: int
    status: str
    coords: "torch.Tensor" = field(repr=False)


class System:
    """One structure with its force field: energies, per-atom energies, minimization."""

    def __init__(self, path, cfg, verbose=False):
        device = resolve_device(cfg.device)
        if device.startswith("cuda:"):
            torch.cuda.set_device(torch.device(device))
        path = os.path.expanduser(str(path))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Structure file not found: {path}")
        if not os.path.isfile(cfg.prmfile):
            raise FileNotFoundError(f"Parameter file not found: {cfg.prmfile}")
        if cfg.solvent not in SOLVENTS:
            raise ValueError(f"solvent must be one of {SOLVENTS}")
        if cfg.precision not in ("mixed", "double"):
            raise ValueError("precision must be 'mixed' or 'double'")
        self.path, self.pdb_atoms, self.log = path, None, []
        self.forcefield = check_supported(cfg.prmfile)
        solvent = None if cfg.solvent == "vacuum" else cfg.solvent
        self.log.append(f"force field: {self.forcefield}")
        self.log.append(f"implicit solvent: {solvent.upper()}" if solvent else "solvent: vacuum")
        self.log.append(describe_terms(self.forcefield, bool(solvent)))

        if path.lower().endswith((".pdb", ".ent", ".cif", ".mmcif")):   # protein: Tinker's pdbxyz rules
            prep = prepare_structure(path, cfg.prmfile, cfg.incomplete, cfg.gaps, cfg.his)
            self.log += prep["log"]
            xyz = [[float(f"{v:.6f}") for v in p] for p in prep["xyz"]]   # Tinker's 6 decimals
            self.structure = Structure(prep["title"], prep["names"], xyz, prep["types"], prep["nbrs"])
            self.pdb_atoms = prep["atoms"]
        else:                                              # Tinker .xyz (also .xyz_2)
            self.structure = read_xyz(path)
        if verbose:
            for m in self.log:
                print("   " + m)
        self.params = read_prm(cfg.prmfile)
        self.ff = ForceField(self.structure, self.params, device=device, dtype=torch.float64,
                             solvent=solvent, precision=cfg.precision)
        self.precision, self.device = cfg.precision, device
        self.solvent = self.ff.solvent.name if self.ff.solvent is not None else None

    @property
    def n(self):
        return self.structure.n

    def _x(self, x):
        return self.ff.coords() if x is None else x.detach()

    @contextlib.contextmanager
    def _double(self):
        """Reported energies are always computed in double precision."""
        if self.precision != "mixed":
            yield
            return
        self.ff.set_precision("double")
        try:
            yield
        finally:
            self.ff.set_precision("mixed")

    # ---- STEP 3 / 6: energies -------------------------------------------------
    def components(self, x=None):
        """Total energy split into the force-field terms (kcal/mol)."""
        x, f = self._x(x), self.ff
        with self._double():
            c = {"bond": f.bond_energy(x).item(), "angle": f.angle_energy(x).item(),
                 "imptors": f.imptors_energy(x).item(), "torsion": f.torsion_energy(x).item(),
                 "vdw": f.vdw_energy(x).item(), "charge": f.charge_energy(x).item()}
            if self.solvent:
                c["solvation"] = f.solvation_energy(x).item()
        return c

    def energy(self, x=None):
        return sum(self.components(x).values())

    def print_energy(self, x=None):
        """Screen summary like Tinker's analyze E, with all 28 energy terms."""
        x = self._x(x)
        c = self.components(x)
        values = {_TO_TINKER[k]: (c[k], getattr(self.ff, attr, 0)) for k, _, attr in _TERMS}
        parts = None
        if self.solvent:
            with self._double():
                parts = (self.ff.solvent.gb_energy(x).item(), self.ff.solvent.hpmf_energy(x).item())
                values["ES"] = (c["solvation"], self.ff.solvent.count(x))
        print_term_table(values, parts)

    def atom_energies(self, x=None):
        """Energy over individual atoms, as Tinker's analyze A: every term is shared by the
        atoms it involves (bond 1/2, angle 1/3, torsion and improper 1/4, half of each pair).
        Returns {term key: numpy array over atoms}, double precision."""
        x, f = self._x(x), self.ff
        c = f.params.consts
        z = lambda: torch.zeros(self.n, device=f.device, dtype=f.dtype)
        out = {k: z() for k in ("bond", "angle", "imptors", "torsion", "vdw", "charge")}
        with self._double(), torch.no_grad():
            e = 0.5 * f.bond_terms(x)
            out["bond"].index_add_(0, f.bi, e)
            out["bond"].index_add_(0, f.bj, e)
            e = f.angle_terms(x) / 3.0
            for a in (f.ai, f.aj, f.ak):
                out["angle"].index_add_(0, a, e)
            if f.ntors:
                e = 0.25 * f.torsion_terms(x)
                for a in (f.ti, f.tj, f.tk, f.tl):
                    out["torsion"].index_add_(0, a[f.tq], e)
            if f.nimptor:
                e = 0.25 * f.imptors_terms(x)
                for a in (f.ii_, f.ij_, f.ik_, f.il_):
                    out["imptors"].index_add_(0, a[f.iq], e)
            out["vdw"], out["charge"] = f.dense.atom_shares(x, c["electric"] / c["dielectric"])
            if self.solvent:
                out["solvation"] = f.solvent.atom_energies(x)
        return {k: v.detach().cpu().numpy() for k, v in out.items()}

    def residue_labels(self):
        """(chain, resseq, resname) per atom from the PDB input, or from a PDB written beside
        an .xyz (X_min.pdb next to X_min.xyz) with the same atom count; else None."""
        if self.pdb_atoms is not None and len(self.pdb_atoms) == self.n:
            return [(a.chain or "-", f"{a.resseq}{a.icode}", a.resname) for a in self.pdb_atoms]
        lines = None
        sib = _stem(self.path) + ".pdb"
        if os.path.isfile(sib):
            lines = [l.rstrip("\n") for l in open(sib) if l.startswith(("ATOM", "HETATM"))]
        if lines is None or len(lines) != self.n:
            return None
        return [((l[21:22].strip() or "-"), ((l[22:26] + l[26:27]).strip() or "-"),
                 (l[17:20].strip() or "-")) for l in lines]

    # ---- STEP 4: minimization -------------------------------------------------
    def _fun(self, x):
        x = x.detach().requires_grad_(True)
        e = self.ff.energy(x)
        g, = torch.autograd.grad(e, x)
        return e.detach(), g

    def _lbfgs_restarts(self, x0, grdmin, maxiter, verbose, maxrestart=20):
        """L-BFGS that restarts (fresh history) from the last point when the line search
        fails above grdmin, as long as every restart still makes progress."""
        x, f, rms, total, st = lbfgs(self._fun, x0, grdmin=grdmin, maxiter=maxiter,
                                     verbose=verbose)
        for _ in range(maxrestart):
            if st not in ("BadIntpln", "IntplnErr") or rms <= grdmin or total >= maxiter:
                break
            if verbose:
                print(f"\n Line search failed ({st}) at RMS gradient {rms:.4f}; "
                      "restarting L-BFGS from the current point")
            x2, f2, rms2, it2, st2 = lbfgs(self._fun, x, grdmin=grdmin,
                                           maxiter=maxiter - total, verbose=verbose)
            total += it2
            if f2 > f + 1e-6:                       # got worse: keep the previous point
                break
            progress = (f2 < f - 1e-9) or (rms2 < 0.999 * rms)
            x, f, rms, st = x2, f2, rms2, st2
            if not progress:
                break
        return x, f, rms, total, st

    def minimize(self, grdmin=0.01, maxiter=1000000, verbose=True):
        """Tinker L-BFGS to an RMS gradient of grdmin (kcal/mol/A).
        precision 'double': one L-BFGS (with automatic restarts).
        precision 'mixed' : stage 1 with single-precision pair terms stops at 2 x grdmin or at
        the first line-search failure (the single-precision noise floor); stage 2 finishes in
        double precision."""
        if self.precision != "mixed":
            x, e, rms, it, st = self._lbfgs_restarts(self.ff.coords(), grdmin, maxiter, verbose)
            return Result(e, rms, it, st, x)
        x, e, rms, it, st = lbfgs(self._fun, self.ff.coords(), grdmin=2.0 * grdmin,
                                  maxiter=maxiter, verbose=verbose, maxerr=1, banner=False)
        self.ff.set_precision("double")
        try:
            go_on = it < maxiter and rms > grdmin
            if verbose:
                why = ("reached 2 x grdmin" if st == "SmallGrad" else
                       "single-precision limit reached" if st in ("BadIntpln", "IntplnErr") else st)
                print(f"\n Mixed precision stage done: {it} iterations, RMS gradient {rms:.4f} "
                      f"({why})" + ("; refining in double precision" if go_on else ""))
            if go_on:
                x, e, rms, it2, st = self._lbfgs_restarts(x, grdmin, maxiter - it, verbose)
            else:
                e, g = self._fun(x)
                e = e.item()
                rms = g.norm(dim=1).pow(2).mean().sqrt().item()
                it2 = 0
                st = "SmallGrad" if rms <= grdmin else st
        finally:
            self.ff.set_precision("mixed")
        return Result(e, rms, it + it2, st, x)

    # ---- STEP 5: output files -------------------------------------------------
    def write_xyz(self, path, coords=None):
        """Tinker .xyz with types and connectivity."""
        s = self.structure
        c = (coords if coords is not None else self.ff.coords()).detach().cpu().tolist()
        with open(path, "w") as f:
            f.write(f"{s.n:6d}  {s.title}\n")
            for i in range(s.n):
                nb = "".join(f"{b + 1:6d}" for b in sorted(s.bonds[i]))
                f.write(f"{i + 1:6d}  {s.names[i]:<4s}"
                        f"{c[i][0]:12.6f}{c[i][1]:12.6f}{c[i][2]:12.6f}{s.types[i]:6d}{nb}\n")

    def write_pdb(self, path, coords=None):
        """PDB of every atom (protein input only).
        Returns the atom count, or None when the input was an .xyz."""
        if self.pdb_atoms is None:
            return None
        c = (coords if coords is not None else self.ff.coords()).detach().cpu().tolist()
        write_pdb_atoms(path, self.pdb_atoms, c)
        return len(c)

    def write_cif(self, path, coords=None):
        """mmCIF of every atom (protein input only). Returns the atom count, or None."""
        if self.pdb_atoms is None:
            return None
        c = (coords if coords is not None else self.ff.coords()).detach().cpu().tolist()
        write_cif_atoms(path, self.pdb_atoms, c, title=_stem(os.path.basename(path)))
        return len(c)


# ============================================================================
# STEPS 7-8 -- PER-ATOM ENERGY REPORT: .txt first, then .csv made from it
# ============================================================================

def write_atoms_txt(system, txt_path, label):
    """Step 7. Energy over every atom in Tinker's analyze A columns (EB ... EX), no total
    column. A check line compares the sum over all atoms with the total energy."""
    ae = system.atom_energies()
    zero = np.zeros(system.n)
    col = {t: zero for t in TINKER_TERMS}
    col.update({_TO_TINKER[k]: v for k, v in ae.items()})
    labs, st = system.residue_labels(), system.structure
    head = f" {'Atom':>6} {'Name':<5} {'Type':>5} {'Chain':>5} {'ResSeq':>7} {'ResName':>7}"
    with open(txt_path, "w") as f:
        f.write(" Potential Energy Breakdown over Atoms (kcal/mol)  --  preprocess_multi\n")
        f.write(f" File          : {label}\n")
        f.write(f" Atoms         : {system.n}\n")
        f.write(f" Force field   : {system.forcefield}\n")
        f.write(f" Solvent       : {system.solvent or 'vacuum'}\n")
        f.write(" Columns as Tinker's analyze A. Used here: EB bond, EA angle, EIT improper "
                "torsion, ET torsion,\n EV vdW, EC charge, ES solvation; all other terms are 0 "
                "for this force field.\n Each term is shared by its atoms: bond 1/2, angle 1/3, "
                "torsion and improper 1/4, half of every pair\n\n")
        f.write(head + "".join(f"{t:>14}" for t in TINKER_TERMS) + "\n")
        for i in range(system.n):
            ch, rs, rn = labs[i] if labs else ("-", "-", "-")
            f.write(f" {i + 1:>6} {st.names[i]:<5} {st.types[i]:>5} {ch:>5} {rs:>7} {rn:>7}"
                    + "".join(f"{col[t][i]:14.6f}" for t in TINKER_TERMS) + "\n")
        f.write("\n Sum over atoms" + " " * (len(head) - 15)
                + "".join(f"{col[t].sum():14.6f}" for t in TINKER_TERMS) + "\n")
        total = system.energy()
        summed = float(sum(col[t].sum() for t in TINKER_TERMS))
        f.write(f" Total energy from analyze (check) : {total:.4f}\n")
    if abs(total - summed) > 1e-2:
        print(f" WARNING: per-atom energies sum to {summed:.4f} but the total energy is "
              f"{total:.4f}", file=sys.stderr)
    return txt_path


def _read_atoms_txt(txt_path):
    """Parse the per-atom .txt -> (term columns, [one dict per atom])."""
    keys, rows = None, []
    for line in open(txt_path):
        t = line.split()
        if not t:
            continue
        if t[0] == "Atom" and "ResName" in t:              # column header
            keys = t[6:]
        elif keys and t[0].isdigit() and len(t) == 6 + len(keys):
            r = {"atom": int(t[0]), "name": t[1], "type": int(t[2]), "chain": t[3],
                 "resseq": t[4], "resname": t[5]}
            r.update({k: float(v) for k, v in zip(keys, t[6:])})
            rows.append(r)
    return keys, rows


def _num(v):
    """CSV number: 4 decimals, and a plain 0 when the value rounds to zero (as in Tinker's table)."""
    if not isinstance(v, float):
        return v
    r = round(v, 4)
    return 0 if r == 0 else r


def atoms_txt_to_csv(txt_path, csv_path=None):
    """Step 8. Atom-wise .csv from the per-atom .txt: one row per atom, 28 term columns."""
    csv_path = csv_path or _stem(txt_path) + ".csv"
    _, rows = _read_atoms_txt(txt_path)
    cols = ["atom", "name", "type", "chain", "resseq", "resname"] + list(TINKER_TERMS)
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: _num(v) for k, v in r.items()})
    return csv_path


def residues_txt_to_csv(txt_path, csv_path):
    """Step 9. Residue-wise .csv from the same per-atom .txt: all atoms of a residue are
    grouped and the arithmetic MEAN of each of the 28 energy terms is taken independently
    (sum over the residue's atoms / number of atoms; hydrogens and zeros count).
    Columns: Chain, Residue (number), then EB ... EX. One row per residue, in file order. Returns the path, or None when the structure has no residue information
    (an .xyz input without a PDB beside it)."""
    _, rows = _read_atoms_txt(txt_path)
    groups = {}                                            # (chain, resseq, resname) -> sums
    for r in rows:
        g = groups.setdefault((r["chain"], r["resseq"], r["resname"]),
                              {"atoms": 0, **{t: 0.0 for t in TINKER_TERMS}})
        g["atoms"] += 1
        for t in TINKER_TERMS:
            g[t] += r[t]
    if not groups or set(groups) == {("-", "-", "-")}:
        return None
    cols = ["Chain", "Residue"] + list(TINKER_TERMS)
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        for (chain, resseq, resname), g in groups.items():
            n = g["atoms"]
            wr.writerow({"Chain": chain, "Residue": resseq, **{t: _num(g[t] / n) for t in TINKER_TERMS}})
    return csv_path


# ============================================================================
# THE WORKFLOWS, step by step
# ============================================================================

def _step(n, text, quiet):
    if not quiet:
        print(f"\n Step {n}: {text}")


def run_minimize(path, cfg, outdir=None, write_pdb_file=True, quiet=False):
    """STEP 2 load -> 3 start energy -> 4 minimize -> 5 save -> 6 re-read and analyze ->
    7 per-atom energies (temporary .txt) -> 8 residue-wise .csv (mean per residue).
    Kept: X_min.pdb (protein input) and X_min.csv. The working files X_min.xyz and
    X_min_atoms.txt are deleted when the run finishes; no atom .csv and no .cif are written."""
    t0 = time.time()
    base = os.path.join(outdir, os.path.basename(_stem(path))) if outdir else _stem(path)
    out_xyz = base + "_min.xyz"
    txt = base + "_min_atoms.txt"                            # temporary

    _step(2, f"load {os.path.basename(path)} and build the force field", quiet)
    s = System(path, cfg, verbose=not quiet)
    if not quiet:
        print(f"   {s.n} atoms, {s.forcefield}, {s.device}, {s.precision} precision")

    _step(3, "energy of the starting structure", quiet)
    e0 = s.energy()
    if not quiet:
        s.print_energy()

    _step(4, f"minimize (RMS gradient {cfg.grdmin})", quiet)
    res = s.minimize(grdmin=cfg.grdmin, maxiter=cfg.maxiter, verbose=not quiet)

    _step(5, "save the minimized structure", quiet)
    s.write_xyz(out_xyz, res.coords)                         # working file: needed for step 6
    written = []
    if write_pdb_file and s.write_pdb(base + "_min.pdb", res.coords):
        written.append(base + "_min.pdb")

    try:
        _step(6, f"read {os.path.basename(out_xyz)} back in and analyze it", quiet)
        s2 = System(out_xyz, cfg)
        if not quiet:
            s2.print_energy()

        _step(7, "per-atom energy breakdown (temporary .txt)", quiet)
        write_atoms_txt(s2, txt, os.path.basename(out_xyz))

        _step(8, "average the atoms of each residue -> residue-wise .csv", quiet)
        res_csv = residues_txt_to_csv(txt, base + "_min.csv")
        if res_csv:
            written.append(res_csv)
        else:
            print("   no residue information (needs a PDB input): residue .csv skipped")
    finally:
        if os.path.exists(txt):                              # temporary per-atom .txt
            os.remove(txt)

    if os.path.exists(out_xyz):                              # finished: remove the .xyz too
        os.remove(out_xyz)

    print(f"\n {os.path.basename(path)}: start {e0:.4f} -> final {res.energy:.4f} kcal/mol   "
          f"RMS gradient {res.rms_gradient:.4f}   {res.iterations} iterations   {res.status}   "
          f"{time.time() - t0:.1f} s")
    print(" Wrote: " + ", ".join(os.path.basename(w) for w in written))
    return res


def run_analyze(path, cfg, outdir=None, quiet=False):
    """STEP 2 load -> 3 energy -> 4 per-atom energies (temporary .txt) -> 5 residue-wise .csv
    (mean per residue), for a structure you already have (a minimized .xyz, Tinker's .xyz_2, a PDB).
    Output: X.csv (the temporary .txt is deleted; no atom .csv). Your input is never deleted."""
    base = os.path.join(outdir, os.path.basename(_stem(path))) if outdir else _stem(path)
    txt = base + "_atoms.txt"                                # temporary
    _step(2, f"load {os.path.basename(path)} and build the force field", quiet)
    s = System(path, cfg, verbose=not quiet)
    _step(3, "energy", quiet)
    s.print_energy()
    written = []
    try:
        _step(4, "per-atom energy breakdown (temporary .txt)", quiet)
        write_atoms_txt(s, txt, os.path.basename(path))
        _step(5, "average the atoms of each residue -> residue-wise .csv", quiet)
        res_csv = residues_txt_to_csv(txt, base + ".csv")
        if res_csv:
            written.append(res_csv)
        else:
            print("   no residue information (needs a PDB input, or X.pdb beside X.xyz): "
                  "residue .csv skipped")
    finally:
        if os.path.exists(txt):
            os.remove(txt)
    print("\n Wrote: " + ", ".join(os.path.basename(w) for w in written))


# ============================================================================
# COMMAND LINE
#   python preprocess_multi.py minimize X.pdb -k force.key
#   python preprocess_multi.py analyze  X_min.xyz -k force.key
# ============================================================================

def build_parser():
    ap = argparse.ArgumentParser(prog="preprocess_multi",
                                 description="Multi-chain preprocessing in one file: GB-HPMF implicit solvent, "
                                             "Tinker L-BFGS minimization, per-residue energy report.")
    ap.add_argument("--version", action="version", version=f"preprocess_multi {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, text in (("minimize", "minimize, then the residue-wise energy .csv of the result"),
                       ("analyze", "energy and residue-wise .csv of an existing structure")):
        p = sub.add_parser(name, help=text)
        p.add_argument("input", nargs="+", help="structure file(s): .pdb or Tinker .xyz")
        p.add_argument("prmfile", nargs="?", default=None,
                       help="parameter file (not needed with -k)")
        p.add_argument("-k", "--key", help="Tinker keyfile: 'parameters' / 'forcefield' give the "
                       ".prm, 'solvate GB-HPMF' turns the implicit solvent on (no solvate = vacuum)")
        p.add_argument("--solvent", default=None, choices=list(SOLVENTS),
                       help="overrides the keyfile (default without -k: gb-hpmf)")
        p.add_argument("--precision", default="mixed", choices=["mixed", "double"],
                       help="mixed (default): single-precision pair terms, finished in double; "
                            "double: everything in double precision")
        p.add_argument("--device", default="auto", help="auto, cpu or cuda[:N]")
        p.add_argument("--outdir", help="folder for the output files (default: beside each input)")
        p.add_argument("--quiet", action="store_true", help="print results only")
        p.add_argument("--incomplete", choices=["error", "truncate", "drop"], default="error",
                       help="PDB: residues missing heavy atoms: error (default), truncate the side "
                            "chain to ALA/GLY, or drop the residue")
        p.add_argument("--gaps", choices=["join", "cap"], default="join",
                       help="PDB: chain breaks (missing residues): join = bond the two sides as "
                            "Tinker's pdbxyz does (default); cap = make each side a chain end "
                            "(NH3+ / COO-)")
        p.add_argument("--his", choices=["keep", "pdbxyz", "hid", "hie", "hip"], default="keep",
                       help="PDB: protonation of plain HIS residues: keep = from the ring hydrogens "
                            "in the file (default), pdbxyz = HIP as Tinker, or hid / hie / hip")
        p.add_argument("--keep-water", action="store_true", help=argparse.SUPPRESS)   # no longer used
        p.add_argument("--force", action="store_true", help=argparse.SUPPRESS)        # no longer used
        p.add_argument("--add-h", default=None, help=argparse.SUPPRESS)               # no longer used
        if name == "minimize":
            p.add_argument("--grdmin", type=float, default=0.01, help="RMS gradient to stop at")
            p.add_argument("--maxiter", type=int, default=1000000, help="iteration limit")
            p.add_argument("--no-pdb", action="store_true", help="don't write the minimized .pdb")
            p.add_argument("--no-cif", action="store_true", help=argparse.SUPPRESS)       # no longer used (.cif is not written)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:                                                    # STEP 1
        cfg = make_settings(args)
    except _ERRORS as ex:
        print(f"preprocess_multi: {_message(ex)}", file=sys.stderr)
        return 1
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
    if not args.quiet:
        print("\n Step 1: settings")
        for note in cfg.notes:
            print(f"   {note}")
    failed = 0
    for path in args.input:
        try:
            if args.command == "minimize":
                run_minimize(path, cfg, args.outdir, not args.no_pdb, args.quiet)
            else:
                run_analyze(path, cfg, args.outdir, args.quiet)
        except _ERRORS as ex:
            print(f"preprocess_multi: {path}: {_message(ex)}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
