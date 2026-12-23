
"""Section 2.2 - charge-domain model of a two-cell series supercapacitor module.

Immediate-branch differential capacitance  Cd(v) = C0 + kv*v   (Zubieta & Bonert).
Charge and stored energy follow by integration, with dH/dq = v, so every energy
below is evaluated in closed form from the H primitive rather than by quadrature.
"""
import numpy as np, itertools
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# --- test article (exact as printed in the manuscript) -------------------------
C0 = np.array([0.742000, 0.883238])      # F
KV = np.array([0.0890,   0.1060])        # F/V
R_NOM, G_NOM, TAU_NOM = 0.10, 0.05, 0.5  # ohm, A/V, s
GUARD = (1.980, 2.020)                   # V, absolute protection band
VCELL_MIN, VPACK_MIN = 1.730, 3.50       # V, loaded cutoffs
IL, T_HOLD, E_REQ = 0.10, 3.0, 0.850     # A, s, J

Cd  = lambda v, c0=C0, kv=KV: c0 + kv*v
Q   = lambda v, c0=C0, kv=KV: c0*v + 0.5*kv*v*v
Vof = lambda q, c0=C0, kv=KV: (-c0 + np.sqrt(c0*c0 + 2.0*kv*q))/kv   # inverse of Q
H   = lambda v, c0=C0, kv=KV: 0.5*c0*v*v + (kv/3.0)*v**3

def hold(v0, ib0, c0=C0, kv=KV, g=G_NOM, tau=TAU_NOM, T=T_HOLD, leak=(0.0, 0.0), n=2001):
    """Eq. (2): balancer shuttle with first-order lag, integrated in absolute cell
    voltages from the prepared state, with optional constant per-cell leakage."""
    lk = np.asarray(leak, float)
    f = lambda t, y: [( y[2]-lk[0])/Cd(y[0], c0[0], kv[0]),
                      (-y[2]-lk[1])/Cd(y[1], c0[1], kv[1]),
                      (g*(y[1]-y[0]) - y[2])/tau]
    s = solve_ivp(f, (0, T), [v0[0], v0[1], ib0], rtol=1e-12, atol=1e-14,
                  dense_output=True, max_step=T/400)
    ts = np.linspace(0, T, n); Y = s.sol(ts)
    # Include interior turning points of each cell for constant leakage.
    extrema = [0.0, T]
    for target in (lk[0], -lk[1]):
        offsets = Y[2] - target
        for a, b in zip(np.nonzero(offsets[:-1]*offsets[1:] < 0)[0],
                        np.nonzero(offsets[:-1]*offsets[1:] < 0)[0]+1):
            extrema.append(brentq(lambda t: s.sol(t)[2]-target, ts[a], ts[b]))
    Vext = np.column_stack((Y[:2], s.sol(extrema)[:2]))
    return dict(ts=ts, Y=Y, vT=Y[:2, -1].copy(), X=float(Q(Y[0, -1], c0[0], kv[0]) - Q(v0[0], c0[0], kv[0]) + lk[0]*T),
                vmax=Vext.max(axis=1), vmin=Vext.min(axis=1))

def dispatch(vT, c0=C0, kv=KV, r=(R_NOM, R_NOM), vcm=VCELL_MIN, Vpm=VPACK_MIN, Il=IL):
    """Eqs. (3)-(5): constant-current discharge to the FIRST cutoff, pack or either
    cell.  u_i are open-circuit voltages; the ESR drop enters the cutoff tests and
    the energy once each."""
    vT = np.asarray(vT, float); r = np.asarray(r, float)
    Q0 = Q(vT, c0, kv); R = r.sum()
    qc = np.where(vT - Il*r <= vcm, 0.0,
                  Q0 - Q(np.minimum(vT, vcm + Il*r), c0, kv))
    VL = lambda q: Vof(Q0[0]-q, c0[0], kv[0]) + Vof(Q0[1]-q, c0[1], kv[1]) - Il*R
    if VL(0.0) <= Vpm:
        qp = 0.0
    elif VL(qc.min()) > Vpm:
        qp = np.inf
    else:
        qp = brentq(lambda q: VL(q)-Vpm, 0.0, qc.min(), xtol=1e-14, rtol=1e-15)
    cands = {'cell1': qc[0], 'cell2': qc[1], 'pack': qp}
    which = min(cands, key=cands.get); qcut = max(cands[which], 0.0)
    u_end = np.array([Vof(Q0[i]-qcut, c0[i], kv[i]) for i in (0, 1)])
    E = sum(H(vT[i], c0[i], kv[i]) - H(u_end[i], c0[i], kv[i]) for i in (0, 1)) - Il*R*qcut
    return dict(E=E, qcut=qcut, which=which, u_end=u_end, V_end=u_end - Il*r)


def check_port_hamiltonian():
    """Verify the port-model hold, loaded outputs, and power balance."""
    inductance = TAU_NOM / G_NOM
    resistance = 1.0 / G_NOM
    interconnection = np.array([[0., 0., 1.], [0., 0., -1.], [-1., 1., 0.]])
    damping = np.diag([0., 0., resistance])
    ports = np.array([[-1., 0., -1., 0.], [0., -1., 0., -1.], [0., 0., 0., 0.]])
    esr = np.array([0.11, 0.13])
    feedthrough = np.diag([0., 0., *esr])

    def evaluate(state, currents, standby):
        effort = np.r_[Vof(state[:2]), state[2] / inductance]
        rate = standby * (interconnection - damping) @ effort + ports @ currents
        output = ports.T @ effort + feedthrough @ currents
        dissipation = standby * (effort @ damping @ effort) + currents @ feedthrough @ currents
        return rate, output, effort @ rate, dissipation

    prepared = np.array([1.98519, 1.99370])
    initial_current = 0.020
    leakage = np.array([18e-6, 34e-6])
    initial_state = np.r_[Q(prepared), inductance * initial_current]
    standby_currents = np.r_[leakage, 0., 0.]
    explicit = hold(prepared, initial_current, leak=leakage)
    canonical = solve_ivp(lambda _, state: evaluate(state, standby_currents, 1)[0],
                          (0., T_HOLD), initial_state, t_eval=explicit['ts'],
                          rtol=1e-12, atol=1e-14, max_step=T_HOLD/400)
    np.testing.assert_allclose(Vof(canonical.y[:2].T), explicit['Y'][:2].T,
                               rtol=0., atol=1e-10)
    np.testing.assert_allclose(canonical.y[2] / inductance, explicit['Y'][2],
                               rtol=0., atol=1e-10)
    handoff = canonical.y[:, -1]
    pulse_currents = np.array([0., 0., IL, IL])
    for removed in (0., 0.11, 0.22):
        state = handoff - np.array([removed, removed, 0.])
        rate, output, storage_rate, dissipation = evaluate(state, pulse_currents, 0)
        np.testing.assert_allclose(rate, [-IL, -IL, 0.])
        np.testing.assert_allclose(-output[2:], Vof(state[:2]) - IL*esr)
        np.testing.assert_allclose(storage_rate, pulse_currents @ output - dissipation)
    _, output, storage_rate, dissipation = evaluate(initial_state, standby_currents, 1)
    np.testing.assert_allclose(storage_rate, standby_currents @ output - dissipation)
    np.testing.assert_allclose(storage_rate, -resistance * initial_current**2
                               - prepared @ leakage)
    assert storage_rate <= 0.
    print("Port check: matched hold trajectories, loaded voltages and power balance.")


check_port_hamiltonian()

V_DECL = np.array([1.98519, 1.99370])    # declared preparation
print("Cd at 2 V          :", Cd(np.array([2.0, 2.0])), "F")
print("series equiv at 2 V:", 1.0/(1/Cd(2.0, C0[0], KV[0]) + 1/Cd(2.0, C0[1], KV[1])), "F")
print("rise 0->2 V        :", 2*KV/C0*100, "%")
print("declared prep      : mean %.6f V, mismatch %.2f mV, q_tot %.6f C"
      % (V_DECL.mean(), (V_DECL[1]-V_DECL[0])*1e3, Q(V_DECL).sum()))
d0 = dispatch(hold(V_DECL, 0.0)['vT'])
print("E at zero residual : %.6f J  (first cutoff: %s)" % (d0['E'], d0['which']))


"""Section 2.3 - why no corner reduction is used over the hold.

For the discharge at a FIXED terminal state, E_out is monotone in each capacitance,
each ESR and each threshold, so the worst case sits at a corner.  The hold is not
like that: the capacitances also move the reachable terminal state and the whole
trajectory.  The all-low capacitance corner is therefore not the guard-worst corner,
and the following counterexample settles it.
"""
def guard_margin(ib0, v0, fac=(1.0, 1.0), leak=(0.0, 0.0), g=G_NOM, tau=TAU_NOM):
    f = np.asarray(fac, float)
    h = hold(v0, ib0, c0=C0*f, kv=KV*f, g=g, tau=tau, leak=leak)
    return min(GUARD[1] - h['vmax'].max(), h['vmin'].min() - GUARD[0])

def guard_ceiling(v0, fac=(1.0, 1.0), leak=(0.0, 0.0), hi=0.06, **kw):
    """largest initial residual current for which no cell leaves the band."""
    if guard_margin(0.0, v0, fac, leak, **kw) < 0: return None
    while guard_margin(hi, v0, fac, leak, **kw) > 0: hi *= 2
    return brentq(lambda x: guard_margin(x, v0, fac, leak, **kw), 0.0, hi, xtol=1e-10)

v_prep = np.array([2.015, 2.015]); ib0 = 0.009855
print("prepared 2.015 V per cell, ib(0) = 9.855 mA, zero leakage, nominal g and tau\n")
print(f"{'capacitance factors':22s}{'peak cell voltage (V)':>24s}{'margin to 2.020 V':>20s}"
      f"{'verdict':>10s}{'ceiling (mA)':>14s}")
for fac in [(0.95, 0.95), (0.95, 1.05), (1.05, 0.95), (1.05, 1.05), (1.00, 1.00)]:
    f = np.asarray(fac)
    pk = hold(v_prep, ib0, c0=C0*f, kv=KV*f)['vmax'].max()
    ce = guard_ceiling(v_prep, fac)
    print(f"{str(fac):22s}{pk:24.9f}{(GUARD[1]-pk)*1e6:+17.2f} uV"
          f"{'PASS' if pk <= GUARD[1] else 'FAIL':>10s}{ce*1e3:14.4f}")
print("\nThe all-low corner passes and a mixed corner fails, by 9 uV.  Sampling interior")
print("draws cannot certify a corner reduction, so Sections 4 and 5 use relaxation and")
print("enclosure instead, neither of which needs one.")


"""Section 3 - branch structure of the first-cutoff energy.

Eq. (6) gives dq_cut/dX on each branch; Eq. (7) differentiates Eq. (5) at fixed
total charge.  Two distinct mechanisms make delivered energy non-monotone: a kink
where the active cutoff changes, and an interior maximum on a single branch.
"""
print("-- delivered energy against initial residual current (declared preparation) --")
print(f"{'ib(0) (mA)':>12s}{'peak excursion (mV)':>22s}{'E_out (J)':>12s}{'binding cutoff':>17s}")
for ib in (0.0, 0.010, 0.030, 0.050):
    h = hold(V_DECL, ib); d = dispatch(h['vT'])
    exc = max(abs(h['Y'][0]-V_DECL[0]).max(), abs(h['Y'][1]-V_DECL[1]).max())
    print(f"{ib*1e3:12.1f}{exc*1e3:22.3f}{d['E']:12.6f}{d['which']:>17s}")

def dEdX_analytic(v):
    """Eq. (7) evaluated for a direct discharge from the prepared state v."""
    d = dispatch(v); u = d['u_end']; a = 1.0/Cd(u)
    qp = {'pack': (a[0]-a[1])/(a[0]+a[1]), 'cell1': 1.0, 'cell2': -1.0}[d['which']]
    return (v[0]-v[1]) - (u[0]-u[1]) + qp*(u.sum() - IL*2*R_NOM), d['which'], qp

def state_fixed_charge(delta, qtot):
    v1 = brentq(lambda x: Q(x, C0[0], KV[0]) + Q(x+delta, C0[1], KV[1]) - qtot,
                1.5, 2.4, xtol=1e-15)
    return np.array([v1, v1+delta])

QTOT = Q(V_DECL).sum()
print("\n-- Eq. (7) against central differences (1 uC step), fixed total charge --")
print(f"{'delta (mV)':>12s}{'cutoff':>9s}{'dq_cut/dX':>12s}{'analytic (V)':>15s}{'numeric (V)':>14s}")
for dlt in (-0.00851, 0.0, 0.00851, -0.020):
    v = state_fixed_charge(dlt, QTOT); an, w, qp = dEdX_analytic(v)
    e = 1e-6; q = Q(v)
    num = (dispatch(Vof(q+np.array([e, -e])))['E'] -
           dispatch(Vof(q+np.array([-e, e])))['E'])/(2*e)
    print(f"{dlt*1e3:12.2f}{w:>9s}{qp:12.4f}{an:15.5f}{num:14.5f}")

print("\n-- mechanism 1: a kink where the active cutoff changes (reversed polarity) --")
v_rev = state_fixed_charge(-0.00851, QTOT)
for ib in (0.0, 0.0155, 0.050, 0.085, 0.100):
    h = hold(v_rev, ib); d = dispatch(h['vT'])
    print(f"   ib(0)={ib*1e3:6.1f} mA  E={d['E']*1e3:8.3f} mJ  cutoff={d['which']:5s}"
          f"  guard margin={guard_margin(ib, v_rev)*1e3:+6.2f} mV")
lo, hi = 0.070, 0.100
for _ in range(40):
    mid = 0.5*(lo+hi)
    if dispatch(hold(v_rev, mid)['vT'])['which'] == 'pack': lo = mid
    else: hi = mid
print(f"   binding cutoff changes pack -> cell 2 at {0.5*(lo+hi)*1e3:.3f} mA")

print("\n-- mechanism 2: an interior maximum with NO cutoff change (identical cells) --")
c0i = np.array([0.80, 0.80]); kvi = np.array([0.10, 0.10])
qt = Q(np.array([2.0, 2.0]), c0i, kvi).sum()
def E_ident(X):
    v = Vof(np.array([qt/2 + X, qt/2 - X]), c0i, kvi)
    d = dispatch(v, c0=c0i, kv=kvi, r=(0.10, 0.10))
    return d['E'], d['which']
print(f"{'X (mC)':>10s}{'E_out (mJ)':>14s}{'cutoff':>9s}")
for X in (-0.020, -0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015, 0.020):
    E, w = E_ident(X); print(f"{X*1e3:+10.1f}{E*1e3:14.4f}{w:>9s}")
Xs = np.linspace(-0.020, 0.020, 401); Es = np.array([E_ident(X)[0] for X in Xs])
ws = {E_ident(X)[1] for X in Xs}
print(f"   active cutoff over this range: {ws};  maximum at X = {Xs[Es.argmax()]*1e3:+.3f} mC")
print("   Q^-1 is strictly concave, so the open-circuit sum is largest at equal charges:")
print("   the pack-limited energy has a strict interior maximum in the transfer.")
print("   Beyond about +/-22 mC a cell cutoff takes over and the kink mechanism returns.")


"""Section 4 - rejecting an underprepared state, without any balancer model.

Relax twice.  (i) Allow ANY terminal charge split that keeps both cells inside the
guard at the prepared total charge, in place of the trajectory Eq. (2) reaches.
(ii) Remove the per-cell loaded cutoffs, leaving only the pack cutoff.  Both
relaxations can only raise the energy, so the maximum over the relaxed set is an
upper bound on what the module can deliver, for every balancer and every residual.
"""
def pack_only_energy(vT, fac=(1.0, 1.0), r=(0.13, 0.13), Vpm=3.51, Il=IL):
    f = np.asarray(fac, float); c0, kv = C0*f, KV*f
    vT = np.asarray(vT, float); Q0 = Q(vT, c0, kv); R = np.sum(r)
    VL = lambda q: Vof(Q0[0]-q, c0[0], kv[0]) + Vof(Q0[1]-q, c0[1], kv[1]) - Il*R
    if VL(0.0) <= Vpm: return 0.0
    qc = brentq(lambda q: VL(q)-Vpm, 0.0, Q0.min()*0.999999, xtol=1e-14, rtol=1e-15)
    u = np.array([Vof(Q0[i]-qc, c0[i], kv[i]) for i in (0, 1)])
    return sum(H(vT[i], c0[i], kv[i]) - H(u[i], c0[i], kv[i]) for i in (0, 1)) - Il*R*qc

def rejection_bound(v_prep, fac=(1.0, 1.0), r=(0.13, 0.13), Vpm=3.51, Il=IL):
    """max pack-only energy over every guard-admissible terminal split."""
    f = np.asarray(fac, float); c0, kv = C0*f, KV*f
    qtot = Q(np.asarray(v_prep), c0, kv).sum()
    v1_lo = max(GUARD[0], Vof(qtot - Q(GUARD[1], c0[1], kv[1]), c0[0], kv[0]))
    v1_hi = min(GUARD[1], Vof(qtot - Q(GUARD[0], c0[1], kv[1]), c0[0], kv[0]))
    partner = lambda v1: Vof(qtot - Q(v1, c0[0], kv[0]), c0[1], kv[1])
    voltage_floor = Vpm + Il*np.sum(r) - GUARD[1]
    if not Cd(GUARD[1], c0[0], kv[0]) < Cd(voltage_floor, c0[1], kv[1]):
        raise ValueError("Terminal split maximizer requires the stated capacitance ordering.")
    if v1_lo > v1_hi + 1e-12:
        raise ValueError("The terminal charge set is empty.")
    optimum = (v1_hi, partner(v1_hi))
    return pack_only_energy(optimum, fac, r, Vpm, Il), optimum, (v1_lo, v1_hi)

print("declared preparation, zero leakage, both ESR 0.13 ohm, pack cutoff 3.51 V\n")
for fac, lab in (((1.0, 1.0), 'nominal capacitance'), ((0.95, 0.95), '95% capacitance')):
    E, split, rng = rejection_bound(V_DECL, fac=fac)
    print(f"  {lab:20s} upper bound {E*1e3:9.3f} mJ   optimal terminal split "
          f"({split[0]:.6f}, {split[1]:.6f}) V   duty 850 mJ -> "
          f"{'INFEASIBLE' if E < E_REQ else 'not excluded'}")
print("\n  Nominal capacitance lies inside every centred grading interval, so the first")
print("  row excludes any repair by capacitance grading alone at this preparation.")

# ordering domain used in the proof (Appendix B.2)
print(f"\n  pre-cutoff open-circuit sum >= {3.51 + IL*0.26:.3f} V, so each u_i >= "
      f"{3.51 + IL*0.26 - GUARD[1]:.3f} V; on that domain Cd1 < Cd2 holds throughout.")

print("\n-- upper bound against prepared voltage (equal-voltage preparations) --")
MUS = np.arange(1.985, 2.0201, 0.0025)
REJ = {lab: np.array([rejection_bound(np.array([m, m]), fac=fac)[0] for m in MUS])
       for fac, lab in (((1.0, 1.0), 'nominal'), ((0.95, 0.95), '95%'))}
for lab in REJ:
    cross = MUS[np.argmax(REJ[lab] >= E_REQ)] if (REJ[lab] >= E_REQ).any() else None
    print(f"  {lab:8s} reaches the 850 mJ duty near {cross*1e3:.0f} mV"
          f"   (range {REJ[lab][0]*1e3:.1f} to {REJ[lab][-1]*1e3:.1f} mJ)")


"""Section 5 - a sufficient preparation, with the hold enclosed.

The hold is not sampled: a first-exit argument proves that both cells stay inside a
6 mV envelope for every admissible parameter and every tau > 0.  The pulse is then
evaluated from the bottom of that envelope at the adverse discharge corner, where
fixed-terminal-state monotonicity does apply.
"""
def pulse_at_fixed_charge(vT, fac, r, qrem, Il=IL):
    f = np.asarray(fac, float); c0, kv = C0*f, KV*f
    vT = np.asarray(vT, float); r = np.asarray(r, float)
    Q0 = Q(vT, c0, kv); R = r.sum()
    u = np.array([Vof(Q0[i]-qrem, c0[i], kv[i]) for i in (0, 1)])
    E = sum(H(vT[i], c0[i], kv[i]) - H(u[i], c0[i], kv[i]) for i in (0, 1)) - Il*R*qrem
    return E, u - Il*r

# ---- the enclosure, verified against 192 corner trajectories (the proof needs none)
ENV, HALF, GMAX, LKMAX = 3e-3, 1e-3, 0.075, 50e-6
MU_SUF = 2.015
corners = list(itertools.product((0.95, 1.05), (0.95, 1.05), (0.0, GMAX),
                                 (0.05, 0.5, 5.0), (0.0, LKMAX), (-HALF, HALF), (-HALF, HALF)))
TRAJ = []
hi_, lo_ = -9.0, 9.0
for f1, f2, g, tau, lk, d1, d2 in corners:
    h = hold(np.array([MU_SUF+d1, MU_SUF+d2]), 0.0, c0=C0*np.array([f1, f2]),
             kv=KV*np.array([f1, f2]), g=g, tau=tau, leak=(lk, lk), n=241)
    TRAJ.append((h['ts'], h['Y'][0], h['Y'][1]))
    hi_ = max(hi_, h['vmax'].max()); lo_ = min(lo_, h['vmin'].min())
Cd_min = 0.95*(C0[0] + KV[0]*(MU_SUF-ENV)); ib_max = GMAX*2*ENV + LKMAX
print(f"first-exit bound: |i_b| <= {GMAX*2*ENV*1e3:.2f} mA, with leakage {ib_max*1e3:.2f} mA;"
      f" Cd >= {Cd_min:.4f} F; drift <= {ib_max*T_HOLD/Cd_min*1e3:.3f} mV < {(ENV-HALF)*1e3:.0f} mV")
print(f"{len(corners)} corner trajectories lie in [{lo_:.6f}, {hi_:.6f}] V, inside the"
      f" [{MU_SUF-ENV:.3f}, {MU_SUF+ENV:.3f}] V envelope\n")

def sufficiency(mu, fac=0.95, r=0.13, lk=LKMAX, vcm=1.735, Vpm=3.51,
                gmax=GMAX, half=HALF, env=ENV, Il=IL):
    """largest guarded pulse from the bottom of the envelope at the adverse corner."""
    if mu + env > GUARD[1] or mu - env < GUARD[0]: return None
    if (gmax*2*env + lk)*T_HOLD/(fac*(C0[0] + KV[0]*(mu-env))) >= env - half: return None
    vT = np.array([mu-env, mu-env]); F = (fac, fac); rr = (r, r)
    marg = lambda q: (lambda E, V: (min(V[0]-vcm, V[1]-vcm, V.sum()-Vpm), E))(
        *pulse_at_fixed_charge(vT, F, rr, q, Il))
    if marg(0.01)[0] < 0: return None
    qmax = brentq(lambda q: marg(q)[0], 0.01, 0.40, xtol=1e-10)
    E, V = pulse_at_fixed_charge(vT, F, rr, qmax*(1-1e-9), Il)
    return dict(E=E, q=qmax, t=qmax/Il, V=V, mcell=min(V)-vcm, mpack=V.sum()-Vpm)

print("-- guaranteed pulse at 2.015 V, worst discharge corner (95% C, 0.13 ohm, high thresholds)")
E228, V228 = pulse_at_fixed_charge([MU_SUF-ENV, MU_SUF-ENV], (0.95, 0.95), (0.13, 0.13), 0.228)
print(f"   at exactly 0.228 C ({0.228/IL:.2f} s): E = {E228*1e3:.3f} mJ, "
      f"cell margins {(V228[0]-1.735)*1e3:+.3f} / {(V228[1]-1.735)*1e3:+.3f} mV, "
      f"pack margin {(V228.sum()-3.51)*1e3:+.3f} mV")
s = sufficiency(MU_SUF)
print(f"   largest guarded removed charge {s['q']:.6f} C ({s['t']:.3f} s), E = {s['E']*1e3:.3f} mJ")
print("   the binding quantity is the weaker cell's margin, not the energy margin")

MUS_S = np.arange(1.995, 2.01701, 0.0005)
SUF = np.array([(lambda r: np.nan if r is None else r['E'])(sufficiency(m)) for m in MUS_S])
ok = ~np.isnan(SUF) & (SUF >= E_REQ)
print(f"\n   guarantee first reaches 850 mJ at {MUS_S[ok][0]*1e3:.1f} mV "
      f"({SUF[ok][0]*1e3:.2f} mJ)")

print("\n-- Section 5.3: which tolerance group costs what --")
CFG = [("preparation error only", dict(fac=1.0, r=0.10, lk=0.0, vcm=1.730, Vpm=3.50)),
       ("+ cell capacitance -5%", dict(fac=0.95, r=0.10, lk=0.0, vcm=1.730, Vpm=3.50)),
       ("+ ESR to 0.13 ohm",      dict(fac=0.95, r=0.13, lk=0.0, vcm=1.730, Vpm=3.50)),
       ("+ leakage 50 uA/cell",   dict(fac=0.95, r=0.13, lk=LKMAX, vcm=1.730, Vpm=3.50)),
       ("+ threshold tolerances", dict(fac=0.95, r=0.13, lk=LKMAX, vcm=1.735, Vpm=3.51))]
print(f"{'tolerance groups included':30s}{'min prepared V (mV)':>21s}{'increase':>11s}"
      f"{'guarantee at 2.015 V (mJ)':>27s}")
prev = None
for lab, kw in CFG:
    vals = np.array([(lambda r: np.nan if r is None else r['E'])(sufficiency(m, **kw))
                     for m in MUS_S])
    good = ~np.isnan(vals) & (vals >= E_REQ)
    mmin = MUS_S[good][0] if good.any() else np.nan
    inc = "" if prev is None or np.isnan(mmin) else f"+{(mmin-prev)*1e3:.1f} mV"
    print(f"{lab:30s}{mmin*1e3:21.1f}{inc:>11s}{sufficiency(2.015, **kw)['E']*1e3:27.2f}")
    if not np.isnan(mmin): prev = mmin
print("   (the first row is at the bottom of the scanned range, so it is an upper limit)")


"""Section 6 and Appendix A.3-A.4 - allocation is a conditional interaction, and the
transferred-charge observable needs its leakage terms.
"""
droop_grad = lambda v: -KV[0]/Cd(v)[0]**3 + KV[1]/Cd(v)[1]**3
print("Eq. (10): move charge toward the larger kv/Cd^3 ->",
      f"cell 1 {KV[0]/Cd(V_DECL)[0]**3:.5f} vs cell 2 {KV[1]/Cd(V_DECL)[1]**3:.5f} F^-2 V^-1,",
      f"d(a1+a2)/dX = {droop_grad(V_DECL):+.5f} F^-1 C^-1")

print(f"\n-- A.3  matched TOTAL CHARGE (q_tot = {QTOT:.6f} C), zero initial residual --")
print(f"{'preparation':20s}{'v1 (V)':>11s}{'v2 (V)':>11s}{'mean (mV)':>11s}{'H_C (mJ)':>11s}"
      f"{'moved (mC)':>12s}{'loss (mJ)':>11s}{'E (mJ)':>10s}{'cutoff':>8s}")
v_eq = state_fixed_charge(0.0, QTOT)
for dlt, lab in ((-0.00851, 'low-C cell high'), (0.0, 'equal voltage'),
                 (0.00851, 'high-C cell high')):
    v = state_fixed_charge(dlt, QTOT); d = dispatch(hold(v, 0.0)['vT'])
    moved = Q(v)[0] - Q(v_eq)[0]
    print(f"{lab:20s}{v[0]:11.6f}{v[1]:11.6f}{v.mean()*1e3:11.3f}"
          f"{(H(v[0],C0[0],KV[0])+H(v[1],C0[1],KV[1]))*1e3:11.3f}{moved*1e3:+12.3f}"
          f"{abs(moved)*0.020*(1/G_NOM)*1e3:11.3f}{d['E']*1e3:10.3f}{d['which']:>8s}")

print(f"\n-- A.4  matched PREPARED MEAN (mu = {V_DECL.mean()*1e3:.3f} mV) --")
for dlt, lab in ((-0.00851, 'low-C cell high'), (0.0, 'equal voltage'),
                 (0.00851, 'high-C cell high')):
    v = np.array([V_DECL.mean() - dlt/2, V_DECL.mean() + dlt/2])
    d = dispatch(hold(v, 0.0)['vT'])
    print(f"   {lab:20s} q_tot = {Q(v).sum():.6f} C   E = {d['E']*1e3:8.3f} mJ ({d['which']})")
print("   Holding the mean fixed moves total charge by up to "
      f"{(Q(np.array([V_DECL.mean()-0.00851/2, V_DECL.mean()+0.00851/2])).sum() - Q(np.array([V_DECL.mean()+0.00851/2, V_DECL.mean()-0.00851/2])).sum())*1e3:.3f} mC;"
      " the two framings are not interchangeable.")

print("\n-- the spread collapses once each residual current is sized --")
def best_guarded(v):
    ce = guard_ceiling(v)
    if ce is None: return None
    grid = np.linspace(0.0, ce, 60)
    return max(dispatch(hold(v, i)['vT'])['E'] for i in grid)
for dlt, lab in ((-0.00851, 'low-C cell high'), (0.0, 'equal voltage'),
                 (0.00851, 'high-C cell high')):
    print(f"   {lab:20s} best jointly guarded energy "
          f"{best_guarded(state_fixed_charge(dlt, QTOT))*1e3:8.3f} mJ")

print("\n-- Eq. (11): admissible transfer with leakage carried --")
def X_band(v_prep, eps=0.0, facs=((1.0, 1.0),), lk=0.0, T=T_HOLD):
    lo, hi = -np.inf, np.inf
    for s1, s2 in itertools.product((-1, 1), (-1, 1)):
        for f in facs:
            fa = np.asarray(f, float); c0, kv = C0*fa, KV*fa
            q0 = Q(np.array([v_prep[0]+s1*eps, v_prep[1]+s2*eps]), c0, kv)
            for L1, L2 in itertools.product((0.0, lk*T), (0.0, lk*T)):
                lo = max(lo, Q(GUARD[0], c0[0], kv[0]) - q0[0] + L1,
                             q0[1] - L2 - Q(GUARD[1], c0[1], kv[1]))
                hi = min(hi, Q(GUARD[1], c0[0], kv[0]) - q0[0] + L1,
                             q0[1] - L2 - Q(GUARD[0], c0[1], kv[1]))
    return lo, hi
b_nom = X_band(V_DECL)
b_tol = X_band(V_DECL, eps=1e-3, lk=LKMAX,
               facs=((0.95, 0.95), (0.95, 1.05), (1.05, 0.95), (1.05, 1.05)))
print(f"   zero leakage, nominal capacitance      : [{b_nom[0]*1e3:+.3f}, {b_nom[1]*1e3:+.3f}] mC")
print(f"   +/-1 mV, +/-5% C, 50 uA leakage        : [{b_tol[0]*1e3:+.3f}, {b_tol[1]*1e3:+.3f}] mC")
print(f"   leakage charge over the hold: {LKMAX*T_HOLD*1e3:.3f} mC per cell = "
      f"{LKMAX*T_HOLD/(0.95*Cd(1.985, C0[0], KV[0]))*1e3:.3f} mV on the weaker cell,")
print("   which exceeds the 0.09 mV common-mode shift that closes the nominal window.")
print(f"\n   reserve timing: 0.387 mJ / (0.10 A x 3.50 V) = {0.387e-3/(IL*3.50)*1e3:.3f} ms")


"""Section 7.1 and Appendix C - does the single branch carry the verdict?

Each cell becomes an immediate branch (1-f)*Cd(v) in parallel with a delayed branch
f*Cd(2 V) behind R_d, so the MEASURED capacitance is split, not augmented: the test
isolates redistribution instead of quietly adding capacity.
"""
def hold2(v0, ib0, Cdel, Rdel, fi=1.0, g=G_NOM, tau=TAU_NOM, T=T_HOLD, leak=(0.0, 0.0), u0=None):
    c0, kv = C0*fi, KV*fi
    lk = np.asarray(leak, float); u0 = np.array(v0, float) if u0 is None else np.asarray(u0, float)
    def f(t, y):
        v1, v2, w1, w2, ib = y
        j1, j2 = (v1-w1)/Rdel, (v2-w2)/Rdel
        return [( ib-lk[0]-j1)/Cd(v1, c0[0], kv[0]), (-ib-lk[1]-j2)/Cd(v2, c0[1], kv[1]),
                j1/Cdel[0], j2/Cdel[1], (g*(v2-v1)-ib)/tau]
    s = solve_ivp(f, (0, T), [v0[0], v0[1], u0[0], u0[1], ib0],
                  rtol=1e-10, atol=1e-12, dense_output=True, max_step=T/50)
    Y = s.sol(np.linspace(0, T, 1201))
    return dict(vT=Y[:2, -1].copy(), wT=Y[2:4, -1].copy())

def dispatch2(vT, wT, Cdel, Rdel, fi=1.0, r=(R_NOM, R_NOM), vcm=VCELL_MIN,
              Vpm=VPACK_MIN, Il=IL, tmax=30.0):
    """time-domain discharge with redistribution active during the pulse."""
    c0, kv = C0*fi, KV*fi; r = np.asarray(r, float)
    def f(t, y):
        v1, v2, w1, w2, _ = y
        j1, j2 = (v1-w1)/Rdel, (v2-w2)/Rdel
        return [(-Il-j1)/Cd(v1, c0[0], kv[0]), (-Il-j2)/Cd(v2, c0[1], kv[1]),
                j1/Cdel[0], j2/Cdel[1], (v1-Il*r[0]) + (v2-Il*r[1])]
    ev = []
    for i in (0, 1):
        e = (lambda i: (lambda t, y: y[i] - Il*r[i] - vcm))(i)
        e.terminal, e.direction = True, -1; ev.append(e)
    ep = lambda t, y: (y[0]-Il*r[0]) + (y[1]-Il*r[1]) - Vpm
    ep.terminal, ep.direction = True, -1; ev.append(ep)
    s = solve_ivp(f, (0, tmax), [vT[0], vT[1], wT[0], wT[1], 0.0], events=ev,
                  rtol=1e-11, atol=1e-13, max_step=0.05)
    hit = [k for k, te in enumerate(s.t_events) if len(te)]
    which = {0: 'cell1', 1: 'cell2', 2: 'pack'}[min(hit, key=lambda k: s.t_events[k][0])] if hit else 'none'
    return dict(E=s.y[4, -1]*Il, which=which, t=s.t[-1])

print(f"{'f':>6s}{'Rd (ohm)':>10s}{'tau_d (s)':>11s}{'cutoff switch (mA)':>20s}"
      f"{'+/-1 mV contrast (mJ)':>23s}{'E at 20 mA (mJ)':>18s}")
for f_, Rd in ((0.10, 15.0), (0.20, 5.0), (0.20, 30.0), (0.30, 60.0)):
    fi = 1.0 - f_
    Cdel = f_*Cd(np.array([2.0, 2.0]))
    which2 = lambda ib: dispatch2(*[hold2(V_DECL, ib, Cdel, Rd, fi)[k] for k in ('vT', 'wT')],
                                  Cdel, Rd, fi)['which']
    lo, hi, sw = 0.0, 0.040, None
    if which2(lo) != which2(hi):
        for _ in range(28):
            mid = 0.5*(lo+hi)
            if which2(mid) == which2(lo): lo = mid
            else: hi = mid
        sw = 0.5*(lo+hi)
    Es = {}
    for sgn in (-1, 1):
        h = hold2(V_DECL + sgn*1e-3, 0.020, Cdel, Rd, fi)
        Es[sgn] = dispatch2(h['vT'], h['wT'], Cdel, Rd, fi)['E']
    h0 = hold2(V_DECL, 0.020, Cdel, Rd, fi)
    E0 = dispatch2(h0['vT'], h0['wT'], Cdel, Rd, fi)['E']
    print(f"{f_:6.2f}{Rd:10.1f}{Cdel[0]*Rd:11.2f}"
          f"{('none' if sw is None else f'{sw*1e3:.2f}'):>20s}{(Es[1]-Es[-1])*1e3:23.2f}{E0*1e3:18.1f}")
hA, hB = hold(V_DECL+1e-3, 0.020), hold(V_DECL-1e-3, 0.020)
E20 = dispatch(hold(V_DECL, 0.020)['vT'])['E']
lo, hi = 0.0, 0.020
for _ in range(40):
    mid = 0.5*(lo+hi)
    if dispatch(hold(V_DECL, mid)['vT'])['which'] == 'cell1': lo = mid
    else: hi = mid
print(f"{'--':>6s}{'--':>10s}{'single':>11s}{0.5*(lo+hi)*1e3:20.2f}"
      f"{(dispatch(hA['vT'])['E']-dispatch(hB['vT'])['E'])*1e3:23.2f}{E20*1e3:18.1f}")
print("\nThe structural predictions survive; the absolute energy does not, falling by")
print("45 to 243 mJ.  A paired contrast of 5.7-7.7 mJ cannot settle an 850 mJ duty.")



# Vector artwork regenerated from the supplied notebook model.
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

output = Path(__file__).resolve().parent / 'figures'
output.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.labelsize': 9, 'legend.fontsize': 7.5})
blue, gray, rust = '#245b91', '#484b53', '#ad4635'
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.85), layout='constrained')
ax.plot(MUS*1e3, REJ['nominal']*1e3, '--', color=gray, label='Rejection bound, nominal C')
ax.plot(MUS*1e3, REJ['95%']*1e3, color=gray, label='Rejection bound, 95% C')
valid = np.isfinite(SUF)
ax.plot(MUS_S[valid]*1e3, SUF[valid]*1e3, color=blue, label='Sufficiency bound')
ax.fill_between(MUS_S[valid]*1e3, SUF[valid]*1e3,
                np.interp(MUS_S[valid], MUS, REJ['95%'])*1e3, color=blue, alpha=.13)
ax.axhline(850, color=rust, ls=':', label='850 mJ duty')
ax.plot(V_DECL.mean()*1e3, rejection_bound(V_DECL)[0]*1e3, 'o', ms=5, color=rust,
        label='Declared unequal preparation')
ax.set(xlabel='Prepared mean voltage (mV)', ylabel='Energy to cutoff (mJ)', ylim=(750, 955))
ax.set_title('(a) Rejection and sufficiency bounds', loc='left')
ax.legend(loc='upper left', frameon=False)
for ts, v1, v2 in TRAJ:
    bx.plot(ts, v1*1e3, color=blue, lw=.4, alpha=.13)
    bx.plot(ts, v2*1e3, color=blue, lw=.4, alpha=.13)
bx.axhspan(2014, 2016, color=blue, alpha=.10)
for y in (2012, 2018):
    bx.axhline(y, color=gray, ls='--', lw=1)
bx.set(xlabel='Standby time (s)', ylabel='Cell voltage (mV)', xlim=(0,3), ylim=(2011,2019))
bx.set_title('(b) Hold envelope and sampled cases', loc='left')
fig.savefig(output / 'bounds.pdf')
plt.close(fig)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.85), layout='constrained')
currents = np.linspace(0, .05, 75)
energy = np.array([dispatch(hold(V_DECL, i)['vT'])['E'] for i in currents])
ceiling = guard_ceiling(V_DECL)
floor = brentq(lambda i: dispatch(hold(V_DECL, i)['vT'])['E']-E_REQ, .02, .04)
ax.plot(currents*1e3, energy*1e3, color=blue)
ax.axhline(850, color=rust, ls=':')
ax.axvline(8.597, color=gray, ls='--', lw=1)
ax.axvspan(floor*1e3, ceiling*1e3, color=blue, alpha=.22)
ax.set(xlabel='Initial residual current (mA)', ylabel='Energy to first cutoff (mJ)')
ax.set_title('(a) Nominal operating window', loc='left')
shifts = np.linspace(-1.25, 1.25, 25)
matched = np.array([dispatch(hold(V_DECL+d*1e-3,.020)['vT'])['E'] for d in shifts])
guarded = np.array([dispatch(hold(V_DECL+d*1e-3, guard_ceiling(V_DECL+d*1e-3))['vT'])['E'] for d in shifts])
bx.plot(shifts, (matched-E_REQ)*1e3, color=blue, label='20 mA residual')
bx.plot(shifts, (guarded-E_REQ)*1e3, color=gray, ls='--', label='At guard ceiling')
bx.axhline(0, color=rust, ls=':')
bx.set(xlabel='Common prepared-voltage shift (mV)', ylabel='Energy reserve (mJ)')
bx.set_title('(b) Paired preparation contrast', loc='left')
bx.legend(frameon=False)
fig.savefig(output / 'nominal.pdf')
plt.close(fig)
print(f'Nominal energy floor and guard ceiling: {floor*1e3:.3f}, {ceiling*1e3:.3f} mA')

# Direct-discharge comparison at the same nominal series capacitance.
for label, cap, c0, kv in (
    ('matched pair', np.ones(2), np.full(2, 1/1.24), np.full(2, .12/1.24)),
    ('unequal pair', Cd(np.full(2, 2.0)), C0, KV),
):
    inv_sum = np.sum(1/cap)
    pack_start = V_DECL.sum()-2*IL*R_NOM
    q = min((pack_start-VPACK_MIN)/inv_sum,
            np.min(cap*(V_DECL-VCELL_MIN-IL*R_NOM)))
    const_energy = pack_start*q-.5*inv_sum*q*q
    nonlinear = dispatch(V_DECL, c0=c0, kv=kv)
    print(f'{label}: {const_energy*1e3:.2f} mJ constant-C, '
          f'{nonlinear["E"]*1e3:.2f} mJ nonlinear ({nonlinear["which"]})')
