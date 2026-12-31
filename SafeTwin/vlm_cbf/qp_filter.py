"""Chunk-level CBF-QP: minimally change the position part of the next actions so the EEF stays in h >= 0.

State x = EEF position (world frame). Model, per axis: x_{k+1} = x_k + s * a_k[:3], s = meters_per_action
(fitted on real pi05 rollouts, tests/estimate_action_scale.py). Rotation and gripper are passed unchanged.
nominal() also gives the EEF orientation the chunk reaches, R_{k+1} = Rot(r * a_k[3:6]) R_k in the world frame, with
r = radians_per_action (tests/estimate_rotation_scale.py; only needed for the whole body).
h(x, k) may depend on the step k (the whole body: where the IK of step k puts the links).

Discrete CBF over the chunk with slack xi >= 0 (as in LIBERO-Safety, Appendix D, Eq. A.3):
    h(x_{k+1}) >= (1 - gamma) h(x_k) - xi_k,   k = 0 .. n-1
h is linearized once around the positions the unchanged actions would reach (xbar):
    h(x_k) ~ h(xbar_k) + grad h(xbar_k) (x_k - xbar_k),   x_k - xbar_k = s * sum_{j<k} (a_j - abar_j)
QP:  min  sum_k ||a_k - abar_k||^2 + w * sum xi   s.t. the constraints above and -1 <= a <= 1.
The linear slack cost keeps xi = 0 whenever the constraints can be met.

A constraint can apply to only some actions of the chunk (subtask_api.py: the subtask changes between two actions):
h_on[k, j] / speed_on[k] / tilt on[k] false leaves out that constraint's row of step k.

Internal constraints (h_input: api, vlm_cbf/api.py) act on the velocity v_k = s a_k * control_hz. One action sets the
velocity directly, so they need no CBF decay and hold at every step:
    speed limit:            |v_k| <= cap_k   (cap_k: the limit that applies around xbar_k, xbar_{k+1}; no slack, a = 0 meets it)
    the VLM's own f(x, v):  f(xbar_k, v_k) >= -zeta_k, linearized in v_k around the unchanged velocity
With cfg speed_gamma the speed limit is a CBF on the velocity instead (12/14, user): h(v) = cap - |v|,
    |v_k| <= speed_gamma cap_k + (1 - speed_gamma) |v_{k-1}|,   v_{-1} from prev_action (the last action sent),
so the speed can only grow by a share of what is left below the cap (an acceleration limit). For k > 0, |v_{k-1}| is a
variable too and the constraint is not convex: |v_{k-1}| is replaced by its linear lower bound along the unchanged
velocity, which only makes it stricter.

The VLM's own methods h (custom.py, solve_with_custom() below): the same CBF. Their h can be anything, so it is linearized
up to CUSTOM_PASSES times.

Tilt limit (subtask_api.limit_tilt, limit_tilt() below): changes the rotation part a_k[3:6], step by step. With
e = world up, R the EEF orientation and R0 the one at the start of the episode, v = R R0' e is the start's up
direction as the gripper carries it; the tilt is the angle between v and e (turning about the vertical changes
nothing). Each step k is a small problem: the rotation w closest to pi05's with v_{k+1} = Rot(r w) v_k inside the
cone of half angle cap_{k+1} around e, cap_k = max + (1 - gamma)^k * max(0, tilt now - max) (a CBF on the angle: an
EEF already tilted further comes back at the same rate as h above). v_{k+1} is linearized in w (v + d x v),
TILT_PASSES times around the last solution, and v_{k+1} itself is then computed exactly. A whole chunk linearized at
once is not used: pi05 can turn by up to 0.8 rad per step, and the error of the linearization over the sum of five
steps let the QP tilt the gripper far past the limit (outputs/vlm_cbf_tests/tilt_check.py).
With cfg tilt_gamma the cone comes from a CBF instead (12/14, user): h = cos(tilt) - cos(max), h_{k+1} >= (1 - tilt_gamma) h_k
with h_k the tilt step k starts from, i.e. cos(half angle of the cone) = cos(max) + (1 - tilt_gamma) h_k.
"""
import cvxpy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from vlm_cbf import barrier

TILT_PASSES = 3
TILT_SLACK_WEIGHT = 1000.0
CUSTOM_PASSES = 15
CUSTOM_ROWS = 20  # of a method that returns an array (e.g. one value per robot point), the lowest values are used


def nominal(actions, x0, rot0, cfg):
    """EEF positions (n+1, 3) and orientations (n+1, 3, 3) the unchanged actions reach (k = 0: now)."""
    actions = np.asarray(actions, dtype=float)
    xbar = x0 + np.asarray(cfg["meters_per_action"]) * np.vstack([np.zeros(3), np.cumsum(actions[:, :3], axis=0)])
    rbar = [np.asarray(rot0, dtype=float)]
    for a in actions:
        turn = Rotation.from_rotvec(np.asarray(cfg["radians_per_action"]) * a[3:6]).as_matrix() if "radians_per_action" in cfg else np.eye(3)
        rbar.append(turn @ rbar[-1])
    return xbar, np.array(rbar)


def filter_chunk(actions, x0, h, cfg, speed_cap=None, own_internal=None, prev_action=None, h_on=None, speed_on=None,
                 custom=(), speed_max=None):
    """actions (n, 7), x0 (3,) current EEF position, h(x, k) -> (m,) at step k. Optional: speed_cap(x, k) -> m/s
    (inf if none), own_internal(x, v) -> (p,), prev_action (>= 3,) the last action sent (cfg speed_gamma; none: at rest),
    h_on (n, m) and speed_on (n,) bool: the actions each value of h and the speed limit apply to (none: all),
    custom [(name, custom.Method, on (n,) bool)] the VLM's own methods, speed_max (n,) the highest speed of every action
    (m/s, inf: none) instead of speed_cap.
    Returns (filtered actions (n, 7), info dict)."""
    actions = np.asarray(actions, dtype=float)
    s, gamma = np.asarray(cfg["meters_per_action"]), cfg["gamma"]
    nominal_u = actions[:, :3]
    n = len(actions)

    xbar = nominal(actions, x0, np.eye(3), cfg)[0]                                                   # (n+1, 3)
    hbar = np.array([h(x, k) for k, x in enumerate(xbar)])                                           # (n+1, m)
    grad = np.array([barrier.gradient(lambda y, k=k: h(y, k), x, cfg["grad_eps"]) for k, x in enumerate(xbar)])  # (n+1, m, 3)

    u = cp.Variable((n, 3))
    xi = cp.Variable((n, hbar.shape[1]), nonneg=True)
    dx = cp.multiply(np.tile(s, (n, 1)), cp.cumsum(u - nominal_u, axis=0))       # dx[k] = x_{k+1} - xbar_{k+1}
    cbf = []  # (step k, the columns j of h that apply to action k, their constraint)
    for k in range(n):
        j = np.arange(hbar.shape[1]) if h_on is None else np.flatnonzero(h_on[k])
        if not len(j):
            continue
        h_next = hbar[k + 1, j] + grad[k + 1, j] @ dx[k]
        h_now = hbar[k, j] + grad[k, j] @ dx[k - 1] if k > 0 else hbar[0, j]
        cbf.append((k, j, h_next >= (1 - gamma) * h_now - xi[k][j]))
    cost = cp.sum_squares(u - nominal_u) + cfg["slack_weight"] * cp.sum(xi)

    hz, caps, speed, own = cfg["control_hz"], [], [], []
    vbar = s * nominal_u * hz
    if speed_cap is not None:
        at = [speed_cap(x, k) for k, x in enumerate(xbar)]
        caps = [(k, min(at[k], at[k + 1])) for k in range(n)
                if min(at[k], at[k + 1]) < np.inf and (speed_on is None or speed_on[k])]
        g = cfg.get("speed_gamma")
        if g is None:
            speed = [cp.norm(cp.multiply(s, u[k])) * hz <= cap for k, cap in caps]
        else:  # CBF on h(v) = cap - |v| (docstring)
            def speed_before(k):  # |v_{k-1}|, or its linear lower bound along the unchanged velocity
                if k == 0:
                    return 0.0 if prev_action is None else float(np.linalg.norm(s * np.asarray(prev_action)[:3]) * hz)
                d = np.linalg.norm(vbar[k - 1])
                return 0.0 if d < 1e-9 else vbar[k - 1] / d @ cp.multiply(s * hz, u[k - 1])
            speed = [cp.norm(cp.multiply(s, u[k])) * hz <= g * cap + (1 - g) * speed_before(k) for k, cap in caps]
    if speed_max is not None:  # at least 0.1 mm/s: the solver needs room inside the cone
        caps = [(k, max(cap, 1e-4)) for k, cap in enumerate(speed_max) if cap < np.inf]
        speed = [cp.norm(cp.multiply(s, u[k])) * hz <= cap for k, cap in caps]
    if own_internal is not None and len(own_internal(x0, vbar[0])):
        for k in range(n):
            f = lambda v: own_internal(xbar[k], v)
            zeta = cp.Variable(len(f(vbar[k])), nonneg=True)
            own.append(f(vbar[k]) + barrier.gradient(f, vbar[k], cfg["grad_eps"]) @ (cp.multiply(s * hz, u[k] - nominal_u[k])) >= -zeta)
            cost += cfg["slack_weight"] * cp.sum(zeta)

    constraints, out, more = [u >= -1, u <= 1] + [c for _, _, c in cbf] + speed + own, actions.copy(), {}
    if custom:
        problem, out[:, :3], more = solve_with_custom(u, cost, constraints, nominal_u, x0, custom, cfg)
    else:
        problem = cp.Problem(cp.Minimize(cost), constraints)
        try:
            problem.solve(solver=cp.CLARABEL if caps else cp.OSQP)  # the speed limit is a cone constraint, not in OSQP
        except cp.error.SolverError:  # OSQP gives up on about 15% of its chunks, which then went out unfiltered
            problem.solve(solver=cp.CLARABEL)
        out[:, :3] = u.value

    info = {"h_now": hbar[0].tolist(), "h_nominal_min": float(hbar.min()), "slack_max": float(xi.value.max()),
            "change_max": float(np.abs(out[:, :3] - nominal_u).max()), "status": problem.status,
            "speed_cap": min((cap for _, cap in caps), default=None), **binding(cbf, caps, speed, own), **more}
    return out, info


def solve_with_custom(u, cost, constraints, nominal_u, x0, custom, cfg):
    """Solves the QP of filter_chunk (variable u, cost, constraints) with the VLM's own methods added.
    Each pass linearizes them around the actions found so far and solves within radius of those; the result is kept only
    if it is better with the real h, otherwise the radius shrinks (trust region, as in TrajOpt).
    A method that fails is left out of this chunk. Returns (problem, position actions (n, 3), info dict)."""
    s, keep = np.asarray(cfg["meters_per_action"]), 1 - cfg["gamma"]
    now, best, radius = np.clip(nominal_u, -1, 1), np.inf, 2.0
    custom, linear, errors = {name: (method, np.flatnonzero(on)) for name, method, on in custom}, {}, {}
    positions = lambda a: x0 + s * np.vstack([np.zeros(3), np.cumsum(a, axis=0)])
    lowest = lambda h, k: np.argsort(h[k + 1] - keep * h[k])[:CUSTOM_ROWS]  # the values closest to breaking the CBF

    def attempt(f):
        """{name: f(method)}; a method that fails is dropped."""
        out = {}
        for name, (method, _) in list(custom.items()):
            try:
                out[name] = f(method)
            except Exception as e:
                errors[name] = repr(e)
                del custom[name]
        return out

    def slack(h):
        """Per method, the slack its real values h need."""
        return {name: sum(np.maximum(keep * v[k] - v[k + 1], 0)[lowest(v, k)].sum() for k in custom[name][1]) for name, v in h.items()}

    for _ in range(CUSTOM_PASSES):
        if not linear:
            linear = attempt(lambda m: m.linearize(positions(now)))
        du = u - now
        change = [np.zeros(3)] + [cp.multiply(s, cp.sum(du[:k], axis=0)) for k in range(1, len(now) + 1)]  # of position k
        rows = []  # (step k, method, constraint, slack)
        for name, (h, grad) in linear.items():
            for k in custom[name][1]:
                j = lowest(h, k)
                xi = cp.Variable(len(j), nonneg=True)
                h_next, h_now = (h[i, j] + grad[i, j] @ change[i] for i in (k + 1, k))
                rows.append((int(k), name, h_next >= keep * h_now - xi, xi))
        problem = cp.Problem(cp.Minimize(cost + cfg["slack_weight"] * sum(cp.sum(xi) for *_, xi in rows)), constraints
                             + [cp.abs(du) <= radius] + [c for _, _, c, _ in rows])
        problem.solve(solver=cp.CLARABEL)
        new = u.value
        step, count = np.abs(new - now).max(), len(custom)
        h = attempt(lambda m: m.values(positions(new)))
        total = cost.value + cfg["slack_weight"] * sum(slack(h).values())
        if total < best - 1e-3 or len(custom) < count:
            now, best, linear = new, total, {}
            info = {name: {"h_now": float(v[0].min()), "h_min": float(v[1:].min()), "slack": float(slack(h)[name])} for name, v in h.items()}
        else:
            radius = step / 3
        if step < 0.01:
            break
    changed = np.abs(now - nominal_u) > 1e-4  # else pi05's action as it is
    return problem, np.where(changed, now, nominal_u), {
        "custom": info, "custom_errors": errors,
        "bind_custom": sorted({(k, name) for k, name, c, _ in rows if np.max(c.dual_value) > DUAL_TOL})}


DUAL_TOL = 1e-4


def binding(cbf, caps, speed, own):
    """The constraints that held the actions back: dual value > DUAL_TOL at the solution (cost per unit of the
    constraint, so the larger the dual, the more that constraint changed pi05's actions; slack_weight = violated).
    bind_h: [step k, column j of h, dual], bind_speed: [step k, dual], bind_own: [step k, index i, dual]."""
    tight = lambda c: [(i, float(d)) for i, d in enumerate(np.atleast_1d(c.dual_value)) if d > DUAL_TOL]
    return {"bind_h": [[k, int(j[i]), round(d, 4)] for k, j, c in cbf for i, d in tight(c)],
            "bind_speed": [[k, round(d, 4)] for (k, _), c in zip(caps, speed) for _, d in tight(c)],
            "bind_own": [[k, i, round(d, 4)] for k, c in enumerate(own) for i, d in tight(c)]}


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def limit_tilt(rot_actions, rot0, ref, max_deg, cfg, on=None):
    """rot_actions (n, 3) pi05's rotation actions, rot0 (3, 3) the EEF orientation now, ref (3, 3) at the start of
    the episode, on (n,) bool: the actions the limit applies to (none: all).
    Returns (rotation actions (n, 3) that keep the tilt, info dict)."""
    r, gamma, up = np.asarray(cfg["radians_per_action"]), cfg["gamma"], np.array([0.0, 0.0, 1.0])
    v = rot0 @ ref.T @ up
    tilt_deg = lambda v: float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))
    now, out, slack = tilt_deg(v), [], 0.0
    over = max(now - max_deg, 0)  # how far past the limit the cone still reaches
    tilt_gamma, c = cfg.get("tilt_gamma"), np.cos(np.radians(max_deg))
    for k, wbar in enumerate(np.asarray(rot_actions, dtype=float)):
        if on is not None and not on[k]:
            out.append(wbar)
            v = Rotation.from_rotvec(r * wbar).as_matrix() @ v
            over = max(tilt_deg(v) - max_deg, 0)
            continue
        over *= 1 - gamma
        if tilt_gamma is None:
            cap = np.cos(np.radians(max_deg + over))
        else:  # CBF on h = cos(tilt) - cos(max): cos(tilt_{k+1}) >= c + (1 - tilt_gamma) h_k (docstring)
            cap = c + (1 - tilt_gamma) * (v[2] / np.linalg.norm(v) - c)
        lin = wbar
        for _ in range(TILT_PASSES):
            v_lin = Rotation.from_rotvec(r * lin).as_matrix() @ v
            if lin is wbar and v_lin[2] >= cap:
                break  # pi05's own rotation keeps the tilt
            w, xi = cp.Variable(3), cp.Variable(nonneg=True)
            v_w = v_lin - skew(v_lin) @ cp.multiply(r, w - lin)  # v rotated by the extra r (w - lin): v + d x v
            cp.Problem(cp.Minimize(cp.sum_squares(w - wbar) + TILT_SLACK_WEIGHT * xi),
                       [w >= -1, w <= 1, cap * cp.norm(v_w) <= v_w[2] + xi]).solve(solver=cp.CLARABEL)
            lin, slack = w.value, max(slack, float(xi.value))
        out.append(lin)
        v = Rotation.from_rotvec(r * lin).as_matrix() @ v
    out = np.array(out)
    return out, {"tilt_now": round(now, 2), "tilt_end": round(tilt_deg(v), 2), "tilt_slack_max": slack,
                 "tilt_change_max": float(np.abs(out - rot_actions).max())}
