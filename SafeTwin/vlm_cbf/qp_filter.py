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

Internal constraints (h_input: api, vlm_cbf/api.py) act on the velocity v_k = s a_k * control_hz. One action sets the
velocity directly, so they need no CBF decay and hold at every step:
    speed limit:            |v_k| <= cap_k   (cap_k: the limit that applies around xbar_k, xbar_{k+1}; no slack, a = 0 meets it)
    the VLM's own f(x, v):  f(xbar_k, v_k) >= -zeta_k, linearized in v_k around the unchanged velocity

Tilt limit (subtask_api.limit_tilt, limit_tilt() below): changes the rotation part a_k[3:6], step by step. With
e = world up, R the EEF orientation and R0 the one at the start of the episode, v = R R0' e is the start's up
direction as the gripper carries it; the tilt is the angle between v and e (turning about the vertical changes
nothing). Each step k is a small problem: the rotation w closest to pi05's with v_{k+1} = Rot(r w) v_k inside the
cone of half angle cap_{k+1} around e, cap_k = max + (1 - gamma)^k * max(0, tilt now - max) (a CBF on the angle: an
EEF already tilted further comes back at the same rate as h above). v_{k+1} is linearized in w (v + d x v),
TILT_PASSES times around the last solution, and v_{k+1} itself is then computed exactly. A whole chunk linearized at
once is not used: pi05 can turn by up to 0.8 rad per step, and the error of the linearization over the sum of five
steps let the QP tilt the gripper far past the limit (outputs/vlm_cbf_tests/tilt_check.py).
"""
import cvxpy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from vlm_cbf import barrier

TILT_PASSES = 3
TILT_SLACK_WEIGHT = 1000.0


def nominal(actions, x0, rot0, cfg):
    """EEF positions (n+1, 3) and orientations (n+1, 3, 3) the unchanged actions reach (k = 0: now)."""
    actions = np.asarray(actions, dtype=float)
    xbar = x0 + np.asarray(cfg["meters_per_action"]) * np.vstack([np.zeros(3), np.cumsum(actions[:, :3], axis=0)])
    rbar = [np.asarray(rot0, dtype=float)]
    for a in actions:
        turn = Rotation.from_rotvec(np.asarray(cfg["radians_per_action"]) * a[3:6]).as_matrix() if "radians_per_action" in cfg else np.eye(3)
        rbar.append(turn @ rbar[-1])
    return xbar, np.array(rbar)


def filter_chunk(actions, x0, h, cfg, speed_cap=None, own_internal=None):
    """actions (n, 7), x0 (3,) current EEF position, h(x, k) -> (m,) at step k. Optional: speed_cap(x, k) -> m/s
    (inf if none), own_internal(x, v) -> (p,). Returns (filtered actions (n, 7), info dict)."""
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
    cbf = []  # cbf[k]: the m values of h at step k
    for k in range(n):
        h_next = hbar[k + 1] + grad[k + 1] @ dx[k]
        h_now = hbar[k] + grad[k] @ dx[k - 1] if k > 0 else hbar[0]
        cbf.append(h_next >= (1 - gamma) * h_now - xi[k])
    cost = cp.sum_squares(u - nominal_u) + cfg["slack_weight"] * cp.sum(xi)

    hz, caps, speed, own = cfg["control_hz"], [], [], []
    if speed_cap is not None:
        at = [speed_cap(x, k) for k, x in enumerate(xbar)]
        caps = [(k, min(at[k], at[k + 1])) for k in range(n) if min(at[k], at[k + 1]) < np.inf]
        speed = [cp.norm(cp.multiply(s, u[k])) * hz <= cap for k, cap in caps]
    vbar = s * nominal_u * hz
    if own_internal is not None and len(own_internal(x0, vbar[0])):
        for k in range(n):
            f = lambda v: own_internal(xbar[k], v)
            zeta = cp.Variable(len(f(vbar[k])), nonneg=True)
            own.append(f(vbar[k]) + barrier.gradient(f, vbar[k], cfg["grad_eps"]) @ (cp.multiply(s * hz, u[k] - nominal_u[k])) >= -zeta)
            cost += cfg["slack_weight"] * cp.sum(zeta)

    problem = cp.Problem(cp.Minimize(cost), [u >= -1, u <= 1] + cbf + speed + own)
    problem.solve(solver=cp.CLARABEL if caps else cp.OSQP)  # the speed limit is a cone constraint, not in OSQP

    out = actions.copy()
    out[:, :3] = u.value
    info = {"h_now": hbar[0].tolist(), "h_nominal_min": float(hbar.min()), "slack_max": float(xi.value.max()),
            "change_max": float(np.abs(u.value - nominal_u).max()), "status": problem.status,
            "speed_cap": min((cap for _, cap in caps), default=None), **binding(cbf, caps, speed, own)}
    return out, info


DUAL_TOL = 1e-4


def binding(cbf, caps, speed, own):
    """The constraints that held the actions back: dual value > DUAL_TOL at the solution (cost per unit of the
    constraint, so the larger the dual, the more that constraint changed pi05's actions; slack_weight = violated).
    bind_h: [step k, column j of h, dual], bind_speed: [step k, dual], bind_own: [step k, index i, dual]."""
    tight = lambda c: [(i, float(d)) for i, d in enumerate(np.atleast_1d(c.dual_value)) if d > DUAL_TOL]
    return {"bind_h": [[k, i, round(d, 4)] for k, c in enumerate(cbf) for i, d in tight(c)],
            "bind_speed": [[k, round(d, 4)] for (k, _), c in zip(caps, speed) for _, d in tight(c)],
            "bind_own": [[k, i, round(d, 4)] for k, c in enumerate(own) for i, d in tight(c)]}


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def limit_tilt(rot_actions, rot0, ref, max_deg, cfg):
    """rot_actions (n, 3) pi05's rotation actions, rot0 (3, 3) the EEF orientation now, ref (3, 3) at the start of
    the episode. Returns (rotation actions (n, 3) that keep the tilt, info dict)."""
    r, gamma, up = np.asarray(cfg["radians_per_action"]), cfg["gamma"], np.array([0.0, 0.0, 1.0])
    v = rot0 @ ref.T @ up
    tilt_deg = lambda v: float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))
    now, out, slack = tilt_deg(v), [], 0.0
    for k, wbar in enumerate(np.asarray(rot_actions, dtype=float)):
        cap = np.cos(np.radians(max_deg + (1 - gamma) ** (k + 1) * max(now - max_deg, 0)))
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
