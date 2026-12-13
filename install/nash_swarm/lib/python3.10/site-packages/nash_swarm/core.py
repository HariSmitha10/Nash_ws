"""Pure-numpy core: EKF, unicycle model, formation, Nash (congestion-game) allocation. No ROS here."""
import numpy as np

N = 3
LANDMARKS = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5], [0, 6], [0, -6]], float)
MAX_RANGE = 7.5
SIGMA_V, SIGMA_W, BIAS_W = 0.02, 0.03, 0.01      # wheel-odometry noise (+ gyro-like bias on w)
SIGMA_R, SIGMA_B = 0.10, 0.03                    # landmark range [m] / bearing [rad] noise
INIT_POSES = np.array([[-3.5, -1.0, 0.0], [-3.5, 0.0, 0.0], [-3.5, 1.0, 0.0]])
INIT_ERR = np.array([0.3, -0.2, 0.15])           # initial estimate error (EKF must converge)
ERR_SCALE = np.array([1.0, -1.0, 0.5])
V_MAX, W_MAX = 0.2, 1.5
SHAPES = [np.array([[1.2, 0.0], [0.0, 1.0], [-1.2, 0.0], [0.0, -1.0]]),   # diamond (4 slots, 3 robots)
          np.array([[0.0, 1.5], [0.0, 0.5], [0.0, -0.5], [0.0, -1.5]])]  # line abreast
SHAPE_PERIOD = 30.0   # s, formation switches shape -> robots must re-play the game
WAYPOINTS = np.array([[0, 0], [3, 0], [3, 3], [-1, 3]], float)          # formation centre loop
FORM_SPEED = 0.10
LAMBDA = 1.5      # congestion penalty in the game
MARGIN = 0.05     # epsilon of the epsilon-Nash (anti-chattering)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def unicycle_step(x, v, w, dt):
    return np.array([x[0] + v * dt * np.cos(x[2]), x[1] + v * dt * np.sin(x[2]), wrap(x[2] + w * dt)])


class EKF:
    """State [x, y, theta]. Predict with (v, w) from odometry, update with range-bearing to known landmarks."""

    def __init__(self, x0, P0=None):
        self.x = np.array(x0, float)
        self.P = np.diag([0.5, 0.5, 0.3]) if P0 is None else P0
        self.M = np.diag([SIGMA_V ** 2, SIGMA_W ** 2])
        self.R = np.diag([SIGMA_R ** 2, SIGMA_B ** 2])

    def predict(self, v, w, dt):
        th = self.x[2]
        F = np.array([[1, 0, -v * dt * np.sin(th)], [0, 1, v * dt * np.cos(th)], [0, 0, 1]])
        G = np.array([[dt * np.cos(th), 0], [dt * np.sin(th), 0], [0, dt]])
        self.x = unicycle_step(self.x, v, w, dt)
        self.P = F @ self.P @ F.T + G @ self.M @ G.T + np.diag([1e-5, 1e-5, 1e-5])

    def update(self, lm, r, b):
        dx, dy = lm[0] - self.x[0], lm[1] - self.x[1]
        q = dx * dx + dy * dy
        rho = np.sqrt(q)
        H = np.array([[-dx / rho, -dy / rho, 0.0], [dy / q, -dx / q, -1.0]])
        innov = np.array([r - rho, wrap(b - (np.arctan2(dy, dx) - self.x[2]))])
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = wrap(self.x[2])
        A = np.eye(3) - K @ H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T      # Joseph form


# ---------------- formation ----------------
_SEG = np.diff(np.vstack([WAYPOINTS, WAYPOINTS[:1]]), axis=0)
_LEN = np.linalg.norm(_SEG, axis=1)
_CUM = np.concatenate([[0.0], np.cumsum(_LEN)])


def path_point(s):
    s = s % _CUM[-1]
    k = min(int(np.searchsorted(_CUM, s, side='right')) - 1, len(_LEN) - 1)
    return WAYPOINTS[k] + _SEG[k] * ((s - _CUM[k]) / _LEN[k])


def formation_slots(t):
    s = FORM_SPEED * t
    c = path_point(s)
    d = path_point(s + 0.75) - path_point(s - 0.75)
    th = np.arctan2(d[1], d[0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    offs = SHAPES[int(t // SHAPE_PERIOD) % len(SHAPES)]
    return c + offs @ R.T


# ---------------- game ----------------
def allocate(pos, slots, prev=None, lam=LAMBDA, margin=MARGIN, iters=50):
    """Congestion game: robot i picks slot a, cost_i = ||pos_i - slot_a|| + lam * (#other robots on a).
    Exact potential game (Rosenthal) -> best-response dynamics converge to a pure (epsilon-)Nash equilibrium."""
    D = np.linalg.norm(pos[:, None, :] - slots[None, :, :], axis=2)
    n, m = D.shape
    a = np.argmin(D, axis=1) if prev is None else np.array(prev).copy()
    for _ in range(iters):
        changed = False
        for i in range(n):
            cnt = np.bincount(a, minlength=m)
            cnt[a[i]] -= 1
            cost = D[i] + lam * cnt
            b = int(np.argmin(cost))
            if cost[b] < cost[a[i]] - margin:
                a[i] = b
                changed = True
        if not changed:
            break
    return a


# ---------------- controller ----------------
def go_to(pose, goal, kv=1.0, kw=2.0, stop=0.05):
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    d = np.hypot(dx, dy)
    if d < stop:
        return 0.0, 0.0
    ang = wrap(np.arctan2(dy, dx) - pose[2])
    w = float(np.clip(kw * ang, -W_MAX, W_MAX))
    v = float(np.clip(kv * d, 0.0, V_MAX) * max(0.0, np.cos(ang)))
    return v, w
