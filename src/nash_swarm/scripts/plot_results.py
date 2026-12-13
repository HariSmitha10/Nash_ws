"""usage: python3 plot_results.py nash_log.csv [--gif]"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nash_swarm import core

d = np.genfromtxt(sys.argv[1], delimiter=',', names=True)
n = int(d['i'].max()) + 1
R = [d[d['i'] == i] for i in range(n)]
col = ['tab:blue', 'tab:orange', 'tab:green']

fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
for i, r in enumerate(R):
    ax[0].plot(r['tx'], r['ty'], col[i], label=f'robot {i} truth')
    ax[0].plot(r['ex'], r['ey'], col[i], ls='--', lw=1, label=f'robot {i} EKF')
    ax[0].plot(r['dx'], r['dy'], col[i], ls=':', lw=1, alpha=.7)
ax[0].plot(*core.LANDMARKS.T, 'k^', label='landmarks')
ax[0].set_aspect('equal'); ax[0].set_title('Trajectories (dotted = odometry only)'); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
t = R[0]['t']
m = min(len(r) for r in R)
e_ekf = np.mean([np.hypot(r['tx'][:m] - r['ex'][:m], r['ty'][:m] - r['ey'][:m]) for r in R], axis=0)
e_dr = np.mean([np.hypot(r['tx'][:m] - r['dx'][:m], r['ty'][:m] - r['dy'][:m]) for r in R], axis=0)
t = t[:m]
ax[1].plot(t, e_dr, 'r', label=f'odometry only (final {e_dr[-1]:.2f} m)')
ax[1].plot(t, e_ekf, 'g', label=f'EKF (mean {e_ekf[t > 10].mean():.3f} m after 10 s)')
ax[1].set_title('Mean position error'); ax[1].set_xlabel('t [s]'); ax[1].set_ylabel('m'); ax[1].legend(); ax[1].grid(alpha=.3)
for i, r in enumerate(R):
    ax[2].step(r['t'], r['slot'] + 0.07 * i, col[i], where='post', label=f'robot {i}')
sw = sum(int((np.diff(r['slot']) != 0).sum()) for r in R)
ax[2].set_title(f'Nash allocation: slot chosen ({sw} reallocations)'); ax[2].set_xlabel('t [s]'); ax[2].set_yticks([0, 1, 2, 3]); ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig('results.png', dpi=130); print('saved results.png')

if '--gif' in sys.argv:
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, a = plt.subplots(figsize=(6, 6))
    a.plot(*core.LANDMARKS.T, 'k^'); a.set_xlim(-5.5, 5.5); a.set_ylim(-6.5, 6.5); a.set_aspect('equal'); a.grid(alpha=.3)
    tru = [a.plot([], [], 'o', c=col[i], ms=9)[0] for i in range(n)]
    est = [a.plot([], [], 'x', c=col[i], ms=8)[0] for i in range(n)]
    trl = [a.plot([], [], '-', c=col[i], lw=1)[0] for i in range(n)]
    gl = [a.plot([], [], 's', mfc='none', c=col[i], ms=12)[0] for i in range(n)]
    ttl = a.set_title('')
    idx = range(0, m, 3)
    def f(k):
        for i, r in enumerate(R):
            tru[i].set_data([r['tx'][k]], [r['ty'][k]]); est[i].set_data([r['ex'][k]], [r['ey'][k]])
            trl[i].set_data(r['tx'][:k], r['ty'][:k]); gl[i].set_data([r['gx'][k]], [r['gy'][k]])
        ttl.set_text(f'o truth   x EKF   square = Nash-assigned slot   t={R[0]["t"][k]:.0f}s')
        return tru + est + trl + gl
    FuncAnimation(fig, f, frames=idx).save('demo.gif', writer=PillowWriter(fps=15)); print('saved demo.gif')
