"""No-ROS fallback: runs the same EKF + game + controller in plain Python and writes nash_log.csv."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nash_swarm import core
from nash_swarm.core import EKF, wrap


def main(T=120.0, out='nash_log.csv', seed=1):
    rng = np.random.default_rng(seed)
    dt, n = 0.05, core.N
    truth = [p.copy() for p in core.INIT_POSES]
    ekf = [EKF(truth[i] + core.INIT_ERR * core.ERR_SCALE[i]) for i in range(n)]
    dr = [e.x.copy() for e in ekf]
    alloc, goals = None, [None] * n
    rows = []
    for k in range(int(T / dt)):
        t = k * dt
        if k % 10 == 0:                                   # game @ 2 Hz on EKF estimates
            slots = core.formation_slots(t)
            alloc = core.allocate(np.array([e.x[:2] for e in ekf]), slots, alloc)
            goals = [slots[a] for a in alloc]
        for i in range(n):
            v, w = core.go_to(ekf[i].x, goals[i])
            truth[i] = core.unicycle_step(truth[i], v, w, dt)
            vm = v + rng.normal(0, core.SIGMA_V)
            wm = w + core.BIAS_W + rng.normal(0, core.SIGMA_W)
            ekf[i].predict(vm, wm, dt)
            dr[i] = core.unicycle_step(dr[i], vm, wm, dt)
            if k % 4 == 0:                                # landmarks @ 5 Hz
                for j, lm in enumerate(core.LANDMARKS):
                    d = lm - truth[i][:2]
                    r = np.hypot(*d)
                    if r < core.MAX_RANGE:
                        b = wrap(np.arctan2(d[1], d[0]) - truth[i][2] + rng.normal(0, core.SIGMA_B))
                        ekf[i].update(lm, r + rng.normal(0, core.SIGMA_R), b)
            if k % 2 == 0:
                P = ekf[i].P
                rows.append([t, i, truth[i][0], truth[i][1], ekf[i].x[0], ekf[i].x[1], dr[i][0], dr[i][1],
                             np.sqrt(P[0, 0] + P[1, 1]), goals[i][0], goals[i][1], alloc[i]])
    np.savetxt(out, np.array(rows), delimiter=',', comments='',
               header='t,i,tx,ty,ex,ey,dx,dy,sig,gx,gy,slot')
    print('wrote', out)


if __name__ == '__main__':
    main(out=sys.argv[1] if len(sys.argv) > 1 else 'nash_log.csv')
