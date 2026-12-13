import os
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped, Point
from std_msgs.msg import Int32MultiArray
from visualization_msgs.msg import Marker, MarkerArray
from nash_swarm import core

COLORS = [(0.1, 0.4, 1.0), (1.0, 0.5, 0.0), (0.1, 0.8, 0.2)]


def mk(i, ns, typ, c, a=1.0):
    m = Marker()
    m.header.frame_id, m.ns, m.id, m.type = 'map', ns, i, typ
    m.color.r, m.color.g, m.color.b, m.color.a = float(c[0]), float(c[1]), float(c[2]), float(a)
    m.pose.orientation.w = 1.0
    return m


class Monitor(Node):
    """Logs truth/EKF/odometry-only/goal/slot to CSV (10 Hz) and publishes RViz markers on /viz."""

    def __init__(self):
        super().__init__('monitor_node')
        self.n = core.N
        self.declare_parameter('log_path', '~/nash_log.csv')
        self.f = open(os.path.expanduser(self.get_parameter('log_path').value), 'w')
        self.f.write('t,i,tx,ty,ex,ey,dx,dy,sig,gx,gy,slot\n')
        n = self.n
        self.tr, self.ek, self.dr, self.gl, self.P = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
        self.slot, self.t0 = [0] * n, self.get_clock().now()
        self.trail = [[] for _ in range(n)]
        for i in range(n):
            self.create_subscription(PoseStamped, f'/robot_{i}/truth', lambda m, i=i: self.tr.__setitem__(i, m.pose), 10)
            self.create_subscription(PoseWithCovarianceStamped, f'/robot_{i}/ekf_pose', lambda m, i=i: self.on_ekf(i, m), 10)
            self.create_subscription(PoseStamped, f'/robot_{i}/dr_pose', lambda m, i=i: self.dr.__setitem__(i, m.pose), 10)
            self.create_subscription(PointStamped, f'/robot_{i}/goal', lambda m, i=i: self.gl.__setitem__(i, m.point), 10)
        self.create_subscription(Int32MultiArray, '/alloc', lambda m: setattr(self, 'slot', list(m.data)), 10)
        self.viz = self.create_publisher(MarkerArray, '/viz', 10)
        self.create_timer(0.1, self.tick)

    def on_ekf(self, i, m):
        self.ek[i], self.P[i] = m.pose.pose, m.pose.covariance

    def tick(self):
        if any(x is None for x in self.tr + self.ek + self.dr + self.gl):
            return
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        ma = MarkerArray()
        lm = mk(0, 'lm', Marker.CUBE_LIST, (0, 0, 0))
        lm.scale.x = lm.scale.y = lm.scale.z = 0.3
        lm.points = [Point(x=float(p[0]), y=float(p[1])) for p in core.LANDMARKS]
        ma.markers.append(lm)
        for i in range(self.n):
            T, E, D, G, P = self.tr[i], self.ek[i], self.dr[i], self.gl[i], self.P[i]
            self.f.write(f'{t:.2f},{i},{T.position.x:.3f},{T.position.y:.3f},{E.position.x:.3f},{E.position.y:.3f},'
                         f'{D.position.x:.3f},{D.position.y:.3f},{np.sqrt(P[0] + P[7]):.3f},{G.x:.3f},{G.y:.3f},{self.slot[i]}\n')
            for ns, pose, col, a in (('truth', T, COLORS[i], 1.0), ('ekf', E, (0, 0, 0), 0.8)):
                m = mk(i, ns, Marker.ARROW, col, a)
                m.pose = pose
                m.scale.x, m.scale.y, m.scale.z = 0.4, 0.09, 0.09
                ma.markers.append(m)
            cov = mk(i, 'cov', Marker.CYLINDER, COLORS[i], 0.3)
            cov.pose = E
            cov.scale.x, cov.scale.y, cov.scale.z = 2 * 3 * np.sqrt(P[0]) + 0.05, 2 * 3 * np.sqrt(P[7]) + 0.05, 0.01
            ma.markers.append(cov)
            self.trail[i] = (self.trail[i] + [Point(x=T.position.x, y=T.position.y)])[-600:]
            tm = mk(i, 'trail', Marker.LINE_STRIP, COLORS[i], 0.8)
            tm.scale.x, tm.points = 0.03, self.trail[i]
            ma.markers.append(tm)
        self.viz.publish(ma)
        self.f.flush()


def main():
    rclpy.init()
    rclpy.spin(Monitor())
