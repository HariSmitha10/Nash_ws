import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from nash_swarm import core


class Sim(Node):
    """Kinematic TurtleBot-like sim: truth + noisy odometry + noisy landmark range/bearing."""

    def __init__(self):
        super().__init__('sim_node')
        self.n, self.dt = core.N, 0.05
        self.rng = np.random.default_rng(1)
        self.x = [p.copy() for p in core.INIT_POSES]
        self.cmd = [(0.0, 0.0)] * self.n
        self.odom_pub, self.lm_pub, self.truth_pub = [], [], []
        for i in range(self.n):
            ns = f'/robot_{i}'
            self.create_subscription(Twist, f'{ns}/cmd_vel', lambda m, i=i: self.on_cmd(i, m), 10)
            self.odom_pub.append(self.create_publisher(Odometry, f'{ns}/odom', 10))
            self.lm_pub.append(self.create_publisher(Float64MultiArray, f'{ns}/landmarks', 10))
            self.truth_pub.append(self.create_publisher(PoseStamped, f'{ns}/truth', 10))
        self.create_timer(self.dt, self.step)
        self.create_timer(0.2, self.measure)

    def on_cmd(self, i, m):
        self.cmd[i] = (m.linear.x, m.angular.z)

    def step(self):
        now = self.get_clock().now().to_msg()
        for i in range(self.n):
            v, w = self.cmd[i]
            self.x[i] = core.unicycle_step(self.x[i], v, w, self.dt)
            od = Odometry()
            od.header.stamp, od.header.frame_id = now, 'odom'
            od.twist.twist.linear.x = v + self.rng.normal(0, core.SIGMA_V)
            od.twist.twist.angular.z = w + core.BIAS_W + self.rng.normal(0, core.SIGMA_W)
            self.odom_pub[i].publish(od)
            ps = PoseStamped()
            ps.header.stamp, ps.header.frame_id = now, 'map'
            ps.pose.position.x, ps.pose.position.y = float(self.x[i][0]), float(self.x[i][1])
            ps.pose.orientation.z, ps.pose.orientation.w = float(np.sin(self.x[i][2] / 2)), float(np.cos(self.x[i][2] / 2))
            self.truth_pub[i].publish(ps)

    def measure(self):
        for i in range(self.n):
            out = []
            for k, lm in enumerate(core.LANDMARKS):
                d = lm - self.x[i][:2]
                r = float(np.hypot(*d))
                if r < core.MAX_RANGE:
                    b = core.wrap(np.arctan2(d[1], d[0]) - self.x[i][2] + self.rng.normal(0, core.SIGMA_B))
                    out += [float(k), r + float(self.rng.normal(0, core.SIGMA_R)), float(b)]
            m = Float64MultiArray()
            m.data = out
            self.lm_pub[i].publish(m)


def main():
    rclpy.init()
    rclpy.spin(Sim())
