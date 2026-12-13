import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PointStamped, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from nash_swarm import core


class RobotNode(Node):
    """One per robot: EKF (odometry predict + landmark update) and go-to-goal controller using the EKF pose."""

    def __init__(self):
        super().__init__('robot_node')
        self.declare_parameter('robot_id', 0)
        i = int(self.get_parameter('robot_id').value)
        x0 = core.INIT_POSES[i] + core.INIT_ERR * core.ERR_SCALE[i]
        self.ekf, self.dr, self.goal, self.last_t = core.EKF(x0), x0.copy(), None, None
        ns = f'/robot_{i}'
        self.cmd_pub = self.create_publisher(Twist, f'{ns}/cmd_vel', 10)
        self.ekf_pub = self.create_publisher(PoseWithCovarianceStamped, f'{ns}/ekf_pose', 10)
        self.dr_pub = self.create_publisher(PoseStamped, f'{ns}/dr_pose', 10)
        self.create_subscription(Odometry, f'{ns}/odom', self.on_odom, 10)
        self.create_subscription(Float64MultiArray, f'{ns}/landmarks', self.on_lm, 10)
        self.create_subscription(PointStamped, f'{ns}/goal', self.on_goal, 10)

    def on_goal(self, m):
        self.goal = np.array([m.point.x, m.point.y])

    def on_lm(self, m):
        d = m.data
        for k in range(0, len(d) - 2, 3):
            self.ekf.update(core.LANDMARKS[int(d[k])], d[k + 1], d[k + 2])

    def on_odom(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.last_t is None:
            self.last_t = t
            return
        dt, self.last_t = t - self.last_t, t
        if dt <= 0 or dt > 0.5:
            return
        v, w = m.twist.twist.linear.x, m.twist.twist.angular.z
        self.ekf.predict(v, w, dt)
        self.dr = core.unicycle_step(self.dr, v, w, dt)
        cmd = Twist()
        if self.goal is not None:
            cmd.linear.x, cmd.angular.z = core.go_to(self.ekf.x, self.goal)
        self.cmd_pub.publish(cmd)
        x, P = self.ekf.x, self.ekf.P
        pc = PoseWithCovarianceStamped()
        pc.header.stamp, pc.header.frame_id = m.header.stamp, 'map'
        pc.pose.pose.position.x, pc.pose.pose.position.y = float(x[0]), float(x[1])
        pc.pose.pose.orientation.z, pc.pose.pose.orientation.w = float(np.sin(x[2] / 2)), float(np.cos(x[2] / 2))
        pc.pose.covariance[0], pc.pose.covariance[1] = float(P[0, 0]), float(P[0, 1])
        pc.pose.covariance[6], pc.pose.covariance[7] = float(P[1, 0]), float(P[1, 1])
        pc.pose.covariance[35] = float(P[2, 2])
        self.ekf_pub.publish(pc)
        dp = PoseStamped()
        dp.header.stamp, dp.header.frame_id = m.header.stamp, 'map'
        dp.pose.position.x, dp.pose.position.y = float(self.dr[0]), float(self.dr[1])
        self.dr_pub.publish(dp)


def main():
    rclpy.init()
    rclpy.spin(RobotNode())
