import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseWithCovarianceStamped
from std_msgs.msg import Int32MultiArray
from visualization_msgs.msg import Marker, MarkerArray
from nash_swarm import core

COLORS = [(0.1, 0.4, 1.0), (1.0, 0.5, 0.0), (0.1, 0.8, 0.2)]


class GameNode(Node):
    """Every 0.5 s: build formation slots, run best-response dynamics on EKF positions, send each robot its slot."""

    def __init__(self):
        super().__init__('game_node')
        self.n = core.N
        self.poses, self.alloc, self.t0 = [None] * self.n, None, None
        for i in range(self.n):
            self.create_subscription(PoseWithCovarianceStamped, f'/robot_{i}/ekf_pose',
                                     lambda m, i=i: self.poses.__setitem__(i, [m.pose.pose.position.x, m.pose.pose.position.y]), 10)
        self.goal_pub = [self.create_publisher(PointStamped, f'/robot_{i}/goal', 10) for i in range(self.n)]
        self.alloc_pub = self.create_publisher(Int32MultiArray, '/alloc', 10)
        self.slot_pub = self.create_publisher(MarkerArray, '/slots', 10)
        self.create_timer(0.5, self.tick)

    def tick(self):
        if any(p is None for p in self.poses):
            return
        if self.t0 is None:
            self.t0 = self.get_clock().now()
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        slots = core.formation_slots(t)
        self.alloc = core.allocate(np.array(self.poses), slots, self.alloc)
        ma = MarkerArray()
        for j, s in enumerate(slots):
            owner = [i for i in range(self.n) if self.alloc[i] == j]
            mk = Marker()
            mk.header.frame_id, mk.ns, mk.id, mk.type = 'map', 'slots', j, Marker.CYLINDER
            mk.pose.position.x, mk.pose.position.y = float(s[0]), float(s[1])
            mk.pose.orientation.w = 1.0
            mk.scale.x, mk.scale.y, mk.scale.z = 0.3, 0.3, 0.02
            c = COLORS[owner[0]] if owner else (0.5, 0.5, 0.5)
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = c[0], c[1], c[2], 0.6
            ma.markers.append(mk)
        self.slot_pub.publish(ma)
        for i in range(self.n):
            g = PointStamped()
            g.header.frame_id = 'map'
            g.point.x, g.point.y = float(slots[self.alloc[i]][0]), float(slots[self.alloc[i]][1])
            self.goal_pub[i].publish(g)
        self.alloc_pub.publish(Int32MultiArray(data=[int(a) for a in self.alloc]))


def main():
    rclpy.init()
    rclpy.spin(GameNode())
