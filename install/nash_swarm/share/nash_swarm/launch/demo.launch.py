from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    nodes = [Node(package='nash_swarm', executable=e, output='screen') for e in ('sim_node', 'game_node', 'monitor_node')]
    for i in range(3):
        nodes.append(Node(package='nash_swarm', executable='robot_node', name=f'robot_{i}',
                          parameters=[{'robot_id': i}], output='screen'))
    return LaunchDescription(nodes)
