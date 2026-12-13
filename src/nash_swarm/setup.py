import os
from glob import glob
from setuptools import setup

pkg = 'nash_swarm'
setup(
    name=pkg, version='0.1.0', packages=[pkg],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + pkg]),
                ('share/' + pkg, ['package.xml']),
                (os.path.join('share', pkg, 'launch'), glob('launch/*.py'))],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='HS', maintainer_email='hs@example.com',
    description='EKF + Nash task allocation formation demo', license='MIT',
    entry_points={'console_scripts': [
        'sim_node = nash_swarm.sim_node:main', 'robot_node = nash_swarm.robot_node:main',
        'game_node = nash_swarm.game_node:main', 'monitor_node = nash_swarm.monitor_node:main']},
)
