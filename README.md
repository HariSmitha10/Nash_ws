# Nash Task Allocation with EKF State Estimation for a TurtleBot-style Swarm (ROS 2 Humble)

The project simulates three differential-drive robots, each maintaining an independent pose estimate using an Extended Kalman Filter with noisy odometry and landmark-based measurements. On top of this, I implemented a congestion game with best-response dynamics to allocate three robots among four formation slots. The formation centre follows a predefined trajectory and switches between diamond and line configurations, requiring the robots to adapt their slot assignments.
I developed this project to explore the intersection of state estimation, multi-robot coordination and game theory, particularly in the context of swarm robotics.

Name: Hari Smitha S, Department of Electronics and Telecommunication Engineering, Ramaiah Institute of Technology

Screen Recording link - https://drive.google.com/drive/folders/1Ck6QKEqbg66ANbvTMy1hl_w2OtWfjA4R?usp=sharing

## What happens in the demo

1. **Simulation.** 'sim_node' simulates 3 unicycle robots. It publishes noisy wheel odometry and noisy range-bearing measurements to 6 known landmarks at 5 Hz.
2. **State estimation.** Each robot runs its own EKF ('robot_node'), with state '[x, y, theta]'. Predict uses the noisy odometry, update uses the landmark range-bearing. Robots start with a deliberately wrong initial estimate, and the filter converges.
3. **Formation.** A formation centre moves along a loop and the formation switches shape (diamond <-> line abreast) every 30 s. The formation has 4 slots for 3 robots.
4. **Game.** Every 0.5 s game_node runs a task-allocation game on the **EKF position estimates**. Robot i picks slot a with cost 'dist(pos_i, slot_a) + lambda * (number of other robots on slot a). This is a congestion game, hence an exact potential game, so best-response dynamics converge to a pure equilibrium. A switching margin epsilon gives an epsilon-Nash equilibrium and avoids chattering. Best response is warm-started from the previous allocation.
5. **Control.** Each robot drives to its assigned slot with a go-to-goal controller that uses its **EKF estimate**, not ground truth.
6. **Monitoring.** monitor_node logs ground truth, EKF estimate, odometry-only dead reckoning and the allocation to CSV, and publishes RViz markers.

In RViz: coloured arrows are the true poses, black arrows are the EKF estimates, translucent discs are 3-sigma position uncertainty, coloured circles are the slots (coloured by owner), and lines are truth trails.

## Results (120 s run)

| Metric | Value |
|---|---|
| Mean position error, EKF (after 10 s) | ~0.02 m |
| Mean position error, odometry only (end of run) | > 1 m (drifts) |
| Allocation changes | at the formation shape switches (30 s, 60 s, 90 s) |

Exact numbers are in the title and legend of 'docs/results.png', generated from docs/nash_log_ros_run.csv.

## Run

Requirements: Ubuntu 22.04, ROS 2 Humble, 'rviz2', numpy, matplotlib, pillow.

bash -
mkdir -p ~/nash_ws/src && cd ~/nash_ws/src
git clone <this-repo-url> nash_swarm
cd ~/nash_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select nash_swarm && source install/setup.bash
ros2 launch nash_swarm demo.launch.py


In another terminal run 'rviz2', set Fixed Frame to 'map', and add MarkerArray displays on '/viz' and '/slots'. After about 2 minutes, stop the launch and plot:

bash
python3 scripts/plot_results.py ~/nash_log.csv --gif


## Limitations (honest scope)

- This is a **kinematic simulation**, not Gazebo physics. Robots are not yet real TurtleBot3 models.
- The landmark map is **known** (EKF localization, not SLAM).
- The game is a simple congestion game with a single shared cost, there are no inter-robot collision constraints or communication model yet.
- The EKF is per-robot; there is no cooperative estimation.
