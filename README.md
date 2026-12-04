# REMA on Robot

[REMA](https://wkguo.github.io/REMA/) (Reinforcement Learning with Explicit Manifold Alignment) for real-robot reinforcement
learning on a Franka arm. This repository is built on
[HIL-SERL](https://github.com/rail-berkeley/hil-serl) and keeps its structure: the SAC/RLPD
agents, the actor-learner loop, the Franka gym environment and SpaceMouse interventions all
come from HIL-SERL. REMA adds episode-level reward relabeling on top.

**Table of Contents**
- [REMA on Robot](#rema-on-robot)
  - [Method](#method)
  - [Installation](#installation)
  - [Code Structure](#code-structure)
  - [Robot Setup](#robot-setup)
  - [Running REMA on Static Tube Insertion](#running-rema-on-static-tube-insertion)
    - [REMA flags](#rema-flags)
  - [License](#license)

## Method

HIL-SERL adds every online transition to the replay buffer as soon as it is collected. REMA
keeps the transitions of an episode until the episode ends, then sets their rewards by
comparing the end-effector trajectory with a spectral memory built from successful
demonstrations.

| Episode outcome | Rewards stored in the replay buffer |
| --- | --- |
| Success | Original rewards; the trajectory is added to the online success buffer |
| Failure, trajectory close to the memory | All rewards set to `0` |
| Failure, trajectory far from the memory | All rewards set to `-rema_calibrate_value` |
| Failure, far from the memory, with `--rema_if_discard` | Episode dropped |

The memory stores the DCT coefficients of time-normalized demo trajectories
`[x, y, z, qx, qy, qz, qw]` (plus two gripper channels when the gripper is learned). A
trajectory counts as close when its distance to the memory is below
`(mean + 3 * std) * rema_threshold_margin`, with the mean and standard deviation computed
over the demos' own distances. After every `--rema_update_interval` successful online
episodes, the memory is updated with an exponential moving average (`--rema_ema_alpha`) and
saved to `<checkpoint_path>/rema_memories/`.

Running with `--nouse_rema` gives the HIL-SERL (RLPD) baseline from the same script.

## Installation

1. **Setup Conda Environment:**
    ```bash
    conda create -n rema python=3.10
    conda activate rema
    ```

2. **Install Jax:**
    ```bash
    pip install --upgrade "jax[cuda12_pip]==0.4.35" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
    ```

3. **Install serl_launcher:**
    ```bash
    cd serl_launcher
    pip install -e .
    pip install -r requirements.txt
    ```

4. **Install serl_robot_infra** on the machine that runs the actor:
    ```bash
    cd serl_robot_infra
    pip install -e .
    ```

## Code Structure

| Code Directory | Description |
| --- | --- |
| [serl_launcher/serl_launcher/rema](serl_launcher/serl_launcher/rema) | Spectral memory, trajectory evaluator, episode buffer and relabeler |
| [serl_launcher/serl_launcher/agents](serl_launcher/serl_launcher/agents) | SAC agents from HIL-SERL (fixed gripper, learned gripper, single and dual arm) |
| [serl_launcher/serl_launcher/data](serl_launcher/serl_launcher/data) | Replay buffers |
| [serl_launcher/serl_launcher/vision](serl_launcher/serl_launcher/vision) | Vision encoders (pretrained ResNet-10) |
| [serl_launcher/serl_launcher/wrappers](serl_launcher/serl_launcher/wrappers) | Gym observation and chunking wrappers |
| [serl_robot_infra/franka_env](serl_robot_infra/franka_env) | Franka gym environment and wrappers (SpaceMouse intervention, keyboard success labels) |
| [serl_robot_infra/robot_servers](serl_robot_infra/robot_servers) | Flask servers that send commands to the robot through ROS 2 |
| [serl_robot_infra/serl_franka_controllers_ros2](serl_robot_infra/serl_franka_controllers_ros2) | ROS 2 Cartesian impedance controller |
| [examples](examples) | `record_demos.py`, `build_rema_memory.py`, `train_rema.py` |
| [examples/experiments](examples/experiments) | Task configs: `static_tube_insert`, `tube_insert`, `fold_towel` |

## Robot Setup

The robot runs a ROS 2 Cartesian impedance controller. A Flask server translates HTTP
requests from the gym environment into ROS 2 commands. The setup was tested on a Franka
Research 3 with `franka_ros2`, with either the Franka Hand or a Robotiq 2F-85 gripper.

1. Build the controller in your `franka_ros2` workspace:
    ```bash
    cp -r serl_robot_infra/serl_franka_controllers_ros2 <franka_ros2_ws>/src/
    cd <franka_ros2_ws>
    colcon build --packages-select serl_franka_controllers_ros2
    ```

2. Start the controller:
    ```bash
    ros2 launch serl_franka_controllers_ros2 impedance.launch.py \
        robot_type:=fr3 robot_ip:=<robot_ip> load_gripper:=false
    ```
    The Franka Hand is started separately with `franka_gripper`'s `gripper.launch.py`.

3. Start the robot server with the ROS 2 workspace sourced. Use the system Python that
   provides `rclpy`.
    ```bash
    cd serl_robot_infra
    python3 -m robot_servers.franka_server_ros2 \
        --robot_ip=<robot_ip> \
        --robot_type=fr3 \
        --gripper_type=Franka \
        --flask_url=127.0.0.1
    ```
    For a Robotiq gripper use `--gripper_type=Robotiq --robotiq_namespace=robotiq`. To run
    two arms on one machine, give each server its own `--flask_port` and `--namespace`.

4. Check that the server responds:
    ```bash
    curl -X POST http://127.0.0.1:5000/getpos_euler
    ```

The HTTP routes are the same as in HIL-SERL, so the ROS 1 servers from HIL-SERL also work
with this code. Both report `tcp_pose` as `[x, y, z, qx, qy, qz, qw]`.

## Running REMA on Static Tube Insertion

The arm holds a tube and inserts it into a fixed holder. The gripper stays closed, so the
policy outputs a 6-D end-effector action. Success is labeled by the operator.

1. **Setup.** Edit [examples/experiments/static_tube_insert/config.py](examples/experiments/static_tube_insert/config.py):
   the RealSense serial numbers (`THIRD_VIEW_SERIAL`, `WRIST_VIEW_SERIAL`; list them with
   `rs-enumerate-devices`), image crops, `RESET_POSE`, `ABS_POSE_LIMIT_HIGH/LOW`,
   `ACTION_SCALE` and `SERVER_URL`. The values in the file come from our setup. Check the
   reset pose and pose limits before moving the robot.

2. **Record demonstrations** with the SpaceMouse:
    ```bash
    cd examples
    python record_demos.py --exp_name=static_tube_insert --successes_needed=10
    ```
    Demos are saved to `examples/demo_data/static_tube_insert_<date>_10.pkl`.

3. **Build the spectral memory** from the successful demos:
    ```bash
    python build_rema_memory.py \
        --hilserl_demo_pkl=demo_data/static_tube_insert_<date>_10.pkl \
        --exp_name=static_tube_insert \
        --output=memory/static_tube_insert.pkl
    ```
    `--exp_name` reads `setup_mode` from the task config. Fixed-gripper tasks use a 7-D
    trajectory and learned-gripper tasks a 9-D one; `--include_gripper` and
    `--ignore_gripper` override this. If you build a memory with `--quat_order=wxyz`, run
    the actor with the same `--rema_quat_order=wxyz`.

4. **Train.** Set `--demo_path` in `run_learner.sh` and start the learner and the actor:
    ```bash
    cd experiments/static_tube_insert
    bash run_learner.sh
    bash run_actor.sh
    ```
    Run the actor on the robot machine and pass `--ip=<learner_ip>` if the learner runs
    elsewhere. Only the actor reads the memory (`--rema_memory_path` in `run_actor.sh`).
    During training, press space to mark the current episode as a success and `f` to end it
    as a failure. Moving the SpaceMouse takes over control; those steps are stored as
    interventions, as in HIL-SERL.

5. **Evaluate** a checkpoint:
    ```bash
    bash run_actor.sh --eval_checkpoint_step=<step> --eval_n_trajs=20
    ```

`tube_insert` (learned gripper) and `fold_towel` (gripper open and close as single events)
are run the same way. To add a task, copy one of the task folders, edit `config.py` and
register it in [examples/experiments/mappings.py](examples/experiments/mappings.py).

### REMA flags

| Flag | Default | Description |
| --- | --- | --- |
| `--use_rema` | `True` | Relabel episodes with REMA; `--nouse_rema` runs the HIL-SERL baseline |
| `--rema_memory_path` | | Spectral memory built by `build_rema_memory.py` |
| `--rema_threshold_margin` | `3.0` | Multiplier on the distance threshold |
| `--rema_update_interval` | `20` | Successful episodes between memory updates |
| `--rema_ema_alpha` | `0.4` | Weight of new trajectories in a memory update |
| `--rema_calibrate_value` | `0.01` | Negative reward for failures far from the memory |
| `--rema_if_discard` | `False` | Drop failures far from the memory instead of relabeling |
| `--rema_quat_order` | `xyzw` | Quaternion order of `tcp_pose`; must match `build_rema_memory.py --quat_order` |
| `--rema_prop_mode` | `auto` | `tcp`, `tcp_gripper`, or `auto` (from `setup_mode`) |
| `--rema_relabel_intervention_buffer` | `False` | Also relabel intervention transitions |

The decision for every episode (distance, threshold, new reward) is written to
`<checkpoint_path>/rema_episode_log.jsonl` and logged to W&B under `rema/`. Pass `--debug`
to turn off W&B.


## License

This repository is released under the Apache License 2.0. See
[LICENSE](LICENSE).


