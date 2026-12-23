# Learning MPC for a Vehicle at a Pedestrian Crossing

I developed this project together with Ubaldo Vitiello.

This Python project simulates the longitudinal control of a vehicle approaching a pedestrian crossing. In cruise mode, the vehicle tracks a reference speed. When it detects a pedestrian, it evaluates two maneuvers learned through Learning Model Predictive Control (LMPC). It can brake to let the pedestrian cross or accelerate to clear the crossing before the pedestrian arrives.

## Installation

On a platform supported by IDAES, run the following commands from the project directory in a Python 3 environment to install the dependencies and the IPOPT solver.

```sh
python -m pip install -r requirements.txt
idaes get-extensions
```

If the `ipopt` executable is already on your `PATH`, you can skip the second command.

## Running the simulation

From the project directory, run the learning script first, then the simulation.

```sh
python main_learning.py
python main_simulation.py
```

The learning script learns the braking and acceleration maneuvers and saves the results to `lmpc_brake_data.npz` and `lmpc_run_data.npz`. The simulation script loads both files and simulates the crossing. Once both files exist, you can rerun `main_simulation.py` on its own.

Both scripts save PDF plots in `img/`. The simulation also saves an MP4 animation using FFmpeg, or a GIF if FFmpeg is unavailable.
