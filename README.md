# Formula Student Gym

A reinforcement learning environment for training autonomous racing agents, based on OpenAI Gym's CarRacing environment but modified with custom track loading, observation space, and reward functions.

## Project Structure

```
formula_student_gym/
├── racing_car_env.py          # Custom gym environment
├── sb3_new.py                 # Training and evaluation script
├── utils/                     # Utility modules
│   ├── collision_detector.py
│   └── polygon_detector.py
├── vehicle/                   # Vehicle dynamics
│   └── car_dynamics.py
├── world/                     # Track and environment
│   ├── track.py
│   └── cone.py
├── tracks/                    # Track configurations
│   ├── simple/
│   │   ├── straight_track.csv
│   │   ├── left_turn_track.csv
│   │   └── right_turn_track.csv
│   └── full_track/
│       └── random_track.csv
├── racing_models/             # Trained model storage
│   └── CustomCarRacing_PPO_1/
│       ├── best_model.zip
│       └── last_model.zip
└── racing_logs/               # TensorBoard logs
    └── CustomCarRacing_PPO_1/
```

## Key Features

- **Custom Environment**: Modified from OpenAI Gym's CarRacing environment
- **Track Loader**: Load custom tracks from CSV files
- **Bird's Eye View (BEV) Observation**: Flattened BEV representation compatible with MLP-based agents
- **Custom Reward Function**: Tailored for racing tasks
- **Collision Detection**: Polygon-based collision detection
- **Vehicle Dynamics**: Realistic car dynamics model

## Getting Started

### Training

Start training a PPO agent:

```bash
python3 sb3_new.py -t PPO
```

### Evaluation

Evaluate a trained model:

```bash
python3 sb3_new.py -e racing_models/CustomCarRacing_PPO_1/best_model.zip PPO
```

### Monitoring Training

Use TensorBoard to visualize training logs:

```bash
tensorboard --logdir racing_logs
```

## Model Storage

Trained models are organized by training session in `racing_models/`. Each session directory contains:
- `best_model.zip` - Best performing model from the training session
- `last_model.zip` - Final model from the training session

## Module Overview

### `racing_car_env.py`
Custom Gym environment implementing the racing task.

### `utils/`
- **collision_detector.py**: Collision detection utilities
- **polygon_detector.py**: Polygon-based detection and geometry utilities

### `vehicle/`
- **car_dynamics.py**: Vehicle dynamics and physics models

### `world/`
- **track.py**: Track loader and management
- **cone.py**: Cone/obstacle representation

## Environment Details

The `racing_car_env.py` is similar to the OpenAI Gym CarRacing environment with the following modifications:

1. **Track Loading**: Uses CSV-based track definitions for flexible track design
2. **Observation Space**: Bird's Eye View (BEV) representation flattened for use with MLP-based agents
3. **Reward Function**: Custom reward function optimized for racing performance

## Requirements

- Python 3.x
- Stable Baselines3 (SB3)
- TensorBoard (for monitoring)
- NumPy
- Gym

