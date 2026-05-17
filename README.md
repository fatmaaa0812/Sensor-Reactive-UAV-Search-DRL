Sensor-Reactive UAV Search and Rescue via Deep Reinforcement Learning

Official implementation of the probability map generation and evaluation framework for autonomous UAV-based search and rescue under partial observability.

Repository Structure
Sensor-Reactive-UAV-Search-DRL/
│
├── Probability_Maps_Generation/
│   └── prob_map_generation.py
│
├── Models/
│   ├── ppo_model.zip
│   ├── dqn_model.zip
│   └── drqn_model.zip
│
└── Testing/
    ├── test_num_targets.py
    └── test_coverage_density.py
Probability Map Generation

Run:

python Probability_Maps_Generation/prob_map_generation.py

Main adjustable parameters inside the script:

NUM_MAPS = 100
NUM_TARGETS = 3
GRID_SIZE = 15
NUM_MAPS controls the number of generated maps.
NUM_TARGETS controls the number of targets/survivors appearing in each map.

Important Note

Before running the testing scripts, update the model paths according to your local repository structure:

PPO_MODEL_PATH = "../Models/ppo_model.zip"
DQN_MODEL_PATH = "../Models/dqn_model.zip"
DRQN_MODEL_PATH = "../Models/drqn_model.zip"
