"""
test_coverage_generalization.py
================================
Tests a trained PPO UAV model across different hot-zone coverage levels,
with Dijkstra, DRQN, and DQN benchmarks for comparison.

- Fixed target count: 5
- 4 coverage configurations: 10%, 15%, 20%, 30%
- Tests on ALL 100 maps (not random sampling)
- Per-episode PNG visualizations (PPO + Dijkstra + DRQN + DQN panels)
- Summary table + 3 line plots (all agents):
    1. Success rate per episode (smoothed)
    2. Found% per episode (smoothed)
    3. Avg Steps per episode (smoothed)

Dijkstra benchmark:
  - Knows exact target locations (omniscient)
  - Uses 8-directional movement (same as PPO)
  - Starts from the EXACT SAME CELL as PPO on every episode

DRQN benchmark:
  - Loaded from a .pt file (DRQNNetwork architecture)
  - Hidden state carried across steps within each episode
  - Runs on the exact same map + start as PPO

DQN benchmark:
  - Loaded from a .zip file via stable-baselines3
  - Stateless (no hidden state), runs greedily

HARDCODED PARAMETERS — edit the block under "CONFIGURATION" below.
"""

import heapq
import json
import os
import random
from collections import defaultdict
from datetime import datetime
import re

import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
import numpy as np
from stable_baselines3 import PPO, DQN

import torch
import torch.nn as nn


# ================================================================
# CONFIGURATION — edit here
# ================================================================
MODEL_PATH      = "../Models/ppo_model_20260310_191924.zip"
DRQN_MODEL_PATH = "../Models/drqn_model_final_20260311_225342.pt"  # set to None to disable
DQN_MODEL_PATH  = "../Models/dqn_model_20260308_010924.zip"  # set to None to disable

# DRQN architecture — must match training exactly
DRQN_OBS_DIM     = 4
DRQN_N_ACTIONS   = 8
DRQN_HIDDEN_DIM  = 64
DRQN_LSTM_HIDDEN = 64

MAP_10  = "./Prob_Maps/probmap_15x15_3targets_100_10per_enh.txt"
MAP_15  = "./Prob_Maps/probmap_15x15_3targets_100_15per_enh.txt"
MAP_20  = "./Prob_Maps/probmap_15x15_3targets_100_20per_enh.txt"
MAP_30  = "./Prob_Maps/probmap_15x15_3targets_100_30per_enh.txt"

N_TARGETS      = 3
N_MAPS         = 100
MAX_STEPS      = 100
SMOOTH_WINDOW  = 20
SAVE_DIR       = "./region_coverage_testing/coverage_generalization_results_4benchmarks_enh_3targets_newdrqn"
SEED           = 42
# ================================================================


COVERAGES = [10, 15, 20, 30]

COVERAGE_MAP_FILES = {
    10: MAP_10,
    15: MAP_15,
    20: MAP_20,
    30: MAP_30,
}

COVERAGE_COLORS = {
    10: '#2196F3',   # blue
    15: '#4CAF50',   # green
    20: '#FF9800',   # orange
    30: '#F44336',   # red
}

COVERAGE_LABELS = {
    10: '10% coverage',
    15: '15% coverage (baseline)',
    20: '20% coverage',
    30: '30% coverage',
}

# Line styles per agent
LINE_STYLES = {
    'ppo':      {'ls': '-',  'lw': 2.2, 'alpha': 0.90},
    'dijkstra': {'ls': '--', 'lw': 1.8, 'alpha': 0.75},
    'drqn':     {'ls': ':',  'lw': 2.0, 'alpha': 0.85},
    'dqn':      {'ls': '-.', 'lw': 1.8, 'alpha': 0.80},
}

# ================================================================
# DETECTION THRESHOLD
# ================================================================
DETECTION_BASE = 0.1843

def get_threshold(n_active):
    return DETECTION_BASE / n_active


# ================================================================
# DRQN NETWORK — matches training architecture exactly
# ================================================================
class DRQNNetwork(nn.Module):
    def __init__(self, obs_dim=4, n_actions=8,
                 hidden_dim=64, lstm_hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.lstm   = nn.LSTM(hidden_dim, lstm_hidden, batch_first=True)
        # Single Linear — identical to training code
        self.q_head = nn.Linear(lstm_hidden, n_actions)

    def forward(self, x, hidden=None):
        """
        x      : (batch, seq_len, obs_dim)
        hidden : (h, c) or None
        Returns: q_values (batch, seq_len, n_actions), new_hidden
        """
        batch, seq_len, _ = x.shape
        enc      = self.encoder(x.view(batch * seq_len, -1))
        enc      = enc.view(batch, seq_len, -1)
        out, h   = self.lstm(enc, hidden)
        q_values = self.q_head(out)
        return q_values, h

    def init_hidden(self, batch_size=1, device='cpu'):
        z = torch.zeros(1, batch_size, self.lstm.hidden_size, device=device)
        return (z, z.clone())


def load_drqn_model(model_path, obs_dim=4, n_actions=8, device='cpu'):
    """
    Load a DRQN model, inferring hidden_dim and lstm_hidden directly
    from the checkpoint weights so architecture mismatches are impossible.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"DRQN model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        checkpoint.eval()
        return checkpoint.to(device)

    if isinstance(checkpoint, dict):
        print(f"  Checkpoint keys: {list(checkpoint.keys())}")

        state_dict = (
            checkpoint.get('online_state_dict') or
            checkpoint.get('online_net')        or
            checkpoint.get('model_state_dict')  or
            checkpoint.get('state_dict')        or
            checkpoint
        )

        # ── Infer dimensions from the checkpoint weights directly ──────────
        # encoder.0.weight shape: (hidden_dim, obs_dim)
        # lstm.weight_ih_l0 shape: (4*lstm_hidden, hidden_dim)
        hidden_dim  = state_dict['encoder.0.weight'].shape[0]   # e.g. 128
        lstm_hidden = state_dict['lstm.weight_ih_l0'].shape[0] // 4  # e.g. 128

        print(f"  Inferred from checkpoint — hidden_dim={hidden_dim}, lstm_hidden={lstm_hidden}")

        model = DRQNNetwork(
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_dim=hidden_dim,
            lstm_hidden=lstm_hidden,
        )

        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model.to(device)

    raise ValueError(f"Unrecognised checkpoint format in {model_path}")

def drqn_predict(model, obs, hidden, device='cpu'):
    """
    Single-step greedy prediction for DRQN.
    obs    : np.ndarray of shape (obs_dim,)
    hidden : (h, c) tensors
    Returns: (action: int, new_hidden)
    """
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,obs_dim)
        q_vals, new_hidden = model(obs_t, hidden)
        action = int(q_vals.squeeze().argmax().item())
    return action, new_hidden

# ================================================================
# MAP LOADER
# ================================================================
def load_maps(filepath, n_channels, max_maps=None, seed=42):
    """Load maps from file. Returns list of (15,15,n_channels) arrays."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Map file not found: {filepath}")

    with open(filepath, 'r') as f:
        content = f.read()

    map_blocks = content.split("=" * 80)
    all_maps   = []

    for block in map_blocks:
        block = block.strip()
        if not block:
            continue

        lines          = block.split('\n')
        channel_starts = [i for i, l in enumerate(lines)
                          if re.match(r'Channel \d+', l)]

        if len(channel_starts) < n_channels:
            continue

        channels = []
        for ch_idx in range(n_channels):
            s   = channel_starts[ch_idx] + 1
            e   = (channel_starts[ch_idx + 1]
                   if ch_idx + 1 < len(channel_starts) else len(lines))
            chl = [l.strip() for l in lines[s:e] if l.strip()]
            if len(chl) < 15:
                break
            cd = []
            for row_line in chl[:15]:
                vals = row_line.split()
                if len(vals) == 15:
                    cd.append([float(v) for v in vals])
            if len(cd) == 15:
                channels.append(np.array(cd, dtype=np.float32))

        if len(channels) == n_channels:
            all_maps.append(np.stack(channels, axis=2))

    if max_maps is not None:
        all_maps = all_maps[:max_maps]

    print(f"  Loaded {len(all_maps)} maps  ({n_channels} channels each)")
    return all_maps


# ================================================================
# UAV ENVIRONMENT
# ================================================================
class UAVEnv(gym.Env):
    def __init__(self, maps, n_targets, max_steps=100, visit_clip=5):
        super().__init__()
        if not maps:
            raise ValueError(f"No maps provided for n_targets={n_targets}.")

        self.maps       = maps
        self.n_targets  = n_targets
        self.max_steps  = max_steps
        self.visit_clip = visit_clip
        self.grid_size  = 15

        self.action_space      = gym.spaces.Discrete(8)
        self.observation_space = gym.spaces.Box(
            low=0., high=1., shape=(4,), dtype=np.float32)

        self.step_penalty                  = -0.5
        self.boundary_penalty              = -1.0
        self.target_reward                 = 15.0
        self.revisit_penalty               = -0.3
        self.sensor_improvement_multiplier = 100.0
        self.failure_penalty               = -20.0
        self.momentum_bonus                = 0.10
        self.momentum_penalty_val          = -0.20

        self.steps           = 0
        self.trajectory      = []
        self.true_positives  = 0
        self.false_positives = 0
        self.last_dx         = 0
        self.last_dy         = 0

    def reset(self, seed=None, options=None, force_map=None, force_start=None):
        super().reset(seed=seed)

        self.current_map = (force_map if force_map is not None
                            else random.choice(self.maps))
        self.active_map  = self.current_map.copy()

        self.targets          = []
        self.cell_to_channels = {}

        for k in range(self.n_targets):
            ch   = self.current_map[:, :, k]
            x, y = np.unravel_index(np.argmax(ch), ch.shape)
            self.targets.append((x, y))
            self.cell_to_channels.setdefault((x, y), []).append(k)

        self.found           = [False] * self.n_targets
        self.active_channels = [True]  * self.n_targets
        self.visit_count     = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.true_positives  = 0
        self.false_positives = 0
        self.last_dx         = 0
        self.last_dy         = 0

        if force_start is not None:
            self.agent_x, self.agent_y = force_start
        else:
            prob_sum = np.sum(self.current_map, axis=2)
            for _ in range(2000):
                x = random.randint(0, self.grid_size - 1)
                y = random.randint(0, self.grid_size - 1)
                if prob_sum[x, y] < 0.09:
                    self.agent_x, self.agent_y = x, y
                    break
            else:
                idx = np.argmin(prob_sum)
                self.agent_x, self.agent_y = np.unravel_index(idx, prob_sum.shape)

        self.start_pos               = (self.agent_x, self.agent_y)
        self.steps                   = 0
        self.trajectory              = [(self.agent_x, self.agent_y)]
        self.visit_count[self.agent_x, self.agent_y] = 1
        self.prev_sensor_reading     = self._get_sensor_reading(
            self.agent_x, self.agent_y)

        return self._get_obs(), {}

    def get_snapshot(self):
        """Snapshot for replaying with Dijkstra / DRQN / DQN."""
        return {
            'grid_size':        self.grid_size,
            'start':            self.start_pos,
            'targets':          list(self.targets),
            'current_map':      self.current_map.copy(),
            'n_targets':        self.n_targets,
            'max_steps':        self.max_steps,
            'cell_to_channels': dict(self.cell_to_channels),
        }

    def _get_sensor_reading(self, x, y):
        vals = [self.active_map[x, y, k]
                for k in range(self.n_targets) if self.active_channels[k]]
        return float(np.mean(vals)) if vals else 0.0

    def _get_obs(self):
        return np.array([
            self.agent_x / (self.grid_size - 1),
            self.agent_y / (self.grid_size - 1),
            min(self.visit_count[self.agent_x, self.agent_y],
                self.visit_clip) / self.visit_clip,
            self._get_sensor_reading(self.agent_x, self.agent_y),
        ], dtype=np.float32)

    def step(self, action):
        old_x, old_y = self.agent_x, self.agent_y
        old_sensor   = self.prev_sensor_reading

        moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        dx, dy = moves[action]
        self.agent_x += dx
        self.agent_y += dy

        reward     = self.step_penalty
        new_sensor = old_sensor

        if not (0 <= self.agent_x < self.grid_size and
                0 <= self.agent_y < self.grid_size):
            self.agent_x, self.agent_y = old_x, old_y
            reward += self.boundary_penalty
        else:
            if self.visit_count[self.agent_x, self.agent_y] > 0:
                reward += self.revisit_penalty

            self.visit_count[self.agent_x, self.agent_y] += 1
            self.trajectory.append((self.agent_x, self.agent_y))

            if self.steps > 0:
                dot = dx * self.last_dx + dy * self.last_dy
                if dot > 0:
                    reward += self.momentum_bonus
                elif dot < 0:
                    reward += self.momentum_penalty_val
            self.last_dx, self.last_dy = dx, dy

            new_sensor  = self._get_sensor_reading(self.agent_x, self.agent_y)
            n_active    = sum(self.active_channels)
            newly_found = 0

            if n_active > 0:
                threshold = DETECTION_BASE / n_active
                if new_sensor >= threshold:
                    cell = (self.agent_x, self.agent_y)
                    for k in self.cell_to_channels.get(cell, []):
                        if self.active_channels[k]:
                            self.found[k]           = True
                            self.active_channels[k] = False
                            self.true_positives    += 1
                            newly_found            += 1

            reward += self.target_reward * newly_found
            reward += self.sensor_improvement_multiplier * (new_sensor - old_sensor)
            self.prev_sensor_reading = new_sensor

        self.steps += 1
        terminated = all(self.found)
        truncated  = self.steps >= self.max_steps

        if truncated and not terminated:
            reward += self.failure_penalty

        info = {
            "steps":           self.steps,
            "targets":         self.targets,
            "found":           self.found,
            "trajectory":      self.trajectory,
            "sensor":          new_sensor,
            "active_channels": sum(self.active_channels),
            "true_positives":  self.true_positives,
            "false_positives": self.false_positives,
            "missed_targets":  self.n_targets - self.true_positives,
            "success_rate":    self.true_positives / self.n_targets,
            "n_targets":       self.n_targets,
        }
        if terminated or truncated:
            info["success"]          = terminated
            info["episode_complete"] = True

        return self._get_obs(), reward, terminated, truncated, info


# ================================================================
# DIJKSTRA BENCHMARK
# ================================================================
def dijkstra_shortest_path(grid_size, start, goal):
    dist  = {start: 0}
    prev  = {start: None}
    heap  = [(0, start)]
    moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    while heap:
        d, node = heapq.heappop(heap)
        if node == goal:
            path = []
            cur  = goal
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return d, path
        if d > dist.get(node, float('inf')):
            continue
        x, y = node
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size:
                nd = d + 1
                nb = (nx, ny)
                if nd < dist.get(nb, float('inf')):
                    dist[nb] = nd
                    prev[nb] = node
                    heapq.heappush(heap, (nd, nb))

    return float('inf'), []


def dijkstra_oracle_episode(snapshot):
    grid_size        = snapshot['grid_size']
    start            = snapshot['start']
    targets          = snapshot['targets']
    n_targets        = snapshot['n_targets']
    max_steps        = snapshot['max_steps']
    current_map      = snapshot['current_map']
    cell_to_channels = snapshot['cell_to_channels']

    unique_cells = list(dict.fromkeys(targets))
    unvisited    = list(unique_cells)
    tour         = []
    pos          = start
    while unvisited:
        nearest = min(unvisited, key=lambda c: abs(c[0]-pos[0]) + abs(c[1]-pos[1]))
        tour.append(nearest)
        unvisited.remove(nearest)
        pos = nearest

    full_path = [start]
    for waypoint in tour:
        if full_path[-1] == waypoint:
            continue
        _, leg = dijkstra_shortest_path(grid_size, full_path[-1], waypoint)
        if leg:
            full_path.extend(leg[1:])

    step_penalty                  = -0.5
    boundary_penalty              = -1.0
    target_reward                 = 15.0
    revisit_penalty               = -0.3
    sensor_improvement_multiplier = 100.0
    failure_penalty               = -20.0
    momentum_bonus                = 0.10
    momentum_penalty_val          = -0.20

    found           = [False] * n_targets
    active_channels = [True]  * n_targets
    visit_count     = np.zeros((grid_size, grid_size), dtype=int)
    true_positives  = 0
    false_positives = 0
    ep_reward       = 0.0
    steps           = 0
    last_dx         = 0
    last_dy         = 0
    active_map      = current_map.copy()
    visit_count[start[0], start[1]] = 1

    def get_sensor(x, y):
        vals = [active_map[x, y, k]
                for k in range(n_targets) if active_channels[k]]
        return float(np.mean(vals)) if vals else 0.0

    prev_sensor = get_sensor(start[0], start[1])

    for step_idx, (nx, ny) in enumerate(full_path[1:]):
        if steps >= max_steps:
            break
        px, py = full_path[step_idx]
        dx, dy = nx - px, ny - py

        ep_reward += step_penalty
        if visit_count[nx, ny] > 0:
            ep_reward += revisit_penalty
        visit_count[nx, ny] += 1

        if steps > 0:
            dot = dx * last_dx + dy * last_dy
            if dot > 0:   ep_reward += momentum_bonus
            elif dot < 0: ep_reward += momentum_penalty_val
        last_dx, last_dy = dx, dy

        new_sensor  = get_sensor(nx, ny)
        n_active    = sum(active_channels)
        newly_found = 0

        if n_active > 0:
            threshold = DETECTION_BASE / n_active
            if new_sensor >= threshold:
                cell = (nx, ny)
                for k in cell_to_channels.get(cell, []):
                    if active_channels[k]:
                        found[k]           = True
                        active_channels[k] = False
                        true_positives    += 1
                        newly_found       += 1

        ep_reward  += target_reward * newly_found
        ep_reward  += sensor_improvement_multiplier * (new_sensor - prev_sensor)
        prev_sensor = new_sensor
        steps      += 1
        if all(found):
            break

    terminated = all(found)
    truncated  = steps >= max_steps
    if truncated and not terminated:
        ep_reward += failure_penalty

    return {
        'reward':         ep_reward,
        'rewards':        ep_reward,
        'steps':          steps,
        'success':        terminated,
        'found':          found,
        'targets_found':  sum(found),
        'true_positives': true_positives,
        'false_positives':false_positives,
        'trajectory':     full_path[:steps + 1],
    }


# ================================================================
# DRQN EPISODE RUNNER
# ================================================================
def run_drqn_episode(drqn_model, snapshot, device='cpu'):
    """
    Run DRQN on the exact same map + start as the PPO episode.
    Carries LSTM hidden state forward across steps.
    """
    grid_size        = snapshot['grid_size']
    start            = snapshot['start']
    n_targets        = snapshot['n_targets']
    max_steps        = snapshot['max_steps']
    current_map      = snapshot['current_map']
    cell_to_channels = snapshot['cell_to_channels']

    found            = [False] * n_targets
    active_channels  = [True]  * n_targets
    active_map       = current_map.copy()
    visit_count      = np.zeros((grid_size, grid_size), dtype=int)
    visit_clip       = 5

    step_penalty                  = -0.5
    boundary_penalty              = -1.0
    target_reward                 = 15.0
    revisit_penalty               = -0.3
    sensor_improvement_multiplier = 100.0
    failure_penalty               = -20.0
    momentum_bonus                = 0.10
    momentum_penalty_val          = -0.20

    true_positives  = 0
    false_positives = 0
    ep_reward       = 0.0
    last_dx         = 0
    last_dy         = 0

    agent_x, agent_y = start
    visit_count[agent_x, agent_y] = 1
    trajectory = [(agent_x, agent_y)]

    def get_sensor(x, y):
        vals = [active_map[x, y, k]
                for k in range(n_targets) if active_channels[k]]
        return float(np.mean(vals)) if vals else 0.0

    def get_obs(x, y):
        return np.array([
            x / (grid_size - 1),
            y / (grid_size - 1),
            min(visit_count[x, y], visit_clip) / visit_clip,
            get_sensor(x, y),
        ], dtype=np.float32)

    hidden      = drqn_model.init_hidden(batch_size=1, device=device)
    obs         = get_obs(agent_x, agent_y)
    prev_sensor = get_sensor(agent_x, agent_y)
    moves       = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    steps       = 0

    for _ in range(max_steps):
        action, hidden = drqn_predict(drqn_model, obs, hidden, device=device)

        old_x, old_y = agent_x, agent_y
        dx, dy       = moves[action]
        agent_x     += dx
        agent_y     += dy

        reward     = step_penalty
        new_sensor = prev_sensor

        if not (0 <= agent_x < grid_size and 0 <= agent_y < grid_size):
            agent_x, agent_y = old_x, old_y
            reward += boundary_penalty
        else:
            if visit_count[agent_x, agent_y] > 0:
                reward += revisit_penalty
            visit_count[agent_x, agent_y] += 1
            trajectory.append((agent_x, agent_y))

            if steps > 0:
                dot = dx * last_dx + dy * last_dy
                if dot > 0:   reward += momentum_bonus
                elif dot < 0: reward += momentum_penalty_val
            last_dx, last_dy = dx, dy

            new_sensor  = get_sensor(agent_x, agent_y)
            n_active    = sum(active_channels)
            newly_found = 0

            if n_active > 0:
                threshold = DETECTION_BASE / n_active
                if new_sensor >= threshold:
                    cell = (agent_x, agent_y)
                    for k in cell_to_channels.get(cell, []):
                        if active_channels[k]:
                            found[k]           = True
                            active_channels[k] = False
                            true_positives    += 1
                            newly_found       += 1

            reward     += target_reward * newly_found
            reward     += sensor_improvement_multiplier * (new_sensor - prev_sensor)
            prev_sensor = new_sensor

        ep_reward += reward
        obs        = get_obs(agent_x, agent_y)
        steps     += 1
        if all(found):
            break

    terminated = all(found)
    truncated  = steps >= max_steps
    if truncated and not terminated:
        ep_reward += failure_penalty

    return {
        'reward':         ep_reward,
        'rewards':        ep_reward,
        'steps':          steps,
        'success':        terminated,
        'found':          found,
        'targets_found':  sum(found),
        'true_positives': true_positives,
        'false_positives':false_positives,
        'trajectory':     trajectory,
    }


# ================================================================
# VISUALISATION — per episode, one panel per active agent
# ================================================================
def visualize_episode(env, agent_infos, episode_num, coverage_pct, save_dir):
    """
    agent_infos : list of (label, info_dict) for each active agent.
    """
    try:
        n_panels = len(agent_infos)
        fig, axes = plt.subplots(1, n_panels, figsize=(9 * n_panels, 9))
        if n_panels == 1:
            axes = [axes]
        fig.subplots_adjust(top=0.88, wspace=0.3)

        for ax, (label, ep_info) in zip(axes, agent_infos):
            ax.imshow(np.sum(env.current_map, axis=2),
                      cmap='YlOrRd', alpha=0.5, origin='upper')
            ax.set_xlim(-0.5, env.grid_size - 0.5)
            ax.set_ylim(-0.5, env.grid_size - 0.5)
            ax.grid(True, linestyle='-', linewidth=0.5, color='black', alpha=0.3)

            seen = {}
            for idx, (tx, ty) in enumerate(env.targets):
                seen.setdefault((tx, ty), []).append(idx)

            for (tx, ty), ch_indices in seen.items():
                all_found = all(ep_info['found'][k] for k in ch_indices)
                color     = 'lime' if all_found else 'red'
                radius    = 0.35 + 0.10 * (len(ch_indices) - 1)
                ax.add_patch(patches.Circle(
                    (ty, tx), radius, color=color, fill=True,
                    zorder=5, ec='black', lw=2))
                lbl = ','.join(str(k + 1) for k in ch_indices)
                ax.text(ty, tx, lbl, color='black',
                        ha='center', va='center', fontsize=6,
                        fontweight='bold', zorder=6)

            traj = ep_info.get('trajectory', [])
            if len(traj) > 1:
                traj_arr = np.array(traj)
                ax.plot(traj_arr[:, 1], traj_arr[:, 0], 'b-', lw=1.5,
                        alpha=0.55, zorder=3, label='Path')
                ax.plot(traj_arr[0, 1], traj_arr[0, 0], 'go', ms=11, zorder=4,
                        mec='black', mew=1.5, label='Start')
                ax.plot(traj_arr[-1, 1], traj_arr[-1, 0], 'bs', ms=11, zorder=4,
                        mec='black', mew=1.5, label='End')

            found_count = sum(ep_info['found'])
            status      = '\u2713 SUCCESS' if ep_info.get('success') else '\u2717 INCOMPLETE'
            ax.set_title(
                f"{label}\n{status}  |  Found: {found_count}/{N_TARGETS}"
                f"  |  Steps: {ep_info['steps']}",
                fontweight='bold', fontsize=10, pad=8)
            ax.invert_yaxis()
            ax.legend(loc='upper right', fontsize=8)

        fig.suptitle(
            f"Episode #{episode_num}  \u2014  Coverage: {coverage_pct}%  |  {N_TARGETS} targets",
            fontsize=14, fontweight='bold', y=0.97)

        base = os.path.join(save_dir, f"ep_{episode_num:03d}_cov{coverage_pct}pct")
        fig.savefig(base + ".png", dpi=130, bbox_inches='tight')
        plt.close(fig)

    except Exception as e:
        print(f"   WARNING: visual failed ep {episode_num}: {e}")
        plt.close('all')


# ================================================================
# SMOOTHING HELPER
# ================================================================
def smooth(values, window):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(values)]


# ================================================================
# LINE PLOTS — all agents, colour = coverage, style = agent type
# ================================================================
def plot_line_charts(all_results, save_dir, ts, window=SMOOTH_WINDOW):
    """
    all_results : dict  {agent_key: {coverage: {metric: [values]}}}
    agent_key   : 'ppo', 'dijkstra', 'drqn', 'dqn'
    """
    n_eps = N_MAPS
    x     = np.arange(1, n_eps + 1)

    active_agents = [k for k in ['ppo', 'dijkstra', 'drqn', 'dqn']
                     if k in all_results]

    agent_display = {
        'ppo':      'PPO',
        'dijkstra': 'Dijkstra',
        'drqn':     'DRQN',
        'dqn':      'DQN',
    }

    def _add_lines(ax, metric_key, transform=None):
        for cov in COVERAGES:
            col = COVERAGE_COLORS[cov]
            for agent_key in active_agents:
                res = all_results[agent_key]
                if cov not in res:
                    continue
                raw = np.array(res[cov][metric_key], dtype=float)
                if transform:
                    raw = transform(raw)
                ax.plot(x, smooth(raw, window),
                        color=col,
                        label=f'{agent_display[agent_key]} \u2013 {COVERAGE_LABELS[cov]}',
                        **LINE_STYLES[agent_key])

    # 1. Success rate
    fig, ax = plt.subplots(figsize=(14, 5))
    _add_lines(ax, 'successes')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Success Rate (smoothed)', fontsize=12)
    ax.set_title(f'Success Rate per Episode  (window={window})',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(-0.05, 1.15)
    ax.axhline(1.0, color='grey', lw=0.8, ls=':', alpha=0.5)
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9,
              edgecolor='black', ncol=len(active_agents))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, f"plot_success_{ts}.png")
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  >> Success plot : {path}")

    # 2. Found%
    fig, ax = plt.subplots(figsize=(14, 5))
    _add_lines(ax, 'targets_found', transform=lambda r: r / N_TARGETS)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Fraction of Targets Found (smoothed)', fontsize=12)
    ax.set_title(f'Found% per Episode  (window={window})',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(-0.05, 1.15)
    ax.axhline(1.0, color='grey', lw=0.8, ls=':', alpha=0.5)
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9,
              edgecolor='black', ncol=len(active_agents))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, f"plot_found_{ts}.png")
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  >> Found%  plot : {path}")

    # 3. Steps
    fig, ax = plt.subplots(figsize=(14, 5))
    _add_lines(ax, 'lengths')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Steps (smoothed)', fontsize=12)
    ax.set_title(f'Steps per Episode  (window={window})',
                 fontsize=13, fontweight='bold')
    ax.axhline(MAX_STEPS, color='grey', lw=0.8, ls=':', alpha=0.5,
               label=f'MAX_STEPS = {MAX_STEPS}')
    ax.legend(fontsize=8, loc='upper right', framealpha=0.9,
              edgecolor='black', ncol=len(active_agents))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, f"plot_steps_{ts}.png")
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  >> Steps   plot : {path}")


# ================================================================
# SUMMARY PLOT — grouped bars + box plot + stats table
# ================================================================
def plot_summary(all_results, save_dir, ts):
    """
    all_results : {agent_key: {coverage: {metric: [values]}}}
    """
    active_agents = [k for k in ['ppo', 'dijkstra', 'drqn', 'dqn']
                     if k in all_results]
    agent_display = {'ppo': 'PPO', 'dijkstra': 'Dijkstra',
                     'drqn': 'DRQN', 'dqn': 'DQN'}
    agent_colors  = {'ppo': 'steelblue', 'dijkstra': 'coral',
                     'drqn': 'mediumseagreen', 'dqn': 'mediumpurple'}

    coverages = sorted(next(iter(all_results.values())).keys())
    xlabels   = [f"{c}%" for c in coverages]
    x         = np.arange(len(coverages))
    n_agents  = len(active_agents)
    width     = 0.8 / n_agents
    offsets   = [(i - (n_agents - 1) / 2) * width for i in range(n_agents)]

    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    title_str = "UAV Coverage Generalisation — " + " vs ".join(
        agent_display[a] for a in active_agents)
    fig.suptitle(title_str, fontsize=15, fontweight='bold', y=1.01)
    fig.subplots_adjust(hspace=0.50, wspace=0.38)

    def grouped_bar(ax, metric_key, title, ylabel,
                    ylim=None, pct=False, normalise=False, show_err=False):
        for idx, agent_key in enumerate(active_agents):
            res   = all_results[agent_key]
            color = agent_colors[agent_key]
            vals  = []
            errs  = []
            for c in coverages:
                arr = np.array(res[c][metric_key], dtype=float)
                if normalise:
                    arr = arr / N_TARGETS
                vals.append(float(np.mean(arr)))
                errs.append(float(np.std(arr)))
            kw = dict(color=color, edgecolor='black', lw=0.9,
                      label=agent_display[agent_key], width=width)
            if show_err:
                kw['yerr']    = errs
                kw['capsize'] = 4
            bars = ax.bar(x + offsets[idx], vals, **kw)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + (0.02 if pct else max(abs(v) * 0.02, 0.5)),
                        f'{v:.1%}' if pct else f'{v:.1f}',
                        ha='center', fontsize=7, fontweight='bold', color=color)
        ax.set_xticks(x); ax.set_xticklabels(xlabels)
        ax.set_xlabel('Coverage level'); ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        if ylim: ax.set_ylim(*ylim)
        if pct:
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax.axhline(0, color='black', lw=0.6, ls='--')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

    grouped_bar(axes[0,0], 'successes',     'Success Rate',             'Success rate',   (0,1.18), pct=True)
    grouped_bar(axes[0,1], 'targets_found', 'Avg % Targets Found',      'Fraction found', (0,1.18), pct=True, normalise=True)
    grouped_bar(axes[0,2], 'rewards',       'Avg Reward (+/- std)',      'Reward',         show_err=True)
    grouped_bar(axes[1,0], 'lengths',       'Avg Episode Length (+/- std)', 'Steps',       show_err=True)

    # Reward box plot
    ax = axes[1,1]
    legend_handles = []
    for idx, agent_key in enumerate(active_agents):
        res   = all_results[agent_key]
        color = agent_colors[agent_key]
        pos   = x + offsets[idx]
        bp    = ax.boxplot([res[c]['rewards'] for c in coverages],
                           positions=pos, widths=width * 0.85,
                           patch_artist=True,
                           medianprops=dict(color='black', lw=2))
        for patch in bp['boxes']:
            patch.set_facecolor(color); patch.set_alpha(0.7)
        legend_handles.append(Patch(facecolor=color, label=agent_display[agent_key]))
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Coverage level'); ax.set_ylabel('Reward')
    ax.set_title('Reward Distribution', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(handles=legend_handles, fontsize=8)

    # Summary stats table
    ax = axes[1,2]
    ax.axis('off')
    row_labels = []
    for agent_key in active_agents:
        name = agent_display[agent_key]
        row_labels += [f'Success % ({name})', f'Found % ({name})',
                       f'Avg Rew ({name})', f'Avg Steps ({name})']
    table_data = []
    for c in coverages:
        col = []
        for agent_key in active_agents:
            r = all_results[agent_key][c]
            col.append(f"{np.mean(r['successes']):.1%}")
            col.append(f"{np.mean(np.array(r['targets_found']) / N_TARGETS):.1%}")
            col.append(f"{np.mean(r['rewards']):.1f}")
            col.append(f"{np.mean(r['lengths']):.1f}")
        table_data.append(col)
    tbl = ax.table(
        cellText=list(map(list, zip(*table_data))),
        rowLabels=row_labels,
        colLabels=[f"Cov={c}%" for c in coverages],
        cellLoc='center', rowLoc='right', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.1, 1.3)
    ax.set_title('Summary Statistics', fontweight='bold', pad=14)

    base = os.path.join(save_dir, f"summary_{ts}")
    fig.savefig(base + ".png", dpi=200, bbox_inches='tight')
    with PdfPages(base + ".pdf") as pdf:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  >> Summary plot : {base}.png / .pdf")


# ================================================================
# CORE TEST RUNNER
# ================================================================
def run_coverage_test(model, drqn_model, dqn_model, maps,
                      coverage_pct, save_dir, drqn_device='cpu'):
    """
    Run all active agents on every map for one coverage level.
    All agents use the exact same map + start position per episode.
    Returns dict: {agent_key: results_dict}
    """
    cov_dir = os.path.join(save_dir, f"coverage_{coverage_pct}pct")
    os.makedirs(cov_dir, exist_ok=True)

    has_drqn = drqn_model is not None
    has_dqn  = dqn_model  is not None

    results = {
        'ppo':      defaultdict(list),
        'dijkstra': defaultdict(list),
    }
    if has_drqn: results['drqn'] = defaultdict(list)
    if has_dqn:  results['dqn']  = defaultdict(list)

    print(f"\n{'─'*65}")
    print(f"  Coverage : {coverage_pct}%  |  Maps : {len(maps)}")
    print(f"  DRQN : {'enabled' if has_drqn else 'disabled'}"
          f"  |  DQN : {'enabled' if has_dqn else 'disabled'}")
    print(f"{'─'*65}")

    for i, map_array in enumerate(maps):
        # -- PPO episode ------------------------------------------------------
        env    = UAVEnv(maps, n_targets=N_TARGETS, max_steps=MAX_STEPS)
        obs, _ = env.reset(force_map=map_array)
        snapshot = env.get_snapshot()

        done, ep_reward = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, ppo_info = env.step(action)
            ep_reward += r
            done = terminated or truncated

        ppo_info['reward'] = ep_reward
        results['ppo']['rewards'].append(ep_reward)
        results['ppo']['lengths'].append(ppo_info['steps'])
        results['ppo']['successes'].append(float(ppo_info.get('success', False)))
        results['ppo']['targets_found'].append(sum(ppo_info['found']))
        results['ppo']['true_positives'].append(ppo_info['true_positives'])
        results['ppo']['false_positives'].append(ppo_info['false_positives'])

        # -- Dijkstra episode -------------------------------------------------
        dijk_info = dijkstra_oracle_episode(snapshot)
        results['dijkstra']['rewards'].append(dijk_info['reward'])
        results['dijkstra']['lengths'].append(dijk_info['steps'])
        results['dijkstra']['successes'].append(float(dijk_info['success']))
        results['dijkstra']['targets_found'].append(dijk_info['targets_found'])
        results['dijkstra']['true_positives'].append(dijk_info['true_positives'])
        results['dijkstra']['false_positives'].append(dijk_info['false_positives'])

        # -- DRQN episode -----------------------------------------------------
        drqn_info = None
        if has_drqn:
            drqn_info = run_drqn_episode(drqn_model, snapshot, device=drqn_device)
            results['drqn']['rewards'].append(drqn_info['reward'])
            results['drqn']['lengths'].append(drqn_info['steps'])
            results['drqn']['successes'].append(float(drqn_info['success']))
            results['drqn']['targets_found'].append(drqn_info['targets_found'])
            results['drqn']['true_positives'].append(drqn_info['true_positives'])
            results['drqn']['false_positives'].append(drqn_info['false_positives'])

        # -- DQN episode (same map + same start via force args) ---------------
        dqn_info = None
        if has_dqn:
            dqn_env    = UAVEnv(maps, n_targets=N_TARGETS, max_steps=MAX_STEPS)
            dqn_obs, _ = dqn_env.reset(
                force_map   = snapshot['current_map'].copy(),
                force_start = snapshot['start'],
            )
            dqn_done, dqn_reward = False, 0.0
            while not dqn_done:
                dqn_action, _ = dqn_model.predict(dqn_obs, deterministic=True)
                dqn_obs, dqn_r, dqn_term, dqn_trunc, dqn_step_info = dqn_env.step(dqn_action)
                dqn_reward += dqn_r
                dqn_done    = dqn_term or dqn_trunc
            dqn_info = {
                'reward':         dqn_reward,
                'steps':          dqn_step_info['steps'],
                'success':        dqn_step_info.get('success', False),
                'found':          dqn_step_info['found'],
                'targets_found':  sum(dqn_step_info['found']),
                'true_positives': dqn_step_info['true_positives'],
                'false_positives':dqn_step_info['false_positives'],
                'trajectory':     dqn_step_info['trajectory'],
            }
            results['dqn']['rewards'].append(dqn_reward)
            results['dqn']['lengths'].append(dqn_step_info['steps'])
            results['dqn']['successes'].append(float(dqn_step_info.get('success', False)))
            results['dqn']['targets_found'].append(sum(dqn_step_info['found']))
            results['dqn']['true_positives'].append(dqn_step_info['true_positives'])
            results['dqn']['false_positives'].append(dqn_step_info['false_positives'])

        # -- Visualise all agents side-by-side --------------------------------
        agent_infos = [('PPO Agent', ppo_info),
                       ('Dijkstra Oracle', dijk_info)]
        if drqn_info is not None:
            agent_infos.append(('DRQN Agent', drqn_info))
        if dqn_info is not None:
            agent_infos.append(('DQN Agent', dqn_info))

        visualize_episode(env, agent_infos,
                          episode_num=i + 1,
                          coverage_pct=coverage_pct,
                          save_dir=cov_dir)

        if (i + 1) % 10 == 0:
            line = (f"  [{i+1:3d}/{len(maps)}]"
                    f"  PPO  s={np.mean(results['ppo']['successes']):.1%}"
                    f"  f={np.mean(results['ppo']['targets_found']):.2f}/{N_TARGETS}"
                    f"  |  Dijk s={np.mean(results['dijkstra']['successes']):.1%}"
                    f"  f={np.mean(results['dijkstra']['targets_found']):.2f}/{N_TARGETS}")
            if has_drqn:
                line += (f"  |  DRQN s={np.mean(results['drqn']['successes']):.1%}"
                         f"  f={np.mean(results['drqn']['targets_found']):.2f}/{N_TARGETS}")
            if has_dqn:
                line += (f"  |  DQN  s={np.mean(results['dqn']['successes']):.1%}"
                         f"  f={np.mean(results['dqn']['targets_found']):.2f}/{N_TARGETS}")
            print(line)

    # Per-coverage summary
    print(f"\n  -- {coverage_pct}% coverage summary --")
    agent_display = {'ppo': 'PPO     ', 'dijkstra': 'Dijkstra',
                     'drqn': 'DRQN    ', 'dqn': 'DQN     '}
    for agent_key, res in results.items():
        print(f"     {agent_display[agent_key]}"
              f"  success={np.mean(res['successes']):.1%}"
              f"  found={np.mean(np.array(res['targets_found'])/N_TARGETS):.1%}"
              f"  reward={np.mean(res['rewards']):.2f}+/-{np.std(res['rewards']):.2f}"
              f"  steps={np.mean(res['lengths']):.1f}+/-{np.std(res['lengths']):.1f}")

    return {k: dict(v) for k, v in results.items()}


# ================================================================
# MAIN
# ================================================================
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
    drqn_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("\n" + "="*75)
    print("  UAV COVERAGE GENERALISATION — PPO | Dijkstra | DRQN | DQN")
    print("="*75)
    print(f"  PPO model   : {MODEL_PATH}")
    print(f"  DRQN model  : {DRQN_MODEL_PATH if DRQN_MODEL_PATH else 'disabled'}")
    print(f"  DQN model   : {DQN_MODEL_PATH  if DQN_MODEL_PATH  else 'disabled'}")
    print(f"  DRQN device : {drqn_device}")
    print(f"  N Targets   : {N_TARGETS} (fixed)")
    print(f"  Coverages   : {COVERAGES}")
    print(f"  Maps/config : {N_MAPS}")
    print(f"  Max steps   : {MAX_STEPS}")
    print(f"  Smooth win  : {SMOOTH_WINDOW}")
    print(f"  Save dir    : {SAVE_DIR}")
    print("="*75)

    # -- Load PPO -------------------------------------------------------------
    print(f"\n  Loading PPO model: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"PPO model not found: '{MODEL_PATH}'\n"
                                f"  CWD: {os.getcwd()}")
    ppo_model = PPO.load(MODEL_PATH)
    print("  PPO model loaded.")

    # -- Load DRQN ------------------------------------------------------------
    drqn_model = None
    if DRQN_MODEL_PATH is not None:
        print(f"\n  Loading DRQN model: {DRQN_MODEL_PATH}")
        try:
            drqn_model = load_drqn_model(
                DRQN_MODEL_PATH,
                obs_dim=DRQN_OBS_DIM,
                n_actions=DRQN_N_ACTIONS,
                device=drqn_device,
            )
            print(f"  DRQN model loaded  (device={drqn_device}).")
        except Exception:
            import traceback
            print("\n  ERROR loading DRQN model:")
            traceback.print_exc()
            raise

    # -- Load DQN -------------------------------------------------------------
    dqn_model = None
    if DQN_MODEL_PATH is not None:
        print(f"\n  Loading DQN model: {DQN_MODEL_PATH}")
        if not os.path.exists(DQN_MODEL_PATH):
            raise FileNotFoundError(f"DQN model not found: '{DQN_MODEL_PATH}'\n"
                                    f"  CWD: {os.getcwd()}")
        try:
            dqn_model = DQN.load(DQN_MODEL_PATH)
            print("  DQN model loaded.")
        except Exception:
            import traceback
            print("\n  ERROR loading DQN model:")
            traceback.print_exc()
            raise

    # -- Load maps ------------------------------------------------------------
    print()
    loaded_maps = {}
    for cov in COVERAGES:
        fpath = COVERAGE_MAP_FILES[cov]
        print(f"  {cov}%: {fpath}")
        maps = load_maps(fpath, n_channels=N_TARGETS, max_maps=N_MAPS)
        if len(maps) < N_MAPS:
            print(f"  WARNING: only {len(maps)} maps for {cov}% "
                  f"(expected {N_MAPS}). Testing all {len(maps)}.")
        if maps:
            loaded_maps[cov] = maps
        else:
            print(f"  ERROR: no maps loaded for {cov}% — skipping.")

    if not loaded_maps:
        raise RuntimeError("No maps loaded — check map file paths.")

    # -- Run all agents per coverage ------------------------------------------
    # all_results[agent_key][coverage] = {metric: [values]}
    all_results = {}

    for cov in COVERAGES:
        if cov not in loaded_maps:
            continue
        cov_results = run_coverage_test(
            model       = ppo_model,
            drqn_model  = drqn_model,
            dqn_model   = dqn_model,
            maps        = loaded_maps[cov],
            coverage_pct= cov,
            save_dir    = SAVE_DIR,
            drqn_device = drqn_device,
        )
        # Transpose from {agent: {cov: data}} stored per-call
        # into all_results[agent][cov] = data
        for agent_key, res in cov_results.items():
            all_results.setdefault(agent_key, {})[cov] = res

    # -- Line plots -----------------------------------------------------------
    print("\n  Generating line plots...")
    plot_line_charts(all_results, SAVE_DIR, ts, window=SMOOTH_WINDOW)

    # -- Summary plot ---------------------------------------------------------
    print("  Generating summary plot...")
    plot_summary(all_results, SAVE_DIR, ts)

    # -- Save JSON ------------------------------------------------------------
    combined = {}
    for agent_key, cov_dict in all_results.items():
        combined[agent_key] = {
            str(c): {k: [float(x) for x in v] for k, v in r.items()}
            for c, r in cov_dict.items()
        }
    json_path = os.path.join(SAVE_DIR, f"results_{ts}.json")
    with open(json_path, 'w') as f:
        json.dump(combined, f, indent=2)
    print(f"  >> JSON results : {json_path}")

    # -- Final summary table --------------------------------------------------
    active_agents  = [k for k in ['ppo', 'dijkstra', 'drqn', 'dqn'] if k in all_results]
    agent_display  = {'ppo': 'PPO', 'dijkstra': 'Dijkstra',
                      'drqn': 'DRQN', 'dqn': 'DQN'}

    print("\n" + "="*85)
    print("  FINAL SUMMARY")
    print("="*85)
    print(f"  {'Coverage':>10}  {'Method':>10}  {'Success':>9}  "
          f"{'Found%':>8}  {'Avg Steps':>10}")
    print("  " + "-" * 60)

    for cov in COVERAGES:
        if cov not in loaded_maps:
            continue
        flag = "  <- trained" if cov == 15 else ""
        for agent_key in active_agents:
            if cov not in all_results.get(agent_key, {}):
                continue
            res = all_results[agent_key][cov]
            print(f"  {cov:>9}%   "
                  f"{agent_display[agent_key]:>10}   "
                  f"{np.mean(res['successes']):>7.1%}   "
                  f"{np.mean(np.array(res['targets_found']) / N_TARGETS):>6.1%}   "
                  f"{np.mean(res['lengths']):>8.1f}"
                  + (flag if agent_key == 'ppo' else ""))
        print("  " + "-" * 60)

    print("="*85)
    print(f"\n  All outputs saved to: {SAVE_DIR}/")
    print("="*85 + "\n")


if __name__ == "__main__":
    main()