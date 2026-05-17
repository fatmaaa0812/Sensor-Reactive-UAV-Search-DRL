"""
Script: Target Count Testing

This script evaluates the trained models under different numbers of targets.

Important:
    Before running this script, update the model paths below according to your local
    repository location.

Example:
    PPO_MODEL_PATH = "../Models/ppo_model.zip"
    DQN_MODEL_PATH = "../Models/dqn_model.zip"
    DRQN_MODEL_PATH = "../Models/drqn_model.zip"

If the paths are incorrect, the models will not load.
"""

import heapq
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime

import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from stable_baselines3 import PPO, DQN

import torch
import torch.nn as nn


# ================================================================
# DETECTION THRESHOLD
# ================================================================
DETECTION_BASE = 0.1843   # = P_T_MIN * 0.95

def get_threshold(n_active):
    return DETECTION_BASE / n_active


# ================================================================
# DRQN NETWORK — matches training architecture EXACTLY
#
# From training code (DRQNNetwork in drqn_agent.py):
#   encoder : Linear(obs_dim→hidden_dim) → ReLU → Linear→ReLU
#   lstm    : LSTM(hidden_dim → lstm_hidden, batch_first=True)
#   q_head  : Linear(lstm_hidden → n_actions)   ← single Linear, NOT Sequential
#
# The original testing file had q_head as nn.Sequential (2 layers),
# causing key mismatch:
#   saved:    q_head.weight / q_head.bias
#   expected: q_head.0.weight / q_head.2.weight
# Fixed by matching the single nn.Linear used during training.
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
def load_maps(filepath, n_channels, shuffle=True, seed=42):
    if not os.path.exists(filepath):
        print(f"  WARNING: file not found: {filepath}")
        return []

    random.seed(seed)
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

    if shuffle:
        random.shuffle(all_maps)

    print(f"  Loaded {len(all_maps)} maps  ({n_channels} channels each)")
    return all_maps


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


def dijkstra_oracle_episode(env_snapshot):
    grid_size        = env_snapshot['grid_size']
    start            = env_snapshot['start']
    targets          = env_snapshot['targets']
    n_targets        = env_snapshot['n_targets']
    max_steps        = env_snapshot['max_steps']
    current_map      = env_snapshot['current_map']
    cell_to_channels = env_snapshot['cell_to_channels']

    unique_cells = list(dict.fromkeys(targets))

    unvisited = list(unique_cells)
    tour      = []
    pos       = start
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

    found            = [False] * n_targets
    active_channels  = [True]  * n_targets
    visit_count      = np.zeros((grid_size, grid_size), dtype=int)
    true_positives   = 0
    false_positives  = 0
    ep_reward        = 0.0
    steps            = 0
    last_dx          = 0
    last_dy          = 0

    active_map = current_map.copy()
    visit_count[start[0], start[1]] = 1

    def get_sensor(x, y):
        vals = [active_map[x, y, k]
                for k in range(n_targets) if active_channels[k]]
        return float(np.mean(vals)) if vals else 0.0

    prev_sensor = get_sensor(start[0], start[1])
    path_steps  = full_path[1:]

    for step_idx, (nx, ny) in enumerate(path_steps):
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
            if dot > 0:
                ep_reward += momentum_bonus
            elif dot < 0:
                ep_reward += momentum_penalty_val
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

        ep_reward += target_reward * newly_found
        ep_reward += sensor_improvement_multiplier * (new_sensor - prev_sensor)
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
        'steps':          steps,
        'success':        terminated,
        'found':          found,
        'targets_found':  sum(found),
        'true_positives': true_positives,
        'false_positives':false_positives,
        'trajectory':     full_path[:steps + 1],
    }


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

        self.steps               = 0
        self.trajectory          = [(self.agent_x, self.agent_y)]
        self.visit_count[self.agent_x, self.agent_y] = 1
        self.prev_sensor_reading = self._get_sensor_reading(
            self.agent_x, self.agent_y)

        return self._get_obs(), {}

    def get_dijkstra_snapshot(self):
        return {
            'grid_size':        self.grid_size,
            'start':            (self.agent_x, self.agent_y),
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
# DRQN EPISODE RUNNER
# ================================================================
def run_drqn_episode(drqn_model, env_snapshot, device='cpu'):
    """
    Replay an episode using the DRQN model on the exact same
    map and start position captured from the PPO env.
    """
    grid_size        = env_snapshot['grid_size']
    start            = env_snapshot['start']
    n_targets        = env_snapshot['n_targets']
    max_steps        = env_snapshot['max_steps']
    current_map      = env_snapshot['current_map']
    cell_to_channels = env_snapshot['cell_to_channels']

    found           = [False] * n_targets
    active_channels = [True]  * n_targets
    active_map      = current_map.copy()
    visit_count     = np.zeros((grid_size, grid_size), dtype=int)
    visit_clip      = 5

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
                if dot > 0:
                    reward += momentum_bonus
                elif dot < 0:
                    reward += momentum_penalty_val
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
        'steps':          steps,
        'success':        terminated,
        'found':          found,
        'targets_found':  sum(found),
        'true_positives': true_positives,
        'false_positives':false_positives,
        'trajectory':     trajectory,
    }


# ================================================================
# VISUALISATION — single episode
# ================================================================
def visualize_episode(env, info, dijk_info, drqn_info, dqn_info,
                      episode_num, n_targets, save_dir):
    try:
        agents = [(info, 'PPO Agent'),
                  (dijk_info, 'Dijkstra Oracle (knows targets)')]
        if drqn_info is not None:
            agents.append((drqn_info, 'DRQN Agent'))
        if dqn_info is not None:
            agents.append((dqn_info, 'DQN Agent'))

        n_panels = len(agents)
        fig, axes = plt.subplots(1, n_panels, figsize=(9 * n_panels, 9))
        if n_panels == 1:
            axes = [axes]
        fig.subplots_adjust(top=0.88, wspace=0.3)

        for ax, (ep_info, label) in zip(axes, agents):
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
                traj = np.array(traj)
                ax.plot(traj[:, 1], traj[:, 0], 'b-', lw=1.5,
                        alpha=0.55, zorder=3, label='Path')
                ax.plot(traj[0, 1], traj[0, 0], 'go', ms=11, zorder=4,
                        mec='black', mew=1.5, label='Start')
                ax.plot(traj[-1, 1], traj[-1, 0], 'bs', ms=11, zorder=4,
                        mec='black', mew=1.5, label='End')

            found_count = sum(ep_info['found'])
            status      = '\u2713 SUCCESS' if ep_info.get('success') else '\u2717 INCOMPLETE'
            ax.set_title(
                f"{label}\n{status}  |  Found: {found_count}/{n_targets}"
                f"  |  Steps: {ep_info['steps']}",
                fontweight='bold', fontsize=10, pad=8)
            ax.invert_yaxis()
            ax.legend(loc='upper right', fontsize=8)

        fig.suptitle(f"Episode #{episode_num}  \u2014  {n_targets} targets",
                     fontsize=14, fontweight='bold', y=0.97)

        base = os.path.join(save_dir, f"ep_{episode_num:03d}_t{n_targets}")
        fig.savefig(base + ".png", dpi=130, bbox_inches='tight')
        with PdfPages(base + ".pdf") as pdf:
            pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    except Exception as e:
        print(f"   WARNING: visual failed ep {episode_num}: {e}")
        plt.close('all')


# ================================================================
# SUMMARY PLOT
# ================================================================
def plot_summary(all_results, all_dijk_results, all_drqn_results,
                 all_dqn_results, trained_n, save_dir, ts):
    target_counts = sorted(all_results.keys())
    xlabels = [str(t) for t in target_counts]
    x       = np.arange(len(target_counts))

    agents = [('PPO',      all_results,      'steelblue')]
    agents.append(('Dijkstra', all_dijk_results, 'coral'))
    if all_drqn_results:
        agents.append(('DRQN', all_drqn_results, 'mediumseagreen'))
    if all_dqn_results:
        agents.append(('DQN',  all_dqn_results,  'mediumpurple'))

    n_agents = len(agents)
    width    = 0.8 / n_agents
    offsets  = [(i - (n_agents - 1) / 2) * width for i in range(n_agents)]

    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    title_str = "UAV Generalisation — " + " vs ".join(a[0] for a in agents)
    fig.suptitle(title_str, fontsize=15, fontweight='bold', y=1.01)
    fig.subplots_adjust(hspace=0.50, wspace=0.38)

    def grouped_bar(ax, data_list, title, ylabel, ylim=None, pct=False, errs=None):
        for idx, ((name, _, color), vals) in enumerate(zip(agents, data_list)):
            kw = dict(color=color, edgecolor='black', lw=0.9, label=name, width=width)
            if errs and errs[idx] is not None:
                kw['yerr'] = errs[idx]
                kw['capsize'] = 4
            bars = ax.bar(x + offsets[idx], vals, **kw)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + (0.02 if pct else max(abs(v) * 0.02, 0.5)),
                        f'{v:.1%}' if pct else f'{v:.1f}',
                        ha='center', fontsize=7, fontweight='bold', color=color)
        ax.set_xticks(x); ax.set_xticklabels(xlabels)
        ax.set_xlabel('Number of targets'); ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        if ylim: ax.set_ylim(*ylim)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax.axhline(0, color='black', lw=0.6, ls='--')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

    def metric(results, key, n=None):
        if not results: return [0.0] * len(target_counts)
        if n: return [np.mean(np.array(results[t][key]) / t) for t in target_counts]
        return [np.mean(results[t][key]) for t in target_counts]

    def std_metric(results, key):
        if not results: return None
        return [np.std(results[t][key]) for t in target_counts]

    succ = [metric(r, 'successes')             for _, r, _ in agents]
    fnd  = [metric(r, 'targets_found', n=True) for _, r, _ in agents]
    avgr = [metric(r, 'rewards')               for _, r, _ in agents]
    avgl = [metric(r, 'lengths')               for _, r, _ in agents]
    stdr = [std_metric(r, 'rewards')           for _, r, _ in agents]
    stdl = [std_metric(r, 'lengths')           for _, r, _ in agents]

    grouped_bar(axes[0,0], succ, 'Success Rate',                'Success rate',   (0, 1.18), pct=True)
    grouped_bar(axes[0,1], fnd,  'Avg % Targets Found',         'Fraction found', (0, 1.18), pct=True)
    grouped_bar(axes[0,2], avgr, 'Avg Reward (+/- std)',        'Reward',         errs=stdr)
    grouped_bar(axes[1,0], avgl, 'Avg Episode Length (+/- std)','Steps',          errs=stdl)

    ax = axes[1,1]
    from matplotlib.patches import Patch
    legend_handles = []
    for idx, (name, results, color) in enumerate(agents):
        if not results: continue
        pos = x + offsets[idx]
        bp  = ax.boxplot([results[t]['rewards'] for t in target_counts],
                         positions=pos, widths=width * 0.85,
                         patch_artist=True,
                         medianprops=dict(color='black', lw=2))
        for patch in bp['boxes']:
            patch.set_facecolor(color); patch.set_alpha(0.7)
        legend_handles.append(Patch(facecolor=color, label=name))
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Number of targets'); ax.set_ylabel('Reward')
    ax.set_title('Reward Distribution', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(handles=legend_handles, fontsize=8)

    ax = axes[1,2]
    ax.axis('off')
    row_labels = []
    for name, _, _ in agents:
        row_labels += [f'Success % ({name})', f'Found % ({name})',
                       f'Avg Rew ({name})', f'Avg Steps ({name})']
    table_data = []
    for t in target_counts:
        col = []
        for name, results, _ in agents:
            r = results.get(t, {}) if results else {}
            col.append(f"{np.mean(r['successes']):.1%}"                  if r else 'N/A')
            col.append(f"{np.mean(np.array(r['targets_found'])/t):.1%}" if r else 'N/A')
            col.append(f"{np.mean(r['rewards']):.1f}"                   if r else 'N/A')
            col.append(f"{np.mean(r['lengths']):.1f}"                   if r else 'N/A')
        table_data.append(col)
    tbl = ax.table(
        cellText=list(map(list, zip(*table_data))),
        rowLabels=row_labels,
        colLabels=[f"T={t}" for t in target_counts],
        cellLoc='center', rowLoc='right', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.1, 1.35)
    ax.set_title('Summary Statistics', fontweight='bold', pad=14)

    base = os.path.join(save_dir, f"summary_{ts}")
    fig.savefig(base + ".png", dpi=200, bbox_inches='tight')
    with PdfPages(base + ".pdf") as pdf:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print(f"\n>> Summary plot: {base}.png / .pdf")


# ================================================================
# RUN TEST
# ================================================================
def run_test(model, drqn_model, dqn_model, maps, n_targets, n_test,
             max_steps, save_dir, drqn_device='cpu'):
    target_dir = os.path.join(save_dir, f"targets_{n_targets}")
    os.makedirs(target_dir, exist_ok=True)

    ppo_results  = defaultdict(list)
    dijk_results = defaultdict(list)
    drqn_results = defaultdict(list) if drqn_model is not None else None
    dqn_results  = defaultdict(list) if dqn_model  is not None else None

    has_drqn = drqn_model is not None
    has_dqn  = dqn_model  is not None

    print(f"\n{'─'*65}")
    print(f"  Target count : {n_targets}  |  Episodes : {n_test}"
          f"  |  Maps available : {len(maps)}")
    print(f"  Start rule   : combined map probability < 0.09")
    print(f"  DRQN         : {'enabled' if has_drqn else 'disabled'}")
    print(f"  DQN          : {'enabled' if has_dqn  else 'disabled'}")
    print(f"{'─'*65}")

    for i in range(n_test):
        # -- PPO episode ------------------------------------------------------
        env    = UAVEnv(maps, n_targets=n_targets, max_steps=max_steps)
        obs, _ = env.reset()
        dijk_snapshot = env.get_dijkstra_snapshot()

        done, ep_reward = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            ep_reward += r
            done = terminated or truncated

        ppo_results['rewards'].append(ep_reward)
        ppo_results['lengths'].append(info['steps'])
        ppo_results['successes'].append(float(info.get('success', False)))
        ppo_results['targets_found'].append(sum(info['found']))
        ppo_results['true_positives'].append(info['true_positives'])
        ppo_results['false_positives'].append(info['false_positives'])

        # -- Dijkstra episode -------------------------------------------------
        dijk_info = dijkstra_oracle_episode(dijk_snapshot)

        dijk_results['rewards'].append(dijk_info['reward'])
        dijk_results['lengths'].append(dijk_info['steps'])
        dijk_results['successes'].append(float(dijk_info['success']))
        dijk_results['targets_found'].append(dijk_info['targets_found'])
        dijk_results['true_positives'].append(dijk_info['true_positives'])
        dijk_results['false_positives'].append(dijk_info['false_positives'])

        # -- DRQN episode (same map + same start) -----------------------------
        drqn_info = None
        if has_drqn:
            drqn_info = run_drqn_episode(drqn_model, dijk_snapshot,
                                         device=drqn_device)
            drqn_results['rewards'].append(drqn_info['reward'])
            drqn_results['lengths'].append(drqn_info['steps'])
            drqn_results['successes'].append(float(drqn_info['success']))
            drqn_results['targets_found'].append(drqn_info['targets_found'])
            drqn_results['true_positives'].append(drqn_info['true_positives'])
            drqn_results['false_positives'].append(drqn_info['false_positives'])

        # -- DQN episode (same map + same start) ------------------------------
        dqn_info = None
        if has_dqn:
            dqn_env    = UAVEnv(maps, n_targets=n_targets, max_steps=max_steps)
            dqn_obs, _ = dqn_env.reset(
                force_map   = dijk_snapshot['current_map'].copy(),
                force_start = dijk_snapshot['start'],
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
            dqn_results['rewards'].append(dqn_reward)
            dqn_results['lengths'].append(dqn_step_info['steps'])
            dqn_results['successes'].append(float(dqn_step_info.get('success', False)))
            dqn_results['targets_found'].append(sum(dqn_step_info['found']))
            dqn_results['true_positives'].append(dqn_step_info['true_positives'])
            dqn_results['false_positives'].append(dqn_step_info['false_positives'])

        # -- Visualise --------------------------------------------------------
        visualize_episode(env, info, dijk_info, drqn_info, dqn_info,
                          episode_num=i + 1,
                          n_targets=n_targets,
                          save_dir=target_dir)

        if (i + 1) % 10 == 0:
            extra = ""
            if has_drqn:
                extra += (f"  |  DRQN success={np.mean(drqn_results['successes']):.1%}"
                          f"  found={np.mean(drqn_results['targets_found']):.2f}/{n_targets}"
                          f"  rew={np.mean(drqn_results['rewards']):.1f}")
            if has_dqn:
                extra += (f"  |  DQN  success={np.mean(dqn_results['successes']):.1%}"
                          f"  found={np.mean(dqn_results['targets_found']):.2f}/{n_targets}"
                          f"  rew={np.mean(dqn_results['rewards']):.1f}")
            print(f"  [{i+1:3d}/{n_test}]  "
                  f"PPO  success={np.mean(ppo_results['successes']):.1%}  "
                  f"found={np.mean(ppo_results['targets_found']):.2f}/{n_targets}  "
                  f"rew={np.mean(ppo_results['rewards']):.1f}  |  "
                  f"Dijk success={np.mean(dijk_results['successes']):.1%}  "
                  f"found={np.mean(dijk_results['targets_found']):.2f}/{n_targets}  "
                  f"rew={np.mean(dijk_results['rewards']):.1f}"
                  f"{extra}")

    def _pct(vals, n): return np.mean(np.array(vals) / n)

    print(f"\n  -- Results for {n_targets} targets --")
    header_agents = ['PPO Agent', 'Dijkstra Oracle']
    if has_drqn: header_agents.append('DRQN Agent')
    if has_dqn:  header_agents.append('DQN Agent')
    print(f"  {'Metric':<22}  " + "  ".join(f"{a:>16}" for a in header_agents))
    print(f"  {'─' * (22 + 20 * len(header_agents))}")

    result_sets = [ppo_results, dijk_results]
    if has_drqn: result_sets.append(drqn_results)
    if has_dqn:  result_sets.append(dqn_results)

    def row(label, fn):
        vals = [fn(r) for r in result_sets]
        return f"  {label:<22}  " + "  ".join(f"{v:>16}" for v in vals)

    print(row('Success rate',    lambda r: f"{np.mean(r['successes']):.1%}"))
    print(row('Targets found %', lambda r: f"{_pct(r['targets_found'], n_targets):.1%}"))
    print(row('Avg reward',      lambda r: f"{np.mean(r['rewards']):.2f}"))
    print(row('Reward std',      lambda r: f"{np.std(r['rewards']):.2f}"))
    print(row('Avg steps',       lambda r: f"{np.mean(r['lengths']):.1f}"))
    print(row('Steps std',       lambda r: f"{np.std(r['lengths']):.1f}"))
    print(row('True positives',  lambda r: f"{sum(r['true_positives']):d}"))
    print(row('False positives', lambda r: f"{sum(r['false_positives']):d}"))

    return (dict(ppo_results), dict(dijk_results),
            dict(drqn_results) if has_drqn else None,
            dict(dqn_results)  if has_dqn  else None)


# ================================================================
# MAIN
# ================================================================
def main():
    # ============================================================
    # HARDCODED PARAMETERS — change these as needed
    # ============================================================
    ppo_model_path  = "../Models/ppo_model_20260310_191924.zip"
    drqn_model_path = "../Models/drqn_model_final_20260311_225342.pt"  # set to None to disable
    dqn_model_path  = "../Models/dqn_model_20260308_010924.zip"  # set to None to disable

    # DRQN architecture — must match training
    drqn_obs_dim     = 4
    drqn_n_actions   = 8
    drqn_hidden_dim  = 64
    drqn_lstm_hidden = 64

    map_3_file  = "./Prob_Maps/probmap_15x15_3targets_100_enh.txt"
    map_5_file  = "./Prob_Maps/probmap_15x15_5targets_100_enh.txt"
    map_8_file  = "./Prob_Maps/probmap_15x15_8targets_100_enh.txt"
    map_12_file = "./Prob_Maps/probmap_15x15_12targets_100_enh.txt"

    trained_on            = 3
    target_counts         = [3, 5, 8, 12]
    num_episodes          = 100
    max_steps_per_episode = 100
    output_dir            = "generalization_results_4benchmarks_enh_newdrqn"
    random_seed           = 42
    drqn_device           = 'cuda' if torch.cuda.is_available() else 'cpu'
    # ============================================================

    random.seed(random_seed)
    np.random.seed(random_seed)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)

    map_files = {3: map_3_file, 5: map_5_file, 8: map_8_file, 12: map_12_file}

    print("\n" + "="*80)
    print("  UAV GENERALISATION TESTER — PPO | Dijkstra | DRQN | DQN")
    print("="*80)
    print(f"  PPO model  : {ppo_model_path}")
    print(f"  DRQN model : {drqn_model_path if drqn_model_path else 'disabled'}")
    print(f"  DQN model  : {dqn_model_path  if dqn_model_path  else 'disabled'}")
    print(f"  DRQN device: {drqn_device}")
    print(f"  Trained on : {trained_on} targets")
    print(f"  Test counts: {target_counts}")
    print(f"  Episodes   : {num_episodes} per config")
    print(f"  Max steps  : {max_steps_per_episode}")
    print(f"  Save dir   : {output_dir}")
    print(f"  Seed       : {random_seed}")
    print("="*80)

    # -- Load PPO model -------------------------------------------------------
    print(f"\n  Loading PPO model: {ppo_model_path}")
    if not os.path.exists(ppo_model_path):
        raise FileNotFoundError(f"PPO model not found: '{ppo_model_path}'\n"
                                f"  CWD: {os.getcwd()}")
    ppo_model = PPO.load(ppo_model_path)
    print("  PPO model loaded.")

    # -- Load DRQN model ------------------------------------------------------
    drqn_model = None
    if drqn_model_path is not None:
        print(f"\n  Loading DRQN model: {drqn_model_path}")
        if not os.path.exists(drqn_model_path):
            raise FileNotFoundError(f"DRQN model not found: '{drqn_model_path}'\n"
                                    f"  CWD: {os.getcwd()}")
        try:
            drqn_model = load_drqn_model(
                drqn_model_path,
                obs_dim=drqn_obs_dim,
                n_actions=drqn_n_actions,
                device=drqn_device,
            )
            print(f"  DRQN model loaded  (device={drqn_device}).")
        except Exception:
            import traceback
            print("\n  ERROR loading DRQN model:")
            traceback.print_exc()
            raise

    # -- Load DQN model -------------------------------------------------------
    dqn_model = None
    if dqn_model_path is not None:
        print(f"\n  Loading DQN model: {dqn_model_path}")
        if not os.path.exists(dqn_model_path):
            raise FileNotFoundError(f"DQN model not found: '{dqn_model_path}'\n"
                                    f"  CWD: {os.getcwd()}")
        try:
            dqn_model = DQN.load(dqn_model_path)
            print("  DQN model loaded.")
        except Exception:
            import traceback
            print("\n  ERROR loading DQN model:")
            traceback.print_exc()
            raise

    # -- Load maps ------------------------------------------------------------
    print()
    loaded_maps = {}
    for n in target_counts:
        fpath = map_files.get(n)
        if not fpath:
            print(f"  WARNING: no map file for T={n}, skipping.")
            continue
        print(f"  T={n}: {fpath}")
        maps = load_maps(fpath, n_channels=n, shuffle=True, seed=random_seed)
        if maps:
            loaded_maps[n] = maps
        else:
            print(f"  WARNING: no valid maps loaded for T={n}, skipping.")

    if not loaded_maps:
        raise RuntimeError("No maps loaded — check your map file paths.")

    print(f"\n  Detection: DETECTION_BASE={DETECTION_BASE}  threshold = DETECTION_BASE / n_active")
    print(f"  Examples: n=1 -> {get_threshold(1):.4f}  n=3 -> {get_threshold(3):.4f}"
          f"  n=5 -> {get_threshold(5):.4f}  n=8 -> {get_threshold(8):.4f}"
          f"  n=12 -> {get_threshold(12):.4f}")

    # -- Run tests ------------------------------------------------------------
    all_ppo_results  = {}
    all_dijk_results = {}
    all_drqn_results = {} if drqn_model is not None else None
    all_dqn_results  = {} if dqn_model  is not None else None

    for n in sorted(loaded_maps):
        ppo_r, dijk_r, drqn_r, dqn_r = run_test(
            model       = ppo_model,
            drqn_model  = drqn_model,
            dqn_model   = dqn_model,
            maps        = loaded_maps[n],
            n_targets   = n,
            n_test      = num_episodes,
            max_steps   = max_steps_per_episode,
            save_dir    = output_dir,
            drqn_device = drqn_device,
        )
        all_ppo_results[n]  = ppo_r
        all_dijk_results[n] = dijk_r
        if drqn_r is not None and all_drqn_results is not None:
            all_drqn_results[n] = drqn_r
        if dqn_r is not None and all_dqn_results is not None:
            all_dqn_results[n] = dqn_r

    # -- Summary plot ---------------------------------------------------------
    plot_summary(all_ppo_results, all_dijk_results,
                 all_drqn_results, all_dqn_results,
                 trained_on, output_dir, ts)

    # -- JSON -----------------------------------------------------------------
    json_path = os.path.join(output_dir, f"results_{ts}.json")
    combined  = {}
    for t in all_ppo_results:
        entry = {
            'ppo':      {k: [float(x) for x in v] for k, v in all_ppo_results[t].items()},
            'dijkstra': {k: [float(x) for x in v] for k, v in all_dijk_results[t].items()},
        }
        if all_drqn_results and t in all_drqn_results:
            entry['drqn'] = {k: [float(x) for x in v] for k, v in all_drqn_results[t].items()}
        if all_dqn_results and t in all_dqn_results:
            entry['dqn']  = {k: [float(x) for x in v] for k, v in all_dqn_results[t].items()}
        combined[str(t)] = entry

    with open(json_path, 'w') as f:
        json.dump(combined, f, indent=2)
    print(f">> JSON results: {json_path}")

    # -- Final comparison table -----------------------------------------------
    print("\n" + "="*95)
    print("  FINAL SUMMARY — PPO vs Dijkstra Oracle vs DRQN vs DQN")
    print("="*95)
    print(f"  {'T':>4}  {'Agent':<20}  {'Success':>9}  {'Found%':>8}  {'Avg Rew':>10}  {'Avg Steps':>10}")
    print("  " + "-" * 72)

    for t in sorted(all_ppo_results):
        flag = "  <- trained" if t == trained_on else ""
        result_rows = [('PPO Agent',       all_ppo_results[t]),
                       ('Dijkstra Oracle', all_dijk_results[t])]
        if all_drqn_results and t in all_drqn_results:
            result_rows.append(('DRQN Agent', all_drqn_results[t]))
        if all_dqn_results and t in all_dqn_results:
            result_rows.append(('DQN Agent',  all_dqn_results[t]))

        for name, r in result_rows:
            print(f"  {t:>4}  {name:<20}  "
                  f"{np.mean(r['successes']):>8.1%}   "
                  f"{np.mean(np.array(r['targets_found'])/t):>7.1%}   "
                  f"{np.mean(r['rewards']):>9.2f}   "
                  f"{np.mean(r['lengths']):>8.1f}"
                  f"{flag if name == 'PPO Agent' else ''}")
        print("  " + "-" * 72)

    print("="*95)
    print(f"\n  All outputs saved to: {output_dir}/")
    print("="*95 + "\n")


if __name__ == "__main__":
    main()