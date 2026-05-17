import matplotlib
matplotlib.use('Agg')

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from collections import deque
import random
import os
from datetime import datetime
import json
import re


# ============================================
# HELPER FUNCTION
# ============================================
def load_probability_maps(filepath, train_ratio=0.95, shuffle=True):
    """Load probability maps from file and split into train/test sets."""

    with open(filepath, 'r') as f:
        content = f.read()

    map_blocks = content.split("=" * 80)
    all_maps = []

    for block in map_blocks:
        block = block.strip()
        if not block:
            continue

        lines = block.split('\n')
        channel_starts = []
        for i, line in enumerate(lines):
            if re.match(r'Channel \d+', line):
                channel_starts.append(i)

        if len(channel_starts) < 3:
            continue

        channels = []
        for ch_idx in range(3):
            start_idx = channel_starts[ch_idx] + 1
            if ch_idx + 1 < len(channel_starts):
                end_idx = channel_starts[ch_idx + 1]
            else:
                end_idx = len(lines)

            channel_lines = lines[start_idx:end_idx]
            channel_lines = [l.strip() for l in channel_lines if l.strip()]

            if len(channel_lines) < 15:
                break

            channel_data = []
            for row_line in channel_lines[:15]:
                values = row_line.split()
                if len(values) == 15:
                    row = [float(v) for v in values]
                    channel_data.append(row)

            if len(channel_data) == 15:
                channels.append(np.array(channel_data))

        if len(channels) == 3:
            prob_map = np.stack(channels, axis=2)
            all_maps.append(prob_map)

    if shuffle:
        random.shuffle(all_maps)

    split_idx = int(len(all_maps) * train_ratio)
    training_maps = all_maps[:split_idx]
    testing_maps = all_maps[split_idx:]

    return training_maps, testing_maps


# ============================================================
# DETECTION THRESHOLD — identical to DQN script
# ============================================================
DETECTION_BASE = 0.1843

def get_threshold(n_active):
    return DETECTION_BASE / n_active



class YourUAVEnv(gym.Env):
    """
    UAV search environment on a 15x15 probabilistic grid.

    ── OBSERVATION SPACE (4 dimensions, all in [0,1]) ──────────────────────
    [0] norm_x      : agent row / 14
    [1] norm_y      : agent col / 14
    [2] visit_norm  : clipped visit count / visit_clip
    [3] sensor      : mean( channel_k[x,y] for active k )

    The agent receives explicit information about whether a cell has been
    visited (visit_norm), but not the number of remaining targets. Revisits
    are discouraged both by the revisit penalty and by the visit_norm signal,
    giving the agent a direct indication of past occupancy.

    ── REWARD COMPONENTS (unchanged) ──────────────────────────────────────
    step_penalty                 = -0.5
    boundary_penalty             = -1.0
    revisit_penalty              = -0.3
    target_reward                = +15.0 per target
    sensor_improvement_multiplier = 100.0 * Δsensor
    failure_penalty              = -20.0 (if truncated)
    momentum shaping:
        dot product of consecutive moves > 0 → +0.10
        dot product < 0 → -0.20
    """

    def __init__(
        self,
        probability_maps=None,
        max_steps=100,
        start_prob_threshold=0.05,
        visit_clip=5,
        momentum_bonus=0.10,
        momentum_penalty=-0.20,
    ):
        super().__init__()

        self.probability_maps     = probability_maps if probability_maps is not None else []
        self.max_steps            = max_steps
        self.start_prob_threshold = start_prob_threshold
        self.visit_clip           = visit_clip
        self.momentum_bonus       = momentum_bonus
        self.momentum_penalty     = momentum_penalty

        self.grid_size = 15
        self.n_targets = 3

        self.action_space      = gym.spaces.Discrete(8)
        # Observation: [norm_x, norm_y, visit_norm, sensor]
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Reward parameters
        self.step_penalty                 = -0.5
        self.boundary_penalty             = -1.0
        self.target_reward                = 15.0
        self.revisit_penalty              = -0.3
        self.sensor_improvement_multiplier = 100.0
        self.failure_penalty              = -20.0

        self.steps       = 0
        self.trajectory  = []
        self.true_positives  = 0
        self.false_positives = 0
        self.last_dx = 0
        self.last_dy = 0


    # ── Reset ────────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None, force_map=None):
        super().reset(seed=seed)

        if force_map is not None:
            self.current_map = force_map
        elif self.probability_maps:
            self.current_map = random.choice(self.probability_maps)
        else:
            self.current_map = np.random.rand(
                self.grid_size, self.grid_size, self.n_targets
            ).astype(np.float32)
            for k in range(self.n_targets):
                s = self.current_map[:, :, k].sum()
                if s > 0:
                    self.current_map[:, :, k] /= s

        self.active_map      = self.current_map.copy()
        self.targets         = []
        for k in range(self.n_targets):
            ch   = self.current_map[:, :, k]
            x, y = np.unravel_index(np.argmax(ch), ch.shape)
            self.targets.append((x, y))

        self.found           = [False] * self.n_targets
        self.active_channels = [True]  * self.n_targets
        self.visit_count     = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.true_positives  = 0
        self.false_positives = 0
        self.last_dx = 0
        self.last_dy = 0

        for _ in range(1000):
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            if self._get_sensor_reading(x, y) <= self.start_prob_threshold:
                self.agent_x, self.agent_y = x, y
                break
        else:
            self.agent_x = random.randint(0, self.grid_size - 1)
            self.agent_y = random.randint(0, self.grid_size - 1)

        self.steps = 0
        self.trajectory = [(self.agent_x, self.agent_y)]
        self.visit_count[self.agent_x, self.agent_y] = 1
        self.prev_sensor_reading = self._get_sensor_reading(self.agent_x, self.agent_y)

        return self._get_obs(), {}


    # ── Sensor ───────────────────────────────────────────────────────────────
    def _get_sensor_reading(self, x, y):
        active = [
            self.active_map[x, y, k]
            for k in range(self.n_targets) if self.active_channels[k]
        ]
        return float(np.mean(active)) if active else 0.0


    # ── Observation ──────────────────────────────────────────────────────────
    def _get_obs(self):
        return np.array([
            self.agent_x / (self.grid_size - 1),
            self.agent_y / (self.grid_size - 1),
            min(self.visit_count[self.agent_x, self.agent_y],
                self.visit_clip) / self.visit_clip,
            self._get_sensor_reading(self.agent_x, self.agent_y),
        ], dtype=np.float32)


    # ── Step ─────────────────────────────────────────────────────────────────
    def step(self, action):
        old_x, old_y = self.agent_x, self.agent_y
        old_sensor   = self.prev_sensor_reading

        moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        dx, dy = moves[action]
        self.agent_x += dx
        self.agent_y += dy

        reward = self.step_penalty

        if not (0 <= self.agent_x < self.grid_size and
                0 <= self.agent_y < self.grid_size):
            # Out-of-bounds: revert, penalise, skip momentum update
            self.agent_x, self.agent_y = old_x, old_y
            reward    += self.boundary_penalty
            new_sensor = old_sensor

        else:
            # Revisit penalty – still applied (double negative signal together with visit_norm)
            if self.visit_count[self.agent_x, self.agent_y] > 0:
                reward += self.revisit_penalty

            self.visit_count[self.agent_x, self.agent_y] += 1
            self.trajectory.append((self.agent_x, self.agent_y))

            # ── Directional momentum shaping ─────────────────────────────────
            if self.steps > 0:
                dot = dx * self.last_dx + dy * self.last_dy
                if dot > 0:
                    reward += self.momentum_bonus
                elif dot < 0:
                    reward += self.momentum_penalty
            self.last_dx, self.last_dy = dx, dy

            # ── Detection ────────────────────────────────────────────────────
            new_sensor  = self._get_sensor_reading(self.agent_x, self.agent_y)
            n_active    = sum(self.active_channels)
            newly_found = 0

            if n_active > 0:
                threshold = get_threshold(n_active)
                if new_sensor >= threshold:
                    for k in range(self.n_targets):
                        if not self.active_channels[k]:
                            continue
                        if (self.agent_x, self.agent_y) == self.targets[k]:
                            self.found[k]           = True
                            self.active_channels[k] = False
                            self.true_positives    += 1
                            newly_found            += 1

            reward += self.target_reward * newly_found

            # ── Sensor-gradient reward ────────────────────────────────────────
            delta  = new_sensor - old_sensor
            reward += self.sensor_improvement_multiplier * delta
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
        }
        if terminated or truncated:
            info["success"]          = terminated
            info["episode_complete"] = True

        return self._get_obs(), reward, terminated, truncated, info


# ============================================
# CALLBACK, TESTING, TRAINING 
# ============================================

class RolloutTrackerCallback(BaseCallback):
    """Tracks training metrics, saves periodic visuals as PNG and PDF."""

    def __init__(self, eval_env, print_freq=50, visual_freq=500,
                 n_eval_episodes=3, save_dir="results", verbose=0):
        super().__init__(verbose)
        self.eval_env        = eval_env
        self.print_freq      = print_freq
        self.visual_freq     = visual_freq
        self.n_eval_episodes = n_eval_episodes
        self.save_dir        = save_dir

        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "episode_visuals"), exist_ok=True)

        self.rollout_count            = 0
        self.episode_count            = 0
        self.last_processed_timestep  = 0

        self.episode_numbers   = []
        self.timesteps_history = []
        self.episode_rewards   = []
        self.episode_lengths   = []
        self.episode_successes = []

        self.smoothed_rewards = []
        self.smoothed_lengths = []
        self.smoothed_success = []

        self.episode_rewards_buffer = deque(maxlen=50)
        self.episode_lengths_buffer = deque(maxlen=50)
        self.episode_success_buffer = deque(maxlen=50)

        self.gradient_norms    = []
        self.gradient_episodes = []
        self.entropy_values    = []
        self.entropy_episodes  = []
        self.clip_fractions    = []
        self.clip_episodes     = []

        self.random_baseline       = None
        self.total_true_positives  = 0
        self.total_false_positives = 0

    def _on_training_start(self):
        print("\n" + "="*80)
        print("EVALUATING RANDOM POLICY BASELINE")
        print("="*80)
        rews, succ = [], []
        for i in range(100):
            obs, _ = self.eval_env.reset()
            done, ep_r = False, 0
            while not done:
                a = self.eval_env.action_space.sample()
                obs, r, t, tr, info = self.eval_env.step(a)
                done = t or tr
                ep_r += r
            rews.append(ep_r)
            if 'success' in info:
                succ.append(info['success'])
            if (i+1) % 20 == 0:
                print(f"  Progress: {i+1}/100")
        self.random_baseline = np.mean(rews)
        print(f"\n  Avg Reward:   {self.random_baseline:.2f} ± {np.std(rews):.2f}")
        print(f"  Success Rate: {np.mean(succ) if succ else 0:.2%}")
        print("="*80 + "\n")

    def _on_step(self):
        if 'infos' in self.locals:
            for info in self.locals['infos']:
                if 'episode' in info and self.num_timesteps > self.last_processed_timestep:
                    self.episode_count += 1
                    self.last_processed_timestep = self.num_timesteps
                    ep = info['episode']
                    self.episode_numbers.append(self.episode_count)
                    self.timesteps_history.append(self.num_timesteps)
                    self.episode_rewards.append(ep['r'])
                    self.episode_lengths.append(ep['l'])
                    self.episode_rewards_buffer.append(ep['r'])
                    self.episode_lengths_buffer.append(ep['l'])
                    self.smoothed_rewards.append(np.mean(self.episode_rewards_buffer))
                    self.smoothed_lengths.append(np.mean(self.episode_lengths_buffer))

                if info.get('episode_complete') and 'success' in info:
                    self.episode_successes.append(float(info['success']))
                    self.episode_success_buffer.append(float(info['success']))
                    self.total_true_positives  += info.get('true_positives', 0)
                    self.total_false_positives += info.get('false_positives', 0)
                    if self.episode_count % 500 == 0:
                        print(f"\n[Ep {self.episode_count}] TP: {self.total_true_positives}  "
                              f"FP: {self.total_false_positives}")
                    if self.episode_success_buffer:
                        self.smoothed_success.append(np.mean(self.episode_success_buffer))

        if self.n_calls % 100 == 0:
            g = sum(p.grad.data.norm(2).item()**2
                    for p in self.model.policy.parameters()
                    if p.grad is not None) ** 0.5
            if g > 0:
                self.gradient_norms.append(g)
                self.gradient_episodes.append(self.episode_count)

        if hasattr(self.model, 'logger') and self.model.logger:
            ntv = getattr(self.model.logger, 'name_to_value', {})
            if 'train/clip_fraction' in ntv:
                self.clip_fractions.append(ntv['train/clip_fraction'])
                self.clip_episodes.append(self.episode_count)
            if 'train/entropy_loss' in ntv:
                self.entropy_values.append(-ntv['train/entropy_loss'])
                self.entropy_episodes.append(self.episode_count)

        return True

    def _on_rollout_end(self):
        self.rollout_count += 1
        if self.rollout_count % self.print_freq == 0:
            self._print_progress()
        if self.rollout_count % self.visual_freq == 0:
            self._generate_eval_visual()

    def _print_progress(self):
        print(f"\n{'='*80}")
        print(f"Rollout #{self.rollout_count} | Episodes: {self.episode_count:,} | "
              f"Timesteps: {self.num_timesteps:,}")
        print(f"{'='*80}")
        if self.smoothed_rewards:
            print(f"  Smoothed Reward (50-ep):  {self.smoothed_rewards[-1]:8.2f}")
            print(f"  Smoothed Length (50-ep):  {self.smoothed_lengths[-1]:8.2f}")
        if self.smoothed_success:
            print(f"  Smoothed Success (50-ep): {self.smoothed_success[-1]:7.2%}")
        if self.random_baseline and self.smoothed_rewards:
            print(f"\n  vs Random Baseline:       "
                  f"{self.smoothed_rewards[-1] - self.random_baseline:+8.2f}")
        if self.gradient_norms:
            print(f"  Gradient Norm (recent):   {np.mean(self.gradient_norms[-10:]):8.6f}")
        if self.clip_fractions:
            print(f"  Clip Fraction:            {np.mean(self.clip_fractions[-10:]):8.4f}")
        print(f"\n  TP: {self.total_true_positives}  FP: {self.total_false_positives}")
        print("="*80)

    def _generate_eval_visual(self):
        """Periodic eval visual — saved as both PNG and PDF."""
        print(f"\n  Generating eval visual at episode {self.episode_count:,}...")
        try:
            fig, axes = plt.subplots(1, 3, figsize=(21, 8))
            # Reserve top space so suptitle never overlaps subplot area
            fig.subplots_adjust(top=0.82)

            for ep_idx in range(3):
                obs, _ = self.eval_env.reset()
                done   = False
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _, t, tr, info = self.eval_env.step(action)
                    done = t or tr

                ax = axes[ep_idx]
                gs = self.eval_env.grid_size
                ax.imshow(np.sum(self.eval_env.current_map, axis=2),
                          cmap='YlOrRd', alpha=0.5, origin='upper')
                ax.set_xlim(-0.5, gs - 0.5)
                ax.set_ylim(-0.5, gs - 0.5)
                ax.grid(True, linestyle='-', linewidth=0.5, color='gray', alpha=0.3)

                for idx, (tx, ty) in enumerate(info['targets']):
                    color = 'lime' if info['found'][idx] else 'red'
                    ax.add_patch(patches.Circle(
                        (ty, tx), 0.35, color=color, fill=True,
                        zorder=5, ec='black', lw=1.5))
                    ax.text(ty, tx, str(idx+1), color='black',
                            ha='center', va='center', fontsize=8,
                            fontweight='bold', zorder=6)

                if len(info['trajectory']) > 1:
                    traj = np.array(info['trajectory'])
                    ax.plot(traj[:, 1], traj[:, 0], 'b-', lw=2, alpha=0.6, zorder=3)
                    ax.plot(traj[0,1], traj[0,0], 'go', ms=10, zorder=4, mec='black', mew=1.5)
                    ax.plot(traj[-1,1], traj[-1,0], 'bs', ms=10, zorder=4, mec='black', mew=1.5)

                status = 'SUCCESS' if info.get('success') else 'INCOMPLETE'
                ax.set_title(
                    f"{status} | Targets: {sum(info['found'])}/3 | Steps: {info['steps']}",
                    fontweight='bold', fontsize=11, pad=8
                )
                ax.invert_yaxis()

            # suptitle sits above all subplots with y=0.97 — never overlaps
            fig.suptitle(
                f"Evaluation Episode {self.episode_count:,}",
                fontsize=16, fontweight='bold', y=0.97
            )

            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = os.path.join(self.save_dir, "episode_visuals",
                                f"eval_{self.episode_count:06d}_{ts}")
            fig.savefig(base + ".png", dpi=200, bbox_inches='tight')
            with PdfPages(base + ".pdf") as pdf:
                pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved: {os.path.basename(base)}.png / .pdf")

        except Exception as e:
            print(f"  WARNING: eval visual failed: {e}")
            plt.close('all')

    def plot_final_results(self):
        """Save final training plots as PNG and PDF."""
        print("\n  Creating final training plots...")
        fig = plt.figure(figsize=(18, 12))
        gs  = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.3)

        ax1 = fig.add_subplot(gs[0, :2])
        if self.smoothed_rewards:
            ax1.plot(self.episode_numbers, self.smoothed_rewards, 'b-',
                     lw=2, label='Smoothed Reward (50-ep)')
            if self.random_baseline:
                ax1.axhline(y=self.random_baseline, color='red', ls='--',
                            lw=2, label='Random Baseline')
        ax1.set(xlabel='Episodes', ylabel='Reward',
                title='Episode Rewards over Training')
        ax1.grid(True, alpha=0.3); ax1.legend()

        ax2 = fig.add_subplot(gs[0, 2])
        if self.smoothed_success:
            ep = self.episode_numbers[:len(self.smoothed_success)]
            ax2.plot(ep, self.smoothed_success, 'g-', lw=2)
            ax2.fill_between(ep, 0, self.smoothed_success, alpha=0.3, color='green')
        ax2.set(xlabel='Episodes', ylabel='Success Rate',
                title='Success Rate (50-ep)', ylim=[0, 1.05])
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[1, :2])
        if self.smoothed_lengths:
            ax3.plot(self.episode_numbers, self.smoothed_lengths, 'orange',
                     lw=2, label='Smoothed Length (50-ep)')
        ax3.set(xlabel='Episodes', ylabel='Steps',
                title='Episode Length over Training')
        ax3.grid(True, alpha=0.3); ax3.legend()

        ax4 = fig.add_subplot(gs[1, 2])
        if self.clip_fractions:
            ax4.plot(self.clip_episodes, self.clip_fractions, 'purple', lw=1, alpha=0.7)
        ax4.set(xlabel='Episodes', ylabel='Clip Fraction', title='PPO Clip Fraction')
        ax4.grid(True, alpha=0.3)

        ax5 = fig.add_subplot(gs[2, :2])
        if self.entropy_values:
            ax5.plot(self.entropy_episodes, self.entropy_values, 'brown', lw=1, alpha=0.7)
        ax5.set(xlabel='Episodes', ylabel='Entropy', title='Policy Entropy over Training')
        ax5.grid(True, alpha=0.3)

        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        if self.episode_rewards:
            n  = min(100, len(self.episode_rewards))
            ns = min(100, len(self.episode_successes))
            txt = (
                f"FINAL TRAINING STATISTICS\n{'='*30}\n"
                f"Total Episodes:  {self.episode_count:,}\n"
                f"Total Timesteps: {self.num_timesteps:,}\n\n"
                f"Last {n} Episodes:\n"
                f"  Avg Reward:   {np.mean(self.episode_rewards[-n:]):.2f}\n"
                f"  Avg Length:   {np.mean(self.episode_lengths[-n:]):.1f}\n"
                f"  Success Rate: {np.mean(self.episode_successes[-ns:]):.1%}\n\n"
                f"Last 50 (smoothed):\n"
                f"  Reward:  {self.smoothed_rewards[-1]:.2f}\n"
                f"  Length:  {self.smoothed_lengths[-1]:.1f}\n"
                f"  Success: {self.smoothed_success[-1]:.1%}\n\n"
                f"Detection (cumulative):\n"
                f"  True Pos:  {self.total_true_positives}\n"
                f"  False Pos: {self.total_false_positives}"
            )
            ax6.text(0.05, 0.5, txt, fontsize=9, family='monospace',
                     va='center',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.save_dir, f"training_results_{ts}")
        fig.savefig(base + ".png", dpi=300, bbox_inches='tight')
        with PdfPages(base + ".pdf") as pdf:
            pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        print(f"\n>> Training plots saved:\n   {base}.png\n   {base}.pdf")


# ============================================
# TESTING
# ============================================
def test_on_unseen_grids(model, testing_grids, n_test_episodes=100,
                         max_steps=120, save_dir="test_results"):
    """Test on unseen grids. Saves ALL 100 episodes as PNG and PDF."""
    print("\n" + "="*80)
    print(f"TESTING ON {n_test_episodes} UNSEEN GRIDS")
    print("="*80)

    os.makedirs(save_dir, exist_ok=True)
    results = {k: [] for k in [
        'rewards', 'lengths', 'successes',
        'targets_found', 'true_positives', 'false_positives', 'trajectories'
    ]}

    for i in range(n_test_episodes):
        test_grid = testing_grids[i % len(testing_grids)]
        env       = YourUAVEnv([test_grid], max_steps=max_steps)
        obs, _    = env.reset(force_map=test_grid)

        done, ep_reward = False, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, t, tr, info = env.step(action)
            ep_reward += r
            done = t or tr

        results['rewards'].append(ep_reward)
        results['lengths'].append(info['steps'])
        results['successes'].append(info.get('success', False))
        results['targets_found'].append(sum(info['found']))
        results['true_positives'].append(info['true_positives'])
        results['false_positives'].append(info['false_positives'])
        results['trajectories'].append(info['trajectory'])

        # Save ALL 100 visuals (PNG + PDF)
        visualize_test_episode(env, info, episode_num=i + 1, save_dir=save_dir)

        if (i + 1) % 10 == 0:
            print(f"  Tested {i+1}/{n_test_episodes} ...")

    print("\n" + "="*80)
    print("TEST RESULTS SUMMARY")
    print("="*80)
    print(f"  Episodes:          {n_test_episodes}")
    print(f"  Avg Reward:        {np.mean(results['rewards']):.2f} ± {np.std(results['rewards']):.2f}")
    print(f"  Avg Length:        {np.mean(results['lengths']):.1f} ± {np.std(results['lengths']):.1f}")
    print(f"  Success Rate:      {np.mean(results['successes']):.1%}")
    print(f"  Avg Targets Found: {np.mean(results['targets_found']):.2f}/3")
    print(f"  Total True Pos:    {sum(results['true_positives'])}")
    print(f"  Total False Pos:   {sum(results['false_positives'])}  ← must be 0")
    print("="*80)

    rc = {k: v for k, v in results.items() if k != 'trajectories'}
    rc['trajectories'] = [[(int(x), int(y)) for x, y in t]
                          for t in results['trajectories']]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(save_dir, f"test_results_{ts}.json"), 'w') as f:
        json.dump(rc, f, indent=2)

    return results


def visualize_test_episode(env, info, episode_num, save_dir="test_results"):
    """Save one test episode visual as PNG and PDF."""
    try:
        fig, ax = plt.subplots(figsize=(10, 10))
        # Top margin so suptitle doesn't clip into the axes
        fig.subplots_adjust(top=0.88)

        ax.imshow(np.sum(env.current_map, axis=2),
                  cmap='YlOrRd', alpha=0.5, origin='upper')
        ax.set_xlim(-0.5, env.grid_size - 0.5)
        ax.set_ylim(-0.5, env.grid_size - 0.5)
        ax.grid(True, linestyle='-', linewidth=0.5, color='black', alpha=0.3)

        for idx, (tx, ty) in enumerate(info['targets']):
            color = 'lime' if info['found'][idx] else 'red'
            ax.add_patch(patches.Circle(
                (ty, tx), 0.4, color=color, fill=True,
                zorder=5, ec='black', lw=2))
            ax.text(ty, tx, str(idx+1), color='black',
                    ha='center', va='center', fontsize=8,
                    fontweight='bold', zorder=6)

        if len(info['trajectory']) > 1:
            traj = np.array(info['trajectory'])
            ax.plot(traj[:, 1], traj[:, 0], 'b-', lw=2, alpha=0.6, zorder=3, label='Path')
            ax.plot(traj[0,1], traj[0,0], 'go', ms=12, zorder=4, mec='black', mew=1.5, label='Start')
            ax.plot(traj[-1,1], traj[-1,0], 'bs', ms=12, zorder=4, mec='black', mew=1.5, label='End')

        status = '[SUCCESS]' if info.get('success') else '[INCOMPLETE]'
        ax.set_title(
            f"{status} | Steps: {info['steps']}",
            fontweight='bold', fontsize=13, pad=8
        )
        # suptitle above axes with y=0.97 — no overlap
        fig.suptitle(
            f"Test Episode #{episode_num}",
            fontsize=15, fontweight='bold', y=0.97
        )
        ax.invert_yaxis()
        ax.legend(loc='upper right')

        base = os.path.join(save_dir, f"test_episode_{episode_num:03d}")
        fig.savefig(base + ".png", dpi=150, bbox_inches='tight')
        with PdfPages(base + ".pdf") as pdf:
            pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    except Exception as e:
        print(f"   WARNING: ep {episode_num} visual failed: {e}")
        plt.close('all')


# ============================================
# POLICY VISUALISATION
# ============================================
def visualize_learned_policy(model, test_grid, save_dir="test_results"):
    """Visualise greedy policy as arrows on the grid (PNG + PDF)."""
    print("\n" + "="*80)
    print("VISUALISING LEARNED POLICY")
    print("="*80)

    action_to_arrow = {
        0: (0,-1), 1: (0,1), 2: (-1,0), 3: (1,0),
        4: (-0.7,-0.7), 5: (0.7,-0.7),
        6: (-0.7,0.7),  7: (0.7,0.7),
    }

    env = YourUAVEnv([test_grid], max_steps=120)
    env.reset(force_map=test_grid)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(np.sum(test_grid, axis=2), cmap='YlOrRd', alpha=0.4, origin='upper')

    for idx, (tx, ty) in enumerate(env.targets):
        ax.add_patch(patches.Circle((ty, tx), 0.4, color='red', fill=True,
                                     zorder=5, ec='black', lw=2))
        ax.text(ty, tx, str(idx+1), color='white', ha='center', va='center',
                fontsize=9, fontweight='bold', zorder=6)

    for x in range(env.grid_size):
        for y in range(env.grid_size):
            env.agent_x, env.agent_y = x, y
            env.visit_count = np.zeros((env.grid_size, env.grid_size), dtype=int)
            env.visit_count[x, y]    = 1
            env.prev_sensor_reading  = env._get_sensor_reading(x, y)
            env.last_dx, env.last_dy = 0, 0
            action, _ = model.predict(env._get_obs(), deterministic=True)
            dx, dy    = action_to_arrow[int(action)]
            ax.add_patch(FancyArrowPatch(
                (y, x), (y + dx*0.35, x + dy*0.35),
                arrowstyle='->', mutation_scale=15, lw=2,
                color='blue', alpha=0.7, zorder=4
            ))

    ax.set_xlim(-0.5, env.grid_size - 0.5)
    ax.set_ylim(-0.5, env.grid_size - 0.5)
    ax.grid(True, linestyle='-', linewidth=0.5, color='black', alpha=0.2)
    ax.set_title('Learned Policy\n(arrows = greedy action at each cell)',
                 fontsize=16, fontweight='bold')
    ax.invert_yaxis()

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(save_dir, f"policy_visualization_{ts}")
    fig.savefig(base + ".png", dpi=300, bbox_inches='tight')
    with PdfPages(base + ".pdf") as pdf:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close()
    print(f">> Saved: {base}.png / .pdf")


# ============================================
# MAIN TRAINING FUNCTION
# ============================================
def train_ppo(config):
    """Main PPO training with VecNormalize for reward variance reduction."""
    print("="*80)
    print("PPO TRAINING — UAV MULTI-TARGET SEARCH")
    print("="*80)

    results_dir = config['save_dir']
    os.makedirs(results_dir, exist_ok=True)

    print("\nConfiguration:")
    print("-"*80)
    for k, v in config.items():
        print(f"  {k:30s}: {v}")
    print("-"*80)

    training_grids, testing_grids = load_probability_maps(
        filepath=config['grid_file_path'], train_ratio=0.95, shuffle=True
    )
    print(f"\n  Training grids: {len(training_grids)}  Testing grids: {len(testing_grids)}")

    # Environment
    env = YourUAVEnv(training_grids, max_steps=config['max_steps_per_episode'])
    env = Monitor(env)
    env = DummyVecEnv([lambda: env])

    # VecNormalize: normalises episode returns to ≈N(0,1) so gradient
    # updates are layout-invariant. norm_obs=False because all obs dims
    # are already bounded in [0,1].
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    eval_env = YourUAVEnv(testing_grids, max_steps=config['max_steps_per_episode'])

    model = PPO("MlpPolicy", env, **config['model_params'], verbose=0)

    callback = RolloutTrackerCallback(
        eval_env=eval_env,
        print_freq=50,
        visual_freq=500,
        n_eval_episodes=3,
        save_dir=results_dir
    )

    print(f"\nStarting: ~{config['target_episodes']:,} episodes / "
          f"{config['total_timesteps']:,} timesteps\n" + "="*80 + "\n")

    model.learn(
        total_timesteps=config['total_timesteps'],
        callback=callback,
        progress_bar=False
    )

    print("\n" + "="*80 + "\nTRAINING COMPLETE\n" + "="*80)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model weights
    model_path  = os.path.join(results_dir, f"ppo_model_{ts}.zip")
    model.save(model_path)

    # Save VecNormalize running statistics — required to reproduce the
    # exact same normalisation during inference / fine-tuning.
    vecnorm_path = os.path.join(results_dir, f"vecnormalize_{ts}.pkl")
    env.save(vecnorm_path)

    print(f"\n>> Model saved:       {model_path}")
    print(f">> VecNormalize stats: {vecnorm_path}")
    print("   (load both together for identical inference behaviour)\n")

    return model, callback, testing_grids, results_dir, model_path, vecnorm_path


# ============================================
# SCRIPT EXECUTION
# ============================================
if __name__ == "__main__":

    # n_steps sweep:
    #   2048 → ~52 eps/rollout at avg 39 steps — fast updates, more gradient noise
    #   4096 → ~105 eps/rollout — cleaner advantage estimates, recommended
    N_STEPS    = 2048    # set to 2048 for the shorter-rollout sweep config
    BATCH_SIZE = 128 if N_STEPS == 4096 else 64   # scale batch with buffer

    config = {
        'grid_file_path':        "./Prob_Maps/probmap_15x15_3targets_3000_enh.txt",
        'save_dir':              f"results_n{N_STEPS}_enh_high_exp",
        'target_episodes':       60000,
        'max_steps_per_episode': 100,
        'model_params': {
            'learning_rate': 3e-4,
            'n_steps':       N_STEPS,
            'batch_size':    BATCH_SIZE,
            'n_epochs':      10,
            'gamma':         0.99,
            'gae_lambda':    0.95,
            'clip_range':    0.2,
            'ent_coef':      0.02,
            'vf_coef':       0.5,
            'max_grad_norm': 0.5,
        }
    }
    config['total_timesteps'] = (
        config['target_episodes'] * config['max_steps_per_episode']
    )

    model        = None
    callback     = None
    testing_grids = None
    model_path   = None
    vecnorm_path = None
    results_dir  = config['save_dir']

    try:
        (model, callback, testing_grids,
         results_dir, model_path, vecnorm_path) = train_ppo(config)

        print("\n" + "="*80 + "\nPLOTTING TRAINING RESULTS\n" + "="*80)
        callback.plot_final_results()

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback; traceback.print_exc()

    finally:
        print("\n" + "="*80 + "\nFINAL TESTING PHASE\n" + "="*80)

        if model_path and os.path.exists(model_path):
            loaded_model = PPO.load(model_path)

            if testing_grids is None:
                _, testing_grids = load_probability_maps(
                    filepath=config['grid_file_path'],
                    train_ratio=0.95, shuffle=True
                )

            test_on_unseen_grids(
                model=loaded_model,
                testing_grids=testing_grids,
                n_test_episodes=100,
                max_steps=config['max_steps_per_episode'],
                save_dir=results_dir
            )

            visualize_learned_policy(
                model=loaded_model,
                test_grid=testing_grids[0],
                save_dir=results_dir
            )
        else:
            print("\n>> No valid model found. Skipping testing.")

        print("\n" + "="*80 + "\nSCRIPT FINISHED\n" + "="*80)