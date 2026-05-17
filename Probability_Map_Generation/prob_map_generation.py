import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from itertools import combinations
from matplotlib.colors import LogNorm

"""
Script: Probability Map Generation

This script generates multi-channel probability maps for the UAV search environment.

Each generated map represents a 15x15 grid. Each target/survivor has one probability
channel, so the final probability map has the shape:

    (GRID_SIZE, GRID_SIZE, NUM_TARGETS)

User-adjustable parameters:
    NUM_MAPS:
        Number of probability maps to generate. Users can increase or decrease this
        depending on the required dataset size.

    NUM_TARGETS:
        Number of targets/survivors appearing in each generated map.

    GRID_SIZE:
        Size of the grid. The default value is 15.

Output:
    The generated maps are saved inside the Prob_Maps directory.
"""

# =====================================
# Config
# =====================================
GRID_SIZE = 15
NUM_MAPS = 100
NUM_TARGETS = 12
MIN_TARGET_PEAK = 0.18609008

# Hotspot 1 (40%)
HOTSPOT_1 = [
    (2, 2), (2, 3), (2, 4), (2, 5),
    (3, 2), (3, 3), (3, 4), (3, 5),
    (4, 2), (4, 3), (4, 4),
    (5, 2), (5, 3), (5, 4)
]
# Hotspot 2 (40%)
HOTSPOT_2 = [
    (9, 8), (9, 9), (9, 10), (9, 11),
    (10, 8), (10, 9), (10, 10), (10, 11),
    (11, 8), (11, 9), (11, 10),
    (12, 8), (12, 9), (12, 10)
]
# Hotspot 3 (20%)
HOTSPOT_3 = [
    (6, 1), (6, 2),
    (7, 1), (7, 2),
    (8, 1), (8, 2)
]

HOTSPOTS = [HOTSPOT_1, HOTSPOT_2, HOTSPOT_3]
HOTSPOT_WEIGHTS = [0.4, 0.4, 0.2]

# Gaussian parameters
GAUSSIAN_SIGMA = 0.8   # Controls spread of Gaussian for target sampling
PROB_MAP_SIGMA = 1.5   # Controls spread of Gaussian for probability map
TARGET_BOOST   = 3.0   # Multiplier to boost the target cell probability

# =====================================
# Spatial constraint parameters
# =====================================
# Two targets may be "paired" if their Euclidean distance <= PAIR_DIST (adjacent/diagonal).
# A pair counts as ONE tight group; no group larger than MAX_PAIR_SIZE is allowed,
# meaning a third target cannot be adjacent to either member of an existing pair.
# Any target that is NOT adjacent to new_cell must be >= MIN_SEPARATION away,
# which applies both to isolated targets and to the non-adjacent members of pairs.
PAIR_DIST      = 1.5   # ≤ this → targets are "neighbours" (adjacent or diagonal)
MAX_PAIR_SIZE  = 2     # no cluster of 3+ tightly packed targets
MIN_SEPARATION = 2     # every non-adjacent target must be at least this far away

# =====================================
# Statistics accumulators
# =====================================
# For k=1 (individual channels)
min_target_k1    = float('inf')
max_target_k1    = float('-inf')
max_non_target_k1 = float('-inf')
all_targets_k1   = []
all_nontargets_k1 = []

# For k=2 (pairs of channels)
min_target_k2    = float('inf')
max_target_k2    = float('-inf')
max_non_target_k2 = float('-inf')
all_targets_k2   = []
all_nontargets_k2 = []

# For k=3 (all three channels)
min_target_k3    = float('inf')
max_target_k3    = float('-inf')
max_non_target_k3 = float('-inf')
all_targets_k3   = []
all_nontargets_k3 = []

# =====================================
# Utils
# =====================================
def euclidean(a, b):
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def get_hotspot_center(hotspot):
    rows = [cell[0] for cell in hotspot]
    cols = [cell[1] for cell in hotspot]
    return (np.mean(rows), np.mean(cols))


def validate_placement(new_cell, existing_targets):
    """
    Check whether new_cell can be added to existing_targets while
    satisfying the two spatial constraints:

      1. Duplicate check — new_cell must not already be in existing_targets.

      2. Group-size check — at most MAX_PAIR_SIZE (=2) targets may be within
         PAIR_DIST of each other.  Adding new_cell must not create a cluster
         of 3 or more adjacent/diagonal targets.
         Side-case: if new_cell is adjacent to an existing target T, T must
         not already have another adjacent neighbour, because that would form
         a triplet {T, existing_neighbour, new_cell}.

      3. Separation check — every existing target that is NOT adjacent to
         new_cell must be at least MIN_SEPARATION (=2) cells away.
         This keeps distinct pairs (and isolated targets) from being too
         close to each other without being formally "adjacent".
    """
    # 1. Duplicate check
    if new_cell in existing_targets:
        return False

    if not existing_targets:
        return True

    # Distances to all existing targets
    dists = {t: euclidean(new_cell, t) for t in existing_targets}

    # Adjacent neighbours of new_cell (within PAIR_DIST)
    neighbours = [t for t, d in dists.items() if d <= PAIR_DIST]

    # 2. Group-size check
    if len(neighbours) >= MAX_PAIR_SIZE:
        # new_cell would be adjacent to 2+ existing targets → triplet forbidden
        return False

    for nb in neighbours:
        # nb is already adjacent to new_cell; check nb's own existing neighbours
        nb_adj = [
            t for t in existing_targets
            if t != nb and euclidean(nb, t) <= PAIR_DIST
        ]
        if len(nb_adj) >= MAX_PAIR_SIZE - 1:
            # nb already has a partner → adding new_cell makes a triplet
            return False

    # 3. Separation check — non-adjacent targets must be >= MIN_SEPARATION away
    non_neighbours = [t for t in existing_targets if t not in neighbours]
    for t in non_neighbours:
        if dists[t] < MIN_SEPARATION:
            return False

    return True


def sample_target_gaussian(hotspot, existing_targets):
    """
    Sample a target cell from a hotspot using a Gaussian centred at the
    hotspot centre, subject to spatial constraints.
    """
    center = get_hotspot_center(hotspot)
    probs, cells = [], []

    for cell in hotspot:
        if not validate_placement(cell, existing_targets):
            continue
        dist_sq = (cell[0] - center[0])**2 + (cell[1] - center[1])**2
        prob = np.exp(-dist_sq / (2 * GAUSSIAN_SIGMA**2))
        probs.append(prob)
        cells.append(cell)

    if not cells:
        return None

    probs = np.array(probs)
    probs = probs / probs.sum()
    return cells[np.random.choice(len(cells), p=probs)]


def sample_target(existing_targets, max_attempts=500):
    """
    Sample a valid target cell using hotspot weights and Gaussian
    distribution, enforcing all spatial constraints.
    """
    for _ in range(max_attempts):
        hotspot = random.choices(HOTSPOTS, weights=HOTSPOT_WEIGHTS, k=1)[0]
        cell = sample_target_gaussian(hotspot, existing_targets)
        if cell is not None:
            return cell

    # Fallback: try all hotspot cells in random order
    all_cells = HOTSPOT_1 + HOTSPOT_2 + HOTSPOT_3
    random.shuffle(all_cells)
    for cell in all_cells:
        if validate_placement(cell, existing_targets):
            return cell

    # Last resort: any grid cell that satisfies constraints
    all_grid = [(i, j) for i in range(GRID_SIZE) for j in range(GRID_SIZE)]
    random.shuffle(all_grid)
    for cell in all_grid:
        if validate_placement(cell, existing_targets):
            return cell

    return None   # Caller must handle None (retry the whole map)


# =====================================
# Generator
# =====================================
def generate_multi_channel_map(targets):
    """
    Generate a NUM_TARGETS-channel probability map (15x15xNUM_TARGETS).
    Each channel represents one target with Gaussian distribution.
    Each channel is normalised to sum to 1.
    Target cells are boosted by TARGET_BOOST multiplier.
    """
    prob_map = np.zeros((GRID_SIZE, GRID_SIZE, NUM_TARGETS))

    for k, target in enumerate(targets):
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                dist_sq = (i - target[0])**2 + (j - target[1])**2
                prob_map[i, j, k] = np.exp(-dist_sq / (2 * PROB_MAP_SIGMA**2))

        # Boost the target cell itself
        prob_map[target[0], target[1], k] *= TARGET_BOOST

        # Normalise channel so it sums to 1
        channel_sum = prob_map[:, :, k].sum()
        if channel_sum > 0:
            prob_map[:, :, k] /= channel_sum

    return prob_map

def passes_peak_constraint(prob_map, targets):
    for k in range(NUM_TARGETS):
        if prob_map[targets[k][0], targets[k][1], k] < MIN_TARGET_PEAK:
            return False
    return True


# =====================================
# Statistics collection function
# =====================================
def collect_statistics(prob_map, targets):
    """Collect all statistics for threshold calculation"""
    global min_target_k1, max_target_k1, max_non_target_k1
    global min_target_k2, max_target_k2, max_non_target_k2
    global min_target_k3, max_target_k3, max_non_target_k3
    global all_targets_k1, all_nontargets_k1
    global all_targets_k2, all_nontargets_k2
    global all_targets_k3, all_nontargets_k3

    # ── k=1 (individual channels) ────────────────────────────────────────────
    for k in range(NUM_TARGETS):
        target_val = prob_map[targets[k][0], targets[k][1], k]
        min_target_k1 = min(min_target_k1, target_val)
        max_target_k1 = max(max_target_k1, target_val)
        all_targets_k1.append(target_val)

        channel = prob_map[:, :, k].copy()
        channel[targets[k][0], targets[k][1]] = -np.inf
        max_non = np.max(channel)
        max_non_target_k1 = max(max_non_target_k1, max_non)
        all_nontargets_k1.append(max_non)

    # ── k=3 (all channels combined) ──────────────────────────────────────────
    combined_map   = prob_map.sum(axis=2)
    target_sum_k3  = sum(prob_map[targets[k][0], targets[k][1], k] for k in range(NUM_TARGETS))
    min_target_k3  = min(min_target_k3, target_sum_k3)
    max_target_k3  = max(max_target_k3, target_sum_k3)
    all_targets_k3.append(target_sum_k3)

    non_target_vals = combined_map.copy()
    for t in targets:
        non_target_vals[t[0], t[1]] = -np.inf
    max_non_k3 = np.max(non_target_vals)
    max_non_target_k3 = max(max_non_target_k3, max_non_k3)
    all_nontargets_k3.append(max_non_k3)

    # ── k=2 (all channel pairs) ──────────────────────────────────────────────
    for (i, j) in combinations(range(NUM_TARGETS), 2):
        pair_sum   = prob_map[:, :, i] + prob_map[:, :, j]
        target_sum = (prob_map[targets[i][0], targets[i][1], i] +
                      prob_map[targets[j][0], targets[j][1], j])
        min_target_k2 = min(min_target_k2, target_sum)
        max_target_k2 = max(max_target_k2, target_sum)
        all_targets_k2.append(target_sum)

        non_target_pair = pair_sum.copy()
        non_target_pair[targets[i][0], targets[i][1]] = -np.inf
        non_target_pair[targets[j][0], targets[j][1]] = -np.inf
        max_non_k2 = np.max(non_target_pair)
        max_non_target_k2 = max(max_non_target_k2, max_non_k2)
        all_nontargets_k2.append(max_non_k2)


# =====================================
# Visualization
# =====================================
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

def plot_probability_maps(prob_map, targets, idx=0):
    """Plot and save NUM_TARGETS target channels plus combined map."""
    # Custom colormap: white -> light orange -> deep orange
    colors_list = ['white', '#FFDAB9', '#FF8C00', '#D2460A']
    orange_cmap = mcolors.LinearSegmentedColormap.from_list('orange_heat', colors_list)

    n_cols = 2
    n_rows = (NUM_TARGETS + 2) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3))
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_TARGETS))

    for k in range(NUM_TARGETS):
        ax = axes[k]
        data = prob_map[:, :, k]
        max_prob = data.max()

        im = ax.imshow(data, cmap=orange_cmap, vmin=0, vmax=max_prob,
                       interpolation='nearest',
                       extent=[0, GRID_SIZE, GRID_SIZE, 0])

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Probability', rotation=270, labelpad=15)

        target = targets[k]
        ax.plot(target[1] + 0.5, target[0] + 0.5, 'kx',                      # +0.5 to center X in cell
                markersize=14, markeredgewidth=3)

        # Major ticks at cell boundaries, labeled every 2
        ax.set_xticks(np.arange(0, GRID_SIZE + 1, 2))
        ax.set_yticks(np.arange(0, GRID_SIZE + 1, 2))

        # Minor ticks at every cell boundary for grid lines
        ax.set_xticks(np.arange(0, GRID_SIZE + 1, 1), minor=True)
        ax.set_yticks(np.arange(0, GRID_SIZE + 1, 1), minor=True)
        ax.grid(which='minor', color='lightgray', linewidth=0.5)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.grid(which='major', visible=False)

        ax.set_xlim(0, GRID_SIZE)
        ax.set_ylim(GRID_SIZE, 0)                                              # keep row 0 at top
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        target_prob = prob_map[target[0], target[1], k]
        ax.set_title(f'Target {k+1}: Position {target}\nProbability: {target_prob:.4f}')

    # Hide unused axes (all except the last one)
    for ax_idx in range(NUM_TARGETS, len(axes) - 1):
        axes[ax_idx].set_visible(False)

    # Combined map in the last axis
    ax = axes[-1]
    combined_map = prob_map.sum(axis=2)
    max_combined = combined_map.max()

    im = ax.imshow(combined_map, cmap=orange_cmap, vmin=0, vmax=max_combined,
                   interpolation='nearest',
                   extent=[0, GRID_SIZE, GRID_SIZE, 0])

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Probability', rotation=270, labelpad=15)

    for k, target in enumerate(targets):
        ax.plot(target[1] + 0.5, target[0] + 0.5, 'x', color=colors[k],     # +0.5 to center X in cell
                markersize=14, markeredgewidth=3, label=f'Target {k+1}')

    # Major ticks at cell boundaries, labeled every 2
    ax.set_xticks(np.arange(0, GRID_SIZE + 1, 2))
    ax.set_yticks(np.arange(0, GRID_SIZE + 1, 2))

    # Minor ticks at every cell boundary for grid lines
    ax.set_xticks(np.arange(0, GRID_SIZE + 1, 1), minor=True)
    ax.set_yticks(np.arange(0, GRID_SIZE + 1, 1), minor=True)
    ax.grid(which='minor', color='lightgray', linewidth=0.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.grid(which='major', visible=False)

    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(GRID_SIZE, 0)                                                  # keep row 0 at top
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_title('Combined Probability Map\n(Sum of all targets)')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    plt.suptitle(f'Probability Map {idx:03d} | Grid: {GRID_SIZE}x{GRID_SIZE} | Targets: {NUM_TARGETS}',
                 fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(f'./Prob_Maps/probmap_15x15_{NUM_TARGETS}targets_{idx:03d}_constraints.png',
                dpi=150, bbox_inches='tight')
    plt.close()


# =====================================
# Print statistics summary
# =====================================
def print_statistics_summary():
    """Print comprehensive statistics for dynamic threshold"""
    print("\n" + "="*80)
    print("THRESHOLD STATISTICS FOR DYNAMIC SEARCH")
    print("="*80)

    print("\n" + "-"*40)
    print("SINGLE CHANNELS (k=1)")
    print("-"*40)
    print(f"Target cell values:")
    print(f"  Min: {min_target_k1:.8f}")
    print(f"  Max: {max_target_k1:.8f}")
    print(f"  Mean: {np.mean(all_targets_k1):.8f}")
    print(f"  Std:  {np.std(all_targets_k1):.8f}")
    print(f"\nNon-target max values (per channel):")
    print(f"  Min: {min(all_nontargets_k1):.8f}")
    print(f"  Max: {max_non_target_k1:.8f}")
    print(f"  Mean: {np.mean(all_nontargets_k1):.8f}")
    print(f"  Std:  {np.std(all_nontargets_k1):.8f}")

    safe_k1 = (min_target_k1 + max_non_target_k1) / 2
    print(f"\n Safe threshold (k=1, raw sum): {safe_k1:.8f}")
    print(f"  Range: {max_non_target_k1:.8f} < T < {min_target_k1:.8f}")

    print("\n" + "-"*40)
    print("CHANNEL PAIRS (k=2) - RAW SUMS")
    print("-"*40)
    print(f"Target sums:")
    print(f"  Min: {min_target_k2:.8f}")
    print(f"  Max: {max_target_k2:.8f}")
    print(f"  Mean: {np.mean(all_targets_k2):.8f}")
    print(f"  Std:  {np.std(all_targets_k2):.8f}")
    print(f"\nNon-target max sums:")
    print(f"  Min: {min(all_nontargets_k2):.8f}")
    print(f"  Max: {max_non_target_k2:.8f}")
    print(f"  Mean: {np.mean(all_nontargets_k2):.8f}")
    print(f"  Std:  {np.std(all_nontargets_k2):.8f}")

    print("\n" + "-"*40)
    print("CHANNEL PAIRS (k=2) - AVERAGED (/2)")
    print("-"*40)
    target_avg_k2    = min_target_k2 / 2
    nontarget_avg_k2 = max_non_target_k2 / 2
    print(f"Min target avg: {target_avg_k2:.8f}")
    print(f"Max non-target avg: {nontarget_avg_k2:.8f}")

    safe_k2 = (target_avg_k2 + nontarget_avg_k2) / 2
    print(f"\n Safe threshold (k=2, averaged map): {safe_k2:.8f}")
    print(f"  Range: {nontarget_avg_k2:.8f} < T < {target_avg_k2:.8f}")

    print("\n" + "-"*40)
    print("ALL CHANNELS (k=3) - RAW SUMS")
    print("-"*40)
    print(f"Target sums:")
    print(f"  Min: {min_target_k3:.8f}")
    print(f"  Max: {max_target_k3:.8f}")
    print(f"  Mean: {np.mean(all_targets_k3):.8f}")
    print(f"  Std:  {np.std(all_targets_k3):.8f}")
    print(f"\nNon-target max sums:")
    print(f"  Min: {min(all_nontargets_k3):.8f}")
    print(f"  Max: {max_non_target_k3:.8f}")
    print(f"  Mean: {np.mean(all_nontargets_k3):.8f}")
    print(f"  Std:  {np.std(all_nontargets_k3):.8f}")

    print("\n" + "-"*40)
    print("ALL CHANNELS (k=3) - AVERAGED (/3)")
    print("-"*40)
    target_avg_k3    = min_target_k3 / 3
    nontarget_avg_k3 = max_non_target_k3 / 3
    print(f"Min target avg: {target_avg_k3:.8f}")
    print(f"Max non-target avg: {nontarget_avg_k3:.8f}")

    safe_k3 = (target_avg_k3 + nontarget_avg_k3) / 2
    print(f"\n Safe threshold (k=3, averaged map): {safe_k3:.8f}")
    print(f"  Range: {nontarget_avg_k3:.8f} < T < {target_avg_k3:.8f}")

    print("\n" + "="*80)
    print("FINAL RECOMMENDED THRESHOLDS (for AVERAGED map)")
    print("="*80)
    print(f"k=1 (1 target remaining): {safe_k1:.8f}")
    print(f"k=2 (2 targets remaining): {safe_k2:.8f}")
    print(f"k=3 (3 targets remaining): {safe_k3:.8f}")
    print("="*80)

    # ── Extra: per-n averaged threshold for ALL n up to NUM_TARGETS ──────────
    print("\n" + "="*80)
    print("PER-n DYNAMIC THRESHOLD ESTIMATES (averaged mean sensor)")
    print("  Formula: tau(n) = (P_T_MIN/n + P_NEIGHBOR_MAX) / 2")
    print("  Using: P_T_MIN = min_target_k1, P_NEIGHBOR_MAX = max_non_target_k1")
    print("="*80)
    for n in range(1, NUM_TARGETS + 1):
        tau = (min_target_k1 / n + max_non_target_k1) / 2
        print(f"  n={n}: tau = {tau:.8f}  "
              f"(signal floor = {min_target_k1/n:.8f}, "
              f"noise ceil = {max_non_target_k1:.8f})")
    print("="*80)
    print(f"\nPaste into your training code:")
    print(f"P_T_MIN        = {min_target_k1:.8f}")
    print(f"P_NEIGHBOR_MAX = {max_non_target_k1:.8f}")
    print("="*80)


# =====================================
# Constraint diagnostics
# =====================================
def print_constraint_summary(all_target_lists):
    """Print summary of how the spatial constraints shaped the data."""
    print("\n" + "="*80)
    print("SPATIAL CONSTRAINT DIAGNOSTICS")
    print("="*80)

    all_min_dists   = []
    pair_counts     = []
    isolated_counts = []

    for targets in all_target_lists:
        min_d = float('inf')
        pairs = 0
        paired_set = set()

        for i in range(len(targets)):
            for j in range(i + 1, len(targets)):
                d = euclidean(targets[i], targets[j])
                min_d = min(min_d, d)
                if d <= PAIR_DIST:
                    pairs += 1
                    paired_set.add(i)
                    paired_set.add(j)

        all_min_dists.append(min_d)
        pair_counts.append(pairs)
        isolated_counts.append(NUM_TARGETS - len(paired_set))

    print(f"  Min inter-target distance across all maps:")
    print(f"    Mean: {np.mean(all_min_dists):.2f}  Min: {np.min(all_min_dists):.2f}  "
          f"Max: {np.max(all_min_dists):.2f}")
    print(f"  Pairs per map (targets within PAIR_DIST={PAIR_DIST}):")
    print(f"    Mean: {np.mean(pair_counts):.2f}  Max: {np.max(pair_counts)}")
    print(f"  Isolated targets per map (not in any pair):")
    print(f"    Mean: {np.mean(isolated_counts):.2f}  Min: {np.min(isolated_counts)}")
    print("="*80)


# =====================================
# Main
# =====================================
def main():
    import os
    os.makedirs("./Prob_Maps", exist_ok=True)

    output_path = f"./Prob_Maps/probmap_15x15_{NUM_TARGETS}targets_{NUM_MAPS}_enh.txt"

    seen_target_sets  = set()
    duplicate_count   = 0
    total_attempts    = 0
    constraint_rejects = 0
    all_target_lists  = []   # for diagnostics

    with open(output_path, "w") as f:
        idx = 0

        while idx < NUM_MAPS:
            total_attempts += 1
            targets = []
            failed  = False

            for _ in range(NUM_TARGETS):
                t = sample_target(targets)
                if t is None:
                    # Could not place a target satisfying constraints — retry map
                    failed = True
                    constraint_rejects += 1
                    break
                targets.append(t)

            if failed:
                continue

            # Duplicate check
            target_set = tuple(sorted(targets))
            if target_set in seen_target_sets:
                duplicate_count += 1
                continue

            seen_target_sets.add(target_set)
            all_target_lists.append(targets)

            # Generate probability map
            prob_map = generate_multi_channel_map(targets)
            if not passes_peak_constraint(prob_map, targets):
                continue

            # Collect statistics
            collect_statistics(prob_map, targets)

            # ── Write to file ────────────────────────────────────────────────
            f.write(f"{idx:03d}: targets")
            for t in targets:
                f.write(f"_{t}")
            f.write("\n")

            for k in range(NUM_TARGETS):
                channel_sum  = prob_map[:, :, k].sum()
                target_prob  = prob_map[targets[k][0], targets[k][1], k]
                f.write(f"Channel {k+1} (Target at {targets[k]}), "
                        f"Target Prob: {target_prob:.8f}, Sum: {channel_sum:.10f}\n")
                for i in range(GRID_SIZE):
                    row = " ".join(f"{prob_map[i, j, k]:.8f}" for j in range(GRID_SIZE))
                    f.write(row + "\n")
                f.write("\n")

            combined_map = prob_map.sum(axis=2)
            combined_sum = combined_map.sum()
            f.write(f"Combined Map (All Channels), Sum: {combined_sum:.10f}\n")
            for i in range(GRID_SIZE):
                row = " ".join(f"{combined_map[i, j]:.8f}" for j in range(GRID_SIZE))
                f.write(row + "\n")

            f.write("\n" + "="*80 + "\n\n")

            # ── Print and plot first map ─────────────────────────────────────
            if idx == 0:
                plot_probability_maps(prob_map, targets, idx)

                print(f"\n{'='*80}")
                print(f"FIRST PROBABILITY MAP (Map 000)")
                print(f"Target Boost Factor: {TARGET_BOOST}x")
                print(f"Number of targets: {NUM_TARGETS}")
                print(f"{'='*80}")
                print(f"\nTargets: {targets}")
                print(f"\n{'='*80}")

                for k in range(NUM_TARGETS):
                    target_prob = prob_map[targets[k][0], targets[k][1], k]
                    print(f"\nCHANNEL {k+1} - Target at {targets[k]}")
                    print(f"Target Cell Probability: {target_prob:.8f}")
                    print(f"Sum: {prob_map[:, :, k].sum():.10f}")
                    print("-" * 80)

                print(f"{'='*80}")
                print(f"\nCOMBINED MAP (Sum of all channels)")
                print(f"Sum: {combined_map.sum():.10f}")
                print(f"{'='*80}\n")

            idx += 1

            if idx % 100 == 0:
                print(f"Generated {idx}/{NUM_MAPS} unique maps  "
                      f"(attempts: {total_attempts}, "
                      f"dupes: {duplicate_count}, "
                      f"constraint rejects: {constraint_rejects})")

    print(f"\n{'='*80}")
    print("GENERATION COMPLETE")
    print(f"{'='*80}")
    print(f"Saved {NUM_MAPS} UNIQUE probability maps to {output_path}")
    print(f"Total attempts made:       {total_attempts}")
    print(f"Duplicates found/skipped:  {duplicate_count}")
    print(f"Constraint rejects:        {constraint_rejects}")
    print(f"Success rate:              {NUM_MAPS/total_attempts:.1%}")
    print(f"\nConfiguration:")
    print(f"  Grid size:              {GRID_SIZE}x{GRID_SIZE}")
    print(f"  Number of targets:      {NUM_TARGETS}")
    print(f"  Number of maps:         {NUM_MAPS}")
    print(f"  Target boost factor:    {TARGET_BOOST}x")
    print(f"  Gaussian sigma (map):   {PROB_MAP_SIGMA}")
    print(f"\nSpatial constraints:")
    print(f"  PAIR_DIST:      {PAIR_DIST}  (max dist to be considered adjacent/paired)")
    print(f"  MAX_PAIR_SIZE:  {MAX_PAIR_SIZE}  (max targets in one tight group)")
    print(f"  MIN_SEPARATION: {MIN_SEPARATION}  (min dist between non-adjacent targets)")

    print_statistics_summary()
    print_constraint_summary(all_target_lists)

    print(f"\nVerification:")
    print(f"  Each map has {NUM_TARGETS} channels (one per target)")
    print(f"  Each channel sums to 1.0")
    print(f"  Combined map sums to {NUM_TARGETS}.0")
    print(f"  Target cells are boosted by {TARGET_BOOST}x")
    print(f"  Targets sampled from {len(HOTSPOTS)} hotspots")
    print(f"  ALL {NUM_MAPS} grids are UNIQUE (no duplicates)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()