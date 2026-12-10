"""Cost models: they produce one cost per directed edge (including waits).

* :class:`EdgeModel` (the paper's "Edge" model): one learnable cost per edge,
  initialised to the original unit cost 1.0 (or to a given cost vector, e.g.
  a trained potential model's costs for ``potential_edge``).
* :class:`PotentialModel` (PotP, see mapf_nco/potential.py): costs from a few
  learnable strengths on fixed map features (closeness to obstructions,
  single-lane passages, dead ends) plus a learnable one-way preference per row
  and per column: w = 1 + F @ theta.
* :class:`CellModel`: a learnable heat map, one value per cell; every step that ends
  in a cell (a move into it or a wait in it) costs 1 + heat(cell).
* :class:`CollisionModel` (see mapf_nco/collision.py): four learnable strengths
  on per-scenario collision features (individual shortest paths colliding, and
  the original PP plan's waits and close calls): w = 1 + F(scenario) @ theta.
* :class:`HomotopyModel` (crude homotopy, see mapf_nco/homotopy.py): one learnable
  strength per interior obstacle and direction (east / west) for crossing the ray
  north of it, i.e. which side agents pass each obstacle: w = 1 + F @ theta.
* :class:`CATModel` (learned conflict-avoidance table): one learnable value per cell
  and exit (N / E / S / W / wait), i.e. per directed edge. Only the CBS collision
  framework uses it, and only inside CBS's conflict-avoidance tie-break (fewest
  conflicts first, then the lowest total table value), so plans stay optimal.

The Edge and potential models ignore the scenario (one cost vector for all);
the collision model's costs depend on it. All return a tensor of shape (B, M),
one row per scenario.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from mapf_nco.potential import feature_matrix, init_theta
from mapf_nco.scenarios import scenario_arrays

KINDS = ("edge", "potential", "potential_edge", "collision", "cell", "homotopy",
         "cat")


class EdgeModel(nn.Module):
    """Direct per-edge parameters (the paper's "Edge" model)."""

    def __init__(self, num_edges, init=1.0):
        super().__init__()
        if np.ndim(init) == 0:
            w = torch.full((num_edges,), float(init))
        else:
            w = torch.from_numpy(np.array(init, dtype=np.float32))
        self.edge_weights = nn.Parameter(w)

    def costs(self):
        return self.edge_weights

    def forward(self, batch):
        B = batch["starts"].shape[0]
        return self.edge_weights.unsqueeze(0).expand(B, -1)


class PotentialModel(nn.Module):
    """w = 1 + F @ theta with fixed map features F (see mapf_nco/potential.py)."""

    def __init__(self, grid, init=None):
        super().__init__()
        # Fixed features, recomputed from the map (not stored in checkpoints).
        self.register_buffer("features", torch.from_numpy(feature_matrix(grid)), persistent=False)
        self.theta = nn.Parameter(torch.from_numpy(init_theta(grid, init)))

    def costs(self):
        return self.features @ self.theta + 1.0

    def forward(self, batch):
        B = batch["starts"].shape[0]
        return self.costs().unsqueeze(0).expand(B, -1)


class CellModel(nn.Module):
    """A learned heat map: w_e = 1 + heat[destination cell of e] (waits included)."""

    def __init__(self, grid, init=0.0):
        super().__init__()
        self.register_buffer("dst", torch.from_numpy(np.asarray(grid.edge_dst, dtype=np.int64)),
                             persistent=False)
        if np.ndim(init) == 0:
            h = np.full(grid.num_nodes, float(init), dtype=np.float32)
        else:
            h = np.array(init, dtype=np.float32)
        self.heat = nn.Parameter(torch.from_numpy(h))

    def costs(self):
        return self.heat[self.dst] + 1.0

    def forward(self, batch):
        B = batch["starts"].shape[0]
        return self.costs().unsqueeze(0).expand(B, -1)


class CollisionModel(nn.Module):
    """w = 1 + F(scenario) @ theta with the collision features of mapf_nco/collision.py.

    The features are computed from the batch (starts, goals and the priority order
    from the ranks) and cached per scenario; they need no expert.
    """

    def __init__(self, grid, init=None):
        super().__init__()
        from mapf_nco.collision import init_theta

        self.grid = grid
        self._cache = {}
        self.theta = nn.Parameter(torch.from_numpy(init_theta(init)))

    def features(self, starts, goals, ranks):
        from mapf_nco.collision import scenario_features

        order = [int(i) for i in np.argsort(ranks, kind="stable")]
        key = (tuple(int(s) for s in starts), tuple(int(g) for g in goals), tuple(order))
        if key not in self._cache:
            self._cache[key] = scenario_features(self.grid, list(key[0]), list(key[1]), order)
        return self._cache[key]

    def forward(self, batch):
        S, G, R = (batch[k].cpu().numpy() for k in ("starts", "goals", "ranks"))
        F = np.stack([self.features(S[b], G[b], R[b]) for b in range(len(S))])  # (B, M, K)
        B, M, K = F.shape
        Ft = torch.from_numpy(F.reshape(B * M, K)).to(self.theta.device)
        return (Ft @ self.theta + 1.0).reshape(B, M)


class HomotopyModel(nn.Module):
    """Crude homotopy: w = 1 + F @ theta, F[e, 2h] / F[e, 2h + 1] = 1 if edge e crosses
    obstacle h's ray eastwards / westwards (mapf_nco/homotopy.py). theta starts at 0
    (unit costs)."""

    def __init__(self, grid, init=None):
        super().__init__()
        from mapf_nco.homotopy import feature_matrix

        F = feature_matrix(grid)
        self.register_buffer("features", torch.from_numpy(F), persistent=False)
        t = np.zeros(F.shape[1], dtype=np.float32) if init is None else \
            np.array(init, dtype=np.float32)
        self.theta = nn.Parameter(torch.from_numpy(t))

    def costs(self):
        return self.features @ self.theta + 1.0

    def forward(self, batch):
        B = batch["starts"].shape[0]
        return self.costs().unsqueeze(0).expand(B, -1)


class CATModel(EdgeModel):
    """Learned conflict-avoidance table: one value per cell and exit (N / E / S / W /
    wait) = per directed edge, starting at 1 (all equal: plain CAT). CBS uses it only
    as a tie-break after the conflict count (TieBreakCBS mode learned+cat)."""


def build_model(kind, grid, init=None):
    """``init``: edge / potential_edge -> start costs (number or vector, default 1);
    potential / collision -> start strengths (dict, see potential.DEFAULT_INIT /
    collision.DEFAULT_INIT)."""
    if kind in ("edge", "potential_edge"):
        return EdgeModel(grid.num_edges, 1.0 if init is None else init)
    if kind == "potential":
        return PotentialModel(grid, init)
    if kind == "collision":
        return CollisionModel(grid, init)
    if kind == "cell":
        return CellModel(grid, 0.0 if init is None else init)
    if kind == "homotopy":
        return HomotopyModel(grid, init)
    if kind == "cat":
        return CATModel(grid.num_edges, 1.0 if init is None else init)
    raise ValueError(f"Unknown model type: {kind} (choose from {', '.join(KINDS)})")


def make_batch(scenarios, device="cpu"):
    """Model input for a list of scenarios (the Edge and potential models only use the
    batch size; the collision model reads the starts, goals and priority ranks)."""
    starts, goals, ranks = scenario_arrays(scenarios)
    return {
        "starts": torch.from_numpy(starts).to(device),
        "goals": torch.from_numpy(goals).to(device),
        "ranks": torch.from_numpy(ranks).to(device),
    }
