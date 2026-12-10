"""Crude homotopy features: on which side agents pass each interior obstacle.

An interior obstacle is an 8-connected component of blocked cells that does not touch
the map border. From its top cell (the leftmost one in its top row) a ray goes straight
north to the border, along the line between that cell's column and the next one. A move
across the ray is a crossing, eastwards or westwards. A path's signed number of
crossings of every ray is its h-signature: two paths between the same cells have the
same signature if and only if they pass every obstacle on the same side (the simple,
homology version of homotopy). The signature is linear in the edge usage.

:class:`mapf_nco.models.HomotopyModel` learns one cost per obstacle and crossing
direction, w = 1 + F @ theta, with F from :func:`feature_matrix`: a positive east
strength makes eastbound agents prefer passing that obstacle on its south side.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def interior_obstacles(grid):
    """Top cells (row, col) of the interior obstacles, in label order."""
    blocked = ~np.asarray(grid.free, dtype=bool)
    lab, n = ndimage.label(blocked, structure=np.ones((3, 3), dtype=int))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    tops = []
    for k in range(1, n + 1):
        if k in border:
            continue
        rs, cs = np.nonzero(lab == k)
        i = np.lexsort((cs, rs))[0]
        tops.append((int(rs[i]), int(cs[i])))
    return tops


def crossings(grid):
    """{edge id: [(obstacle, +1 east / -1 west), ...]} for every ray-crossing move."""
    out = {}
    for h, (r0, c0) in enumerate(interior_obstacles(grid)):
        for r in range(r0):
            a, b = (r, c0), (r, c0 + 1)
            if a not in grid.node_of or b not in grid.node_of:
                continue
            u, v = grid.node_of[a], grid.node_of[b]
            out.setdefault(int(grid.edge_matrix[u, v]), []).append((h, +1))
            out.setdefault(int(grid.edge_matrix[v, u]), []).append((h, -1))
    return out


def feature_matrix(grid):
    """F (num_edges x 2 * obstacles): F[e, 2h] = 1 if e crosses obstacle h's ray
    eastwards, F[e, 2h + 1] = 1 if westwards."""
    n = len(interior_obstacles(grid))
    F = np.zeros((grid.num_edges, 2 * n), dtype=np.float32)
    for e, hits in crossings(grid).items():
        for h, sign in hits:
            F[e, 2 * h + (0 if sign > 0 else 1)] = 1.0
    return F


def signature(grid, path):
    """The path's h-signature: sorted (obstacle, net crossings) with nonzero count."""
    cross = crossings(grid)
    s = {}
    for u, v in zip(path[:-1], path[1:]):
        for h, sg in cross.get(int(grid.edge_matrix[u, v]), ()):
            s[h] = s.get(h, 0) + sg
    return tuple(sorted((h, c) for h, c in s.items() if c))


def describe(theta, top=5):
    """The strongest learned side preferences, readable."""
    theta = np.asarray(theta, dtype=float)
    if theta.size == 0:
        return "no interior obstacles"
    k = np.argsort(-np.abs(theta))[:top]
    return ", ".join(f"obstacle {i // 2} {'east' if i % 2 == 0 else 'west'} {theta[i]:+.3f}"
                     for i in k)
