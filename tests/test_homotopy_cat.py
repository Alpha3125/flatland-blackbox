"""Crude homotopy model and learned conflict-avoidance table (cat)."""
import os

import numpy as np
import pytest

from mapf_nco.grid import Grid
from mapf_nco.scenarios import make_rng, random_scenario


def _ring():
    """5x5, one interior obstacle in the middle and one obstacle touching the border."""
    return Grid(["....@",
                 ".....",
                 "..@..",
                 ".....",
                 "....."], name="ring5")


def test_homotopy_features_and_signature():
    from mapf_nco.homotopy import crossings, feature_matrix, interior_obstacles, signature

    g = _ring()
    assert interior_obstacles(g) == [(2, 2)]  # the border obstacle is not interior
    n = g.node_of
    north = [n[(2, 1)], n[(1, 1)], n[(1, 2)], n[(1, 3)], n[(2, 3)]]
    south = [n[(2, 1)], n[(3, 1)], n[(3, 2)], n[(3, 3)], n[(2, 3)]]
    assert signature(g, north) == ((0, 1),)  # crosses the ray eastwards
    assert signature(g, south) == ()
    assert signature(g, north[::-1]) == ((0, -1),)
    # the ray: rows 0 and 1, between columns 2 and 3 (row 0 col 3 -> col 4 is irrelevant)
    east = {int(g.edge_matrix[n[(r, 2)], n[(r, 3)]]) for r in (0, 1)}
    west = {int(g.edge_matrix[n[(r, 3)], n[(r, 2)]]) for r in (0, 1)}
    assert set(crossings(g)) == east | west
    F = feature_matrix(g)
    assert F.shape == (g.num_edges, 2)
    assert set(np.flatnonzero(F[:, 0])) == east and set(np.flatnonzero(F[:, 1])) == west


def test_homotopy_model_costs_and_gradient():
    torch = pytest.importorskip("torch")
    from mapf_nco.homotopy import feature_matrix
    from mapf_nco.models import HomotopyModel, build_model, make_batch
    from mapf_nco.scenarios import Scenario

    g = _ring()
    m = build_model("homotopy", g)
    assert isinstance(m, HomotopyModel)
    sc = Scenario(starts=[0], goals=[1], order=[0])
    w = m(make_batch([sc, sc]))
    assert w.shape == (2, g.num_edges)
    assert np.allclose(w.detach().numpy(), 1.0)  # starts at unit costs
    m = build_model("homotopy", g, init=[0.5, -0.25])
    w = m(make_batch([sc, sc]))
    F = feature_matrix(g)
    assert np.allclose(w[0].detach().numpy(), 1 + F @ np.array([0.5, -0.25]), atol=1e-6)
    gr = np.random.default_rng(0).standard_normal((2, g.num_edges)).astype(np.float32)
    w.backward(torch.from_numpy(gr))
    assert np.allclose(m.theta.grad.numpy(), F.T @ gr.sum(0), atol=1e-4)
    assert list(m.state_dict()) == ["theta"]  # the features are rebuilt from the map


def test_cat_model_is_an_equal_table(grid):
    pytest.importorskip("torch")
    from mapf_nco.models import CATModel, EdgeModel, build_model, make_batch
    from mapf_nco.scenarios import Scenario

    m = build_model("cat", grid)
    assert isinstance(m, CATModel) and isinstance(m, EdgeModel)
    w = m(make_batch([Scenario(starts=[0], goals=[1], order=[0])]))
    assert w.shape == (1, grid.num_edges) and np.allclose(w.detach().numpy(), 1.0)


def test_tiebreak_cbs_records_conflicts(grid):
    from mapf_nco.solver_cbs import TieBreakCBS

    cbs = TieBreakCBS(grid, mode="cat", time_limit=20)
    seen = 0
    for seed in range(6):
        sc = random_scenario(grid, 12, make_rng(seed))
        cbs.solve(sc.starts, sc.goals)
        assert cbs.last_conflicts == cbs.last_nodes - 1  # one per expanded node but the last
        assert len(cbs.last_conflict_edges) == 2 * cbs.last_conflicts
        assert all(0 <= e < grid.num_edges for e in cbs.last_conflict_edges)
        seen += cbs.last_conflicts
    assert seen > 0


def test_cat_cbs_stays_optimal_with_any_table(grid):
    from mapf_nco.cbs_collision import CATCBS
    from mapf_nco.solver_cbs import solve_cbs

    rng = np.random.default_rng(0)
    cbs = CATCBS(grid, time_limit=20)
    for seed in range(6):
        sc = random_scenario(grid, 12, make_rng(100 + seed))
        opt = sum(len(p) - 1 for p in solve_cbs(grid, sc.starts, sc.goals, time_limit=20))
        for table in (None, rng.uniform(0.01, 5.0, grid.num_edges)):
            paths = cbs.solve(sc.starts, sc.goals, None, table)
            assert sum(len(p) - 1 for p in paths) == opt
            assert len(cbs.last_conflict_edges) == 2 * cbs.last_conflicts


def test_collision_sweep_homotopy_and_cat(tmp_path):
    import json

    pytest.importorskip("torch")
    from conftest import MAP_PATH
    from mapf_nco.cbs_collision import run_collision_sweep

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root_dir, "configs", "paper.json")) as f:
        cfg = json.load(f)
    cfg.update(map_path=MAP_PATH, data_dir=str(tmp_path / "data"), output_dir=str(tmp_path / "o"),
               expert="cbs", num_train=8, num_test=3, epochs=1, batch_size=4,
               cbs_time_limit=20, expert_time_limit=20, scp_dest=None)
    root, rows = run_collision_sweep(cfg, 12, {"model": ["homotopy", "cat"]}, test_count=3,
                                     workers=1, log=lambda *a: None, maps=["random-32-32-20"])
    assert [r["model"] for r in rows] == ["homotopy", "cat"]
    cat = rows[1]
    assert cat["test_orig_timeouts"] == 0 and cat["test_learned_timeouts"] == 0
    # the learned table only breaks ties: the plans stay optimal (same delay)
    assert cat["test_orig_delay"] == cat["test_learned_delay"]
    for model in ("homotopy", "cat"):
        run = os.path.join(root, f"exp_0{1 if model == 'homotopy' else 2}_model-{model}",
                           "random-32-32-20", "n12")
        assert os.path.exists(os.path.join(run, "models", f"model_{model}.pt"))
        assert os.path.exists(os.path.join(run, "test", "test_summary.md"))
    md = open(os.path.join(root, "cbs_collision_summary.md"), encoding="utf-8").read()
    assert "conflicts: start / learned" in md


def test_cat_runs_on_optimal_cbs_others_on_weighted_cbs():
    from conftest import MAP_PATH
    from mapf_nco import cbs_collision as cc
    from mapf_nco.solver_cbs import WeightedCBS

    for kind, cls in (("cat", cc.CATCBS), ("edge", WeightedCBS), ("homotopy", WeightedCBS)):
        cc._init_worker(MAP_PATH, 1e-3, 10, kind)
        assert type(cc._W["cbs"]) is cls


def test_cat_is_the_only_tie_break(grid):
    """The learned table replaces the hand-made conflict-avoidance table: no CAT counts."""
    from mapf_nco.cbs_collision import BASE, CATCBS

    assert CATCBS(grid)._cbs.mode == "learned"
    assert "CAT" not in BASE["cat"]
