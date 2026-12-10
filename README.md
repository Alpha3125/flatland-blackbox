# MAPF NCO

CSE 660 Project

Multi-agent path finding (MAPF) asks for collision-free paths for many agents on a shared map. Optimal solvers such as Conflict-Based Search (CBS) are slow, and fast ones such as Prioritized Planning (PP) lose quality. This project learns small, interpretable guidance for these planners: edge costs, side-of-obstacle preferences and conflict-avoidance tables, trained with black-box differentiation or sequential imitation, so that PP's plans get closer to the optimum and CBS searches less while staying optimal.

## Installation

```bash
conda create --name mapf-nco python=3.12
conda activate mapf-nco
pip install -r requirements.txt
```

### EECBS (expert solver)

The paper's expert plans come from the official C++ [EECBS](https://github.com/Jiaoyang-Li/EECBS). It needs
CMake and Boost, so on Windows build and run it inside **WSL**.

```bash
# Ubuntu / WSL: sudo apt install build-essential cmake libboost-all-dev
# macOS:        brew install cmake boost
bash scripts/build_eecbs.sh
```

This builds `third_party/EECBS/build/eecbs`, which is found automatically. You can also pass
`--eecbs_bin /path/to/eecbs` or set `MAPF_NCO_EECBS`.

#### EECBS on a Linux server without sudo

Install the build tools into your conda environment, then build:

```bash
conda activate mapf-nco                    # or whichever env you use
conda install -c conda-forge boost cmake  # plus gxx_linux-64 if the server has no g++
bash scripts/build_eecbs.sh               # picks up Boost from the active conda env
```

The script checks for git, cmake, a C++ compiler and Boost before building, and says exactly what's missing.
If `python main.py` still can't find EECBS, it lists every place it looked and why each one failed.

#### EECBS on Windows (via WSL)

Build EECBS inside WSL. Keep running Python normally on Windows: the Linux binary is detected and called
through `wsl` automatically.

1. Install WSL once, from an **administrator** PowerShell, then restart:
   ```powershell
   wsl --install
   ```
2. Open the Ubuntu app (or type `wsl` in PowerShell) and run:
   ```bash
   sudo apt update && sudo apt install -y build-essential cmake git libboost-all-dev
   cd /mnt/c/Users/<you>/Desktop/flatland-blackbox
   bash scripts/build_eecbs.sh
   ```
3. Back in your normal PowerShell or conda prompt:
   ```powershell
   python main.py generate
   ```
   It first runs EECBS on a 10-agent test instance and prints `EECBS OK (...) (via WSL)`. If something is wrong,
   it stops and shows EECBS's error output.

How long generation takes: at 50 agents with suboptimality 1.0, most scenarios solve in under a second. Some take
a minute or more, and about 1 in 3 hits the 120 s limit and gets replaced. The paper reports roughly 1 hour for 500
scenarios on 36 cores, so a laptop needs several hours. Start with a small set, e.g. `--set num_train=40 num_test=5`.

To build natively instead, install Visual Studio (C++), CMake and Boost through
[vcpkg](https://vcpkg.io) (`vcpkg install boost-program-options boost-tokenizer boost-heap boost-unordered`).
Then build with `-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake`. An `eecbs.exe` under
`third_party/EECBS/build/Release/` is found automatically.

If you don't have EECBS, `--expert cbs` uses a pure-Python optimal CBS. It is only practical for about
20 agents or fewer, so use it for testing, not for the paper's 50–100-agent experiments.

## How the code maps to the paper

| Paper | Code |
|---|---|
| §3.1 grid graph, wait self-loops, directed edges | `mapf_nco/grid.py` |
| §3.1 edge-usage vector *y* (Eq. 1) | `mapf_nco/metrics.py` → `edge_usage` |
| §3.1/3.3 PP: space-time A\*, reservation table, learned costs for *g*, unit costs for timing, true-distance heuristic recomputed under the learned weights | `mapf_nco/solver_pp.py` |
| §3.2 MSE loss on directed usage (Eq. 4), perturbation (Eq. 5), surrogate gradient (Eq. 6) | `mapf_nco/blackbox.py` |
| §3.3 / §4 Edge model: one learned cost per directed edge, shared by all scenarios (the paper's GNN variant is not included) | `mapf_nco/models.py` |
| Algorithm 1, Adam (lr 5e-4), λ = 1.0, validation-delay checkpointing | `mapf_nco/train.py` |
| §4 EECBS experts (suboptimality 1.0 for 50 agents, 1.05 for 75/100) | `mapf_nco/solver_eecbs.py`, `mapf_nco/experts.py` |
| §4 priority order: ascending true distance, otherwise one fixed random permutation | `mapf_nco/scenarios.py` → `assign_priority_order` |
| §4 random-32-32-20 map, 500 train scenarios (20 % for validation), 25 test scenarios (default here: 100, for steadier averages; enter 25 to match the paper exactly) | `configs/paper.json` |
| Table 1: average delay and optimality gap relative to EECBS | `mapf_nco/evaluate.py` |

## Using it: the interactive menu

```powershell
python main.py          # settings from configs/paper.json
```

```
  New here? Choose 5 (Sweep): pick what to run; it generates, trains and tests in one go.

  1) Generate scenarios + EECBS, CBS and PP plans
  2) Experiment: train a model (Edge / Potential / Potential+Edge / Collision / Cell /
     Homotopy; choose settings)
  3) Test: saved test scenarios, or new random scenarios (comparison plots)
  4) Change number of agents
  5) Sweep (all kinds of runs): generate + queue of experiments + tests
  6) Clear outputs (models, plots, results; generated data is kept)
  0) Quit
```

**New here? Choose 5 (Sweep).** It first asks what to run: (1) learned edge costs for PP / CBS (the paper's
setup, every model and training method), (2) Potentials for CBS or (3) the CBS collision framework
with the learned conflict-avoidance table. Then it generates the scenarios if needed, trains every
setting you list and tests them, all in one go.

1. **Generate** samples the training and test scenarios and pre-computes three plans for each:
   - **EECBS:** the expert plan the models learn from.
   - **PP:** the original prioritized-planning plan.
   - **CBS:** the optimal plan, from EECBS run at suboptimality 1.0. It has a time limit, so a few large
     instances may have no CBS plan. At 50 agents the expert is already optimal, so it's reused.

   For data generated earlier, choose "add missing PP/CBS plans" to keep the EECBS plans and only add the rest.
2. **Experiment** asks for every hyperparameter (model, planner, epochs, batch size, learning rate, lambda,
   objective, loss, w_min, validation fraction and seed), trains the model(s) and opens the loss graph. It
   doesn't test.
   - **Model** sets how the edge costs are learned: `edge` (the paper, the default), `potential`,
     `potential_edge`, `collision`, `cell` or `homotopy`; **method** is `blackbox` (the paper) or `sequential`.
   - **Planner** picks the downstream algorithm the costs are learned for: `pp` (the paper), `cbs`, or `both`
     (the default), a separate model for each.
3. **Test** asks whether to use the saved test scenarios or new random ones. For new ones it also asks the number
   of agents, which can differ from the training count, then solves them with EECBS and CBS on the spot. Every
   test replaces `test/`. Each `test_instance_XXX_comparison.png` has three parts:
   - **Header:** the training hyperparameters and the best epoch.
   - **Top row:** the plans of PP (orig), each trained model, EECBS and CBS. Every plan is collision-free, so
     the coloured markers show where collisions were *avoided* (`mapf_nco/hotspots.py`; bigger = more often):
     - **red circles, "gave way":** an agent waited. A wait only adds cost, so it always means another agent
       was in the way.
     - **orange diamonds, "close call":** an agent entered a cell that another agent left one step earlier, one
       slip from a collision. Agents following each other down a corridor show up as a chain.
     - **purple crosses, "naive collision":** where the agents' individual shortest paths, each planned alone,
       would collide if nobody coordinated. These are the same on every map.

     Each title also gives that plan's "gave way" and "close calls" counts.
   - **Bottom row:** each model's learned edge costs, as a blue (cheaper) to red (dearer) gradient.
6. **Clear outputs** deletes results, after a y/N confirmation (default no):
   - `1` the models, plots and tests for the current agent count (`outputs/<map>/n<N>/`);
   - `2` all sweeps (`outputs/sweeps/`);
   - `3` all pipeline runs (`outputs/pipeline/`);
   - `4` everything in `outputs/`.

   The generated scenarios in `data/` are never deleted, so you don't have to regenerate.
7. **Potentials for CBS** is a sweep like option 5: for every combination of the values you give (agents,
   models, seeds, settings tried, CBS time limit; several separated by commas), it learns the potential
   and/or collision strengths directly on PP's delay, then tests PP and several versions of CBS on new
   scenarios, with all the plots. It needs no generated data and no expert.

### Option 5: Sweep (everything in one go)

A sweep generates the data if needed, then runs a queue of experiments. For each hyperparameter you can give
several values separated by commas, e.g. planner `pp, cbs` and learning rate `1e-4, 5e-4`, and it runs every
combination (4 experiments here).

**Maps.** Every experiment runs on each map you choose; the default is all three maps in `data/`
(`random-32-32-20`, `random-64-64-10`, `random-64-64-20`, setting `sweep_maps`). The agent count you selected
applies to the configured map (`map_path`, random-32-32-20); on the others it follows the **agent scaling**
(setting `agent_scaling`, several values allowed):

| Agent scaling | Agents on a 64x64 map for 20 on 32x32 | Meaning |
|---|---|---|
| `count` (default) | 20 | the same number of agents on every map |
| `count_scale_2` | 40 | times the side-length ratio (the 64x64 maps are twice as long) |
| `count_scale_4` | 80 | times the area ratio (4 times the cells: the same density) |

**Start/goal positions** (setting `positions`, asked after the agent scaling):

| Positions | Meaning |
|---|---|
| `randomized` (default) | new random starts and goals for every instance |
| `fixed` | one random start/goal configuration per map and agent count, used by every instance (train, validation and test) and every experiment of the sweep |

With `fixed`, the PP priority order follows from the positions (by distance), so every instance is the same
problem: the expert, PP and CBS solve it only once, and each test uses one instance. It answers whether a model
can learn one known problem, with no generalization to new scenarios needed. Its data is kept apart, in
`data/scenarios/fixed_positions/`, and never mixes with the randomized data.

Each map and agent count gets its own data (generated first if missing) and its own `<map>/n<N>/` folder inside
every experiment folder. The 64x64 maps have about twice as long paths, so training there is slower, and with
many agents Python CBS (planner `cbs`/`both`) times out and its models are skipped.

Each experiment, on each map:
- trains the chosen model(s) from scratch, for each planner it uses;
- tests them on the same saved test scenarios (you choose how many);
- optionally (answer **y**; the default is no) also tests them on a second set of new random scenarios with a
  different agent count. That set is generated once and shared, so experiments are compared fairly.

Results go to `outputs/sweeps/exp_1/`, `exp_2/`, …: each sweep takes the smallest free number, so after
deleting `exp_2` the next sweep is `exp_2` again. The agent count and settings are in `sweep_summary.md`.
- **`sweep_summary.md` / `.csv`:** one row per experiment and map with its settings, map, agent count, best
  epochs, validation delay and both tests' delays. It's updated after every experiment, so a long sweep can be
  checked while it runs.
- **`sweep_summary.png`:** a bar chart of every experiment, one panel per map and agent count (and test set),
  against that map's original PP and EECBS.
- **`exp_01_planner-pp_lr-0.0001/`, `exp_02_…/`, …:** one folder per experiment, named after the settings
  that vary in the sweep. Each holds that experiment's models, loss graphs, TensorBoard logs and comparison plots
  (`test/` and `test_n<M>/`).

When the sweep finishes, the last line it prints is an `scp` command that copies the whole sweep folder to your PC,
for example:

```
scp -r girija@10.10.0.176:/home/girija/flatland-blackbox/outputs/sweeps/exp_1 C:\Users\Alpha\Downloads\
```

Paste it into a terminal on the PC and enter your password. The user name and the server address are detected:
the address is the one your SSH session came in on, or else the server's main network address. To set them
yourself, use `scp_user` and `scp_host` in `configs/paper.json`. The destination is `scp_dest` (default
`C:\Users\Alpha\Downloads\`). Set it to `null` to turn the command off. No command is printed when the sweep runs
on Windows itself.

The same from the command line:

```bash
python main.py sweep --agents 50 --grid lr=1e-4,5e-4 lam=0.5,1,2 --num 25    # add --second_agents 25 for a second test set
python main.py sweep --agents 20 --agent_scaling count count_scale_4 --grid model=edge,cell   # all three maps
python main.py sweep --agents 20 --maps random-32-32-20 --grid lr=1e-4,5e-4                 # one map only
python main.py sweep --agents 15 --positions fixed --agent_scaling count_scale_2 --grid model=edge,cell
```

Sweepable: model, planner, objective, makespan_tau, makespan_weight, epochs, batch_size, lr, lam, loss_reduction, w_min,
val_fraction, seed.

## Commands (same steps, for scripts)

```bash
python main.py generate   --agents 50                     # add --augment to keep existing data
python main.py experiment --agents 50 --epochs 30 --lr 5e-4 --lam 1.0 --batch_size 8
python main.py experiment --agents 20 --planner cbs      # only the CBS models (pp / cbs / both)
python main.py experiment --agents 50 --model potential_edge --planner pp
python main.py sweep      --agents 50 --grid model=edge,potential,collision --num 25   # compare them
python main.py test       --agents 50 --num 10            # saved test scenarios
python main.py test       --agents 50 --random 5 --test_agents 75   # 50-agent models, new 75-agent scenarios
python main.py evaluate   --agents 50 75 100              # paper's Table 1, no plots
python main.py pipeline   --agents 25                     # potentials for CBS (both models)
python main.py pipeline   --agents 10 20 --grid seed=0,1 models=collision,both   # 8 experiments
python main.py pipeline   --agents 30 --model collision --cbs_test 30 --time_limit 30 --animate
python main.py cbs_collision --agents 10 --maps random-32-32-20 --grid model=edge,cell lam=0.5,1
python main.py clean      --agents 50 --what agents       # or sweeps / pipeline / all; --yes skips the prompt
```

`--set key=value` overrides any entry of `configs/paper.json`.
