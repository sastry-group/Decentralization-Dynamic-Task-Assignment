Code for [our CDC 2026 paper](https://arxiv.org/abs/2604.11954). This code is still being cleaned up for release; email maria_mendoza@berkeley.edu with questions.

Drone delivery over San Francisco with multiple depots and limited communication between them.

## Run

From the project root:

```bash
python scripts/benchmark_routing.py \
  --trials 100 --timesteps 100 \
  --n_drones 15 --n_depots 5 \
  --new_request_prob 0.5 --time_window 30 \
  --baseline ibr \
  --comms_mode 5_full \
  --init_method greedy
```

Results are saved to `results/logs/<log_dir>/` (JSON + CSVs).

## Parameters

| Flag | What it does |
|------|--------------|
| `--trials`, `--timesteps` | Number of runs and the length of each run |
| `--n_drones`, `--n_depots` | Team size and number of depots (2, 5, 6 or 10) |
| `--new_request_prob` | Probability that a new package request appears at each step |
| `--time_window` | Delivery deadline for each package |
| `--baseline` | `ibr` (ours), `scoba`, `hungarian`, `edd` |
| `--comms_mode` | `{n_depots}_{topology}`, e.g. `5_full`, `5_ring`, `5_none` |
| `--init_method` | Initial assignment, e.g. `greedy` |
| `--log-level` | Logging verbosity |

## Code layout

```
scripts/benchmark_routing.py   main entry point; comms topologies are defined in comms_graph_from_mode
src/domains/routing/
  routing_ibr.py               IBR (main algorithm)
  routing_scoba.py             SCoBA baseline
  routing_baselines.py         EDD and Hungarian baselines
  routing_simulator.py         simulation loop
  travel_model.py              travel times and their uncertainty
solver/                        SCoBA types, tree search, conflict resolution
param_files/
  sf_bb_params*.toml           SF bounding box for each depot count
  scoba_data.npz               Halton points + travel time matrix
```

## Slides (CDC 2026, Honolulu)
Slides from CDC 2026 (Honolulu) are [here](docs/slides/_CDC_26__Dynamic_Multi_Robot_Task_Allocation_under_Uncertainty_and_Communication_Constraints_A_Game_Theoretic_Approach (7).pdf).


