"""
Module: experiments.run_ablation
Zero-heuristic evaluation of the 3 independently trained models across 20 episodes (seeds 100-119):
1. Baseline 1 (Direct DRL) -> weights/direct_drl.pt (no NMPC)
2. Baseline 2 (Hierarchical DRL-NMPC - Wang et al.) -> weights/hier_uniform.pt (with NMPC)
3. Proposed Method (Energy-Aware QiER-DRL-NMPC) -> weights/proposed_qier_energy.pt (with NMPC)

Saves raw metrics and trajectories to experiments/benchmark_results.json.
"""
import json
import os
import numpy as np
import torch

from envs.uav_env import UAVTrajectoryEnv, AirspaceConfig, EnvRewardWeights
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.ppo_agent import ActorCritic


METHOD_SPECS = {
    "Baseline 1 (Direct DRL)": {
        "checkpoint": "weights/direct_drl.pt",
        "use_nmpc": False,
        "w_energy": 0.0,
    },
    "Baseline 2 (Hierarchical DRL-NMPC - Wang et al.)": {
        "checkpoint": "weights/hier_uniform.pt",
        "use_nmpc": True,
        "w_energy": 0.0,
    },
    "Proposed Method (Energy-Aware QiER-DRL-NMPC)": {
        "checkpoint": "weights/proposed_qier_energy.pt",
        "use_nmpc": True,
        "w_energy": 0.8,
    },
}


def evaluate_method(
    method_name: str,
    spec: dict,
    num_episodes: int = 20,
    seed_start: int = 100,
    l_step: float = 18.0,
) -> dict:
    print(f"\n--> Evaluating {method_name} over {num_episodes} episodes (checkpoint: {spec['checkpoint']})...")

    checkpoint = spec["checkpoint"]
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Trained checkpoint '{checkpoint}' not found. Run `python train_ppo.py` first."
        )

    air_cfg = AirspaceConfig(max_steps=250, dt=0.5, battery_capacity_j=60000.0)
    reward_w = EnvRewardWeights(
        w_data=1.5,
        w_energy=spec["w_energy"],
        w_dist=0.5,
        w_jam=1.0,
        w_crash=50.0,
    )
    env = UAVTrajectoryEnv(air_cfg=air_cfg, reward_weights=reward_w)
    use_nmpc = spec["use_nmpc"]
    tracker = NMPCTracker(NMPCParams(N_mpc=5, dt=0.5, V_max=20.0, A_max=5.0)) if use_nmpc else None

    agent = ActorCritic(state_dim=13, action_dim=3)
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    agent.eval()

    seeds = list(range(seed_start, seed_start + num_episodes))
    results = {
        "checkpoint": checkpoint,
        "use_nmpc": use_nmpc,
        "seeds": seeds,
        "success": [],
        "steps": [],
        "final_dist_m": [],
        "data_harvested_mbits": [],
        "energy_expended_kj": [],
        "energy_efficiency_mbits_per_kj": [],
        "kinematic_violations": [],
        "crashes": [],
        "battery_depletions": [],
    }

    best_score = -float("inf")
    best_traj = None

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        np.random.seed(seed)
        done = False
        violations = 0

        while not done:
            u_ppo, _, _ = agent.get_action(obs, deterministic=True)

            if use_nmpc:
                p_cur = env.uav.pos
                v_cur = env.uav.vel
                n_mpc = tracker.params.N_mpc
                p_ref = np.zeros((3, n_mpc + 1), dtype=np.float64)
                p_ref[:, 0] = p_cur
                for k in range(1, n_mpc + 1):
                    p_ref[:, k] = p_cur + k * l_step * u_ppo

                a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
                obs, reward, terminated, truncated, info = env.step_with_acc(a_cmd)
            else:
                obs, reward, terminated, truncated, info = env.step(u_ppo)

            if info["kinematic_violation"]:
                violations += 1

            done = terminated or truncated

        success = (
            (info["dist_to_dest"] <= env.air_cfg.dest_tolerance)
            and (not info["is_crash"])
            and (not info["battery_depleted"])
        )
        data_mbit = float(info["total_data_mbits"])
        energy_kj = float(info["total_energy_kj"])
        ee = data_mbit / energy_kj if energy_kj > 0 else 0.0

        results["success"].append(1 if success else 0)
        results["steps"].append(int(env.current_step))
        results["final_dist_m"].append(float(info["dist_to_dest"]))
        results["data_harvested_mbits"].append(data_mbit)
        results["energy_expended_kj"].append(energy_kj)
        results["energy_efficiency_mbits_per_kj"].append(float(ee))
        results["kinematic_violations"].append(int(violations))
        results["crashes"].append(1 if info["is_crash"] else 0)
        results["battery_depletions"].append(1 if info["battery_depleted"] else 0)

        traj_score = (1000.0 if success else 0.0) - info["dist_to_dest"] + data_mbit
        if traj_score > best_score:
            best_score = traj_score
            best_traj = np.array(env.trajectory_history).tolist()

    results["best_trajectory"] = best_traj
    return results


def run_all_ablations() -> dict:
    all_results = {}
    for method_name, spec in METHOD_SPECS.items():
        all_results[method_name] = evaluate_method(method_name, spec, num_episodes=20, seed_start=100)

    os.makedirs("experiments", exist_ok=True)
    output_path = os.path.join("experiments", "benchmark_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll benchmark results successfully saved to: {output_path}")
    return all_results


if __name__ == "__main__":
    run_all_ablations()
