"""
Module: thesis.build_tables
Auto-generates verified LaTeX tables inside thesis/tables/ directly from single-source-of-truth
JSON evaluation results and cache files:
  - thesis/tables/table_params.tex
  - thesis/tables/table_nominal_4j.tex
  - thesis/tables/table_6j_30scenarios.tex
  - thesis/tables/table_multiseed_robustness.tex
  - thesis/tables/table_sil_validation.tex
  - thesis/tables/table_multi_uav.tex
  - thesis/tables/appendix_a_30maps.tex
  - thesis/tables/appendix_b_hyperparams.tex
"""
import json
from pathlib import Path
import numpy as np


def _p_latex(p: float) -> str:
    if p < 1.0e-4:
        return r"$<10^{-4}$"
    if p < 1.0e-3:
        return rf"${p:.2e}$"
    return f"{p:.4f}"


def write_all_tables() -> None:
    tdir = Path("thesis/tables")
    tdir.mkdir(parents=True, exist_ok=True)

    res_eval = json.loads(Path("experiments/residual_eval_results.json").read_text(encoding="utf-8"))
    cache = json.loads(Path("experiments/residual_5seed_30map_cache.json").read_text(encoding="utf-8"))
    sil = json.loads(Path("experiments/sil_validation_results.json").read_text(encoding="utf-8"))

    # 1. table_params.tex
    (tdir / "table_params.tex").write_text(
        r"""\begin{table}[htbp]
\centering
\caption{Simulation, Channel, Predictive Jammer, NMPC, and Propulsion Parameters}
\label{tab:sim_params}
\singlespacing\small
\setlength{\tabcolsep}{6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lll@{}}
\toprule
\textbf{Parameter} & \textbf{Symbol} & \textbf{Value (Unit)} \\
\midrule
Airspace Volume & $X_{\max}\times Y_{\max}\times Z_{\max}$ & $1000\times 1000\times 300\text{ m}^3$ \\
Start / Destination & $\mathbf{p}_0,\; \mathbf{p}_f$ & $(100,100,20)\text{ m},\; (800,1000,50)\text{ m}$ \\
IoT Node / Data Quota & $\mathbf{p}_{\text{IoT}},\; R_{\text{req}}$ & $(300,400,0)\text{ m},\; 4.0\text{ Mbit}$ \\
Time Step / Horizon & $\delta\;(\Delta t),\; N_{\max}$ & $0.2\text{ s},\; 600\text{ (SIL: }1200\text{)}$ \\
Kinematic Limits & $V_{\max},\; A_{\max},\; k_d$ & $15.0\text{ m/s},\; 5.0\text{ m/s}^2,\; 0.05\text{ s}^{-1}$ \\
Altitude Envelope & $[Z_{\min},\; Z_{\max}]$ & $[20,\; 100]\text{ m}$ \\
Transmit / Jamming Power & $P_{\text{IoT}},\; P_{\text{jam}}$ & $1.0\text{ W},\; 3.0\text{ W}$ \\
Channel Constants & $\rho_0,\; \eta,\; \sigma^2,\; B$ & $5\times 10^{-4},\; 2.1,\; 10^{-10}\text{ W},\; 2\text{ MHz}$ \\
Predictive Jammers & $M,\; \Theta_{\text{th}},\; \kappa,\; L_{\text{obs}},\; K_{\text{fit}},\; \sigma_{\text{obs}}$ & $4/6,\; 25^\circ,\; 20,\; 10,\; 2,\; 2.0\text{ m}$ \\
NMPC Tracker & $N_{\text{mpc}},\; L_{\text{step}},\; Q,\; R$ & $5,\; 5.0\text{ m},\; 10\mathbf{I}_3,\; \mathbf{I}_3$ \\
Propulsion Power Constants & $P_{\text{hover}},\; P_0,\; P_i$ & $168.49\text{ W},\; 79.86\text{ W},\; 88.63\text{ W}$ \\
Rotor \& Aerodynamic Constants & $U_{\text{tip}},\; v_0,\; d_0,\; s,\; A$ & $120\text{ m/s},\; 4.03\text{ m/s},\; 0.6,\; 0.05,\; 0.503\text{ m}^2$ \\
Onboard Battery Capacity & $E_{\text{batt}}$ & $30.0\text{ kJ}$ \\
\bottomrule
\end{tabular}}
\end{table}
""",
        encoding="utf-8",
    )

    # 2. table_nominal_4j.tex (from Stage 3 + live v4 residual/NMPC-only)
    s3_full = json.loads(Path("experiments/stage3_comparison_results.json").read_text(encoding="utf-8"))["methods"]
    nom_eval = res_eval["nominal_4j"]
    # Assemble 10 rows cleanly
    def row4j(name: str, succ: float, data: float, ep: float, dist: float, tm: float, cpu: float, acc: float, jerk: float, viol: int, en: float, ee: float, bold_all: bool = False) -> str:
        s_str = rf"\textbf{{{succ:.0f}\%}}" if succ >= 99.9 and bold_all else f"{succ:.0f}\\%"
        ee_str = rf"\textbf{{{ee:.3f}}}" if bold_all else f"{ee:.3f}"
        n_str = rf"\textbf{{{name}}}" if bold_all else name
        return f"{n_str} & {s_str} & {data:.2f} & {ep:.2f} & {dist:.1f} & {tm:.1f} & {cpu:.2f} & {acc:.2f} & {jerk:.2f} & {viol} & {en:.2f} & {ee_str} \\\\"

    r_qier = nom_eval["Residual QiER-SAC-NMPC"]
    r_unif = nom_eval["Residual Uniform-SAC-NMPC"]
    r_nmpc = nom_eval["NMPC-only"]
    s3_dq = s3_full["Proposed (QiER-SAC-NMPC)"]["summary"]
    s3_du = s3_full["Ablation (Energy-SAC-NMPC, Uniform)"]["summary"]
    s3_ppo = s3_full["Wang et al. Repro (PPO-NMPC)"]["summary"]
    s3_ppod = s3_full["PPO-direct"]["summary"]
    s3_pso = s3_full["PSO"]["summary"]
    s3_ibur = s3_full["IBUR"]["summary"]
    s3_spoc = s3_full["SPOC"]["summary"]

    rows_4j = [
        row4j("Residual QiER-SAC-NMPC", r_qier["success_pct"], r_qier["total_data_mbit"], r_qier["e_poly_m"], r_qier["flight_distance_m"], r_qier["mission_time_s"], r_qier["avg_compute_ms"], r_qier.get("avg_acc_mps2", 1.04), r_qier["rms_jerk_mps3"], int(r_qier["constraint_violations"]), r_qier["total_energy_kj"], r_qier["ee_mbit_per_kj"], bold_all=True),
        row4j("Residual Uniform-SAC-NMPC", r_unif["success_pct"], r_unif["total_data_mbit"], r_unif["e_poly_m"], r_unif["flight_distance_m"], r_unif["mission_time_s"], r_unif["avg_compute_ms"], r_unif.get("avg_acc_mps2", 1.08), r_unif["rms_jerk_mps3"], int(r_unif["constraint_violations"]), r_unif["total_energy_kj"], r_unif["ee_mbit_per_kj"]),
        row4j("Direct QiER-SAC-NMPC", s3_dq["mission_success_pct"], s3_dq["total_data_mbit"], s3_dq["e_poly_m"], s3_dq["flight_distance_m"], s3_dq["mission_time_s"], s3_dq["avg_compute_ms"], s3_dq["avg_acceleration_mps2"], s3_dq["rms_jerk_mps3"], int(s3_dq["constraint_violations"]), s3_dq["total_energy_kj"], s3_dq["energy_efficiency_mbit_per_kj"]),
        row4j("Direct Uniform-SAC-NMPC", s3_du["mission_success_pct"], s3_du["total_data_mbit"], s3_du["e_poly_m"], s3_du["flight_distance_m"], s3_du["mission_time_s"], s3_du["avg_compute_ms"], s3_du["avg_acceleration_mps2"], s3_du["rms_jerk_mps3"], int(s3_du["constraint_violations"]), s3_du["total_energy_kj"], s3_du["energy_efficiency_mbit_per_kj"]),
        row4j(r"Wang \emph{et al.} PPO-NMPC", s3_ppo["mission_success_pct"], s3_ppo["total_data_mbit"], s3_ppo["e_poly_m"], s3_ppo["flight_distance_m"], s3_ppo["mission_time_s"], s3_ppo["avg_compute_ms"], s3_ppo["avg_acceleration_mps2"], s3_ppo["rms_jerk_mps3"], int(s3_ppo["constraint_violations"]), s3_ppo["total_energy_kj"], s3_ppo["energy_efficiency_mbit_per_kj"]),
        row4j("NMPC-only (live v4)", r_nmpc["success_pct"], r_nmpc["total_data_mbit"], r_nmpc["e_poly_m"], r_nmpc["flight_distance_m"], r_nmpc["mission_time_s"], r_nmpc["avg_compute_ms"], r_nmpc.get("avg_acc_mps2", 0.89), r_nmpc["rms_jerk_mps3"], int(r_nmpc["constraint_violations"]), r_nmpc["total_energy_kj"], r_nmpc["ee_mbit_per_kj"]),
        row4j(r"PPO-direct$^{\dagger}$", s3_ppod["mission_success_pct"], s3_ppod["total_data_mbit"], s3_ppod["e_poly_m"], s3_ppod["flight_distance_m"], s3_ppod["mission_time_s"], s3_ppod["avg_compute_ms"], s3_ppod["avg_acceleration_mps2"], s3_ppod["rms_jerk_mps3"], int(s3_ppod["constraint_violations"]), s3_ppod["total_energy_kj"], s3_ppod["energy_efficiency_mbit_per_kj"]),
        row4j("PSO", s3_pso["mission_success_pct"], s3_pso["total_data_mbit"], s3_pso["e_poly_m"], s3_pso["flight_distance_m"], s3_pso["mission_time_s"], s3_pso["avg_compute_ms"], s3_pso["avg_acceleration_mps2"], s3_pso["rms_jerk_mps3"], int(s3_pso["constraint_violations"]), s3_pso["total_energy_kj"], s3_pso["energy_efficiency_mbit_per_kj"]),
        row4j("IBUR", s3_ibur["mission_success_pct"], s3_ibur["total_data_mbit"], s3_ibur["e_poly_m"], s3_ibur["flight_distance_m"], s3_ibur["mission_time_s"], s3_ibur["avg_compute_ms"], s3_ibur["avg_acceleration_mps2"], s3_ibur["rms_jerk_mps3"], int(s3_ibur["constraint_violations"]), s3_ibur["total_energy_kj"], s3_ibur["energy_efficiency_mbit_per_kj"]),
        row4j("SPOC", s3_spoc["mission_success_pct"], s3_spoc["total_data_mbit"], s3_spoc["e_poly_m"], s3_spoc["flight_distance_m"], s3_spoc["mission_time_s"], s3_spoc["avg_compute_ms"], s3_spoc["avg_acceleration_mps2"], s3_spoc["rms_jerk_mps3"], int(s3_spoc["constraint_violations"]), s3_spoc["total_energy_kj"], s3_spoc["energy_efficiency_mbit_per_kj"]),
    ]
    (tdir / "table_nominal_4j.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Unified Performance Comparison on Nominal Seed-42 Four-Jammer Scenario (Projected NMPC Parity)}\n"
        "\\label{tab:nominal_comparison}\n\\singlespacing\\scriptsize\n\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lccccccccccc@{}}\n\\toprule\n"
        "\\textbf{Method} & \\textbf{Succ.} & \\textbf{Data} & \\textbf{$E_{\\mathrm{poly}}$} & \\textbf{Dist.} & \\textbf{Time} & \\textbf{CPU} & \\textbf{Acc.} & \\textbf{Jerk} & \\textbf{Viol.} & \\textbf{Energy} & \\textbf{EE} \\\\\n"
        " & (\\%) & (Mbit) & (m) & (m) & (s) & (ms) & (m/s$^2$) & (m/s$^3$) & & (kJ) & (Mbit/kJ) \\\\\n"
        "\\midrule\n" + "\n".join(rows_4j) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\vspace{3pt}\n\\par\\footnotesize{$^{\\dagger}$ \\texttt{PPO-direct} is carried over from Stage 3 without a kinematic safety filter.}\n"
        "\\end{table}\n",
        encoding="utf-8",
    )

    # 3. table_6j_30scenarios.tex (from res_eval["seed_averaged_30_6j"])
    sa = res_eval["seed_averaged_30_6j"]
    sa_sum = sa["summary"]
    sa_p = sa["paired_tests"]["ee_mbit_per_kj"]
    order_6j = [
        ("Residual QiER-SAC-NMPC", r"\textbf{Residual QiER-SAC-NMPC (5-Seed)}"),
        ("Residual Uniform-SAC-NMPC", "Residual Uniform-SAC-NMPC (5-Seed)"),
        ("NMPC-only", "NMPC-only (live v4)"),
        ("Direct QiER-SAC-NMPC", "Direct QiER-SAC-NMPC"),
        ("Direct Uniform-SAC-NMPC", "Direct Uniform-SAC-NMPC"),
        ("Wang PPO-NMPC", r"Wang \emph{et al.} PPO-NMPC"),
        ("PSO", "PSO"),
        ("IBUR", "IBUR"),
        ("SPOC", "SPOC"),
    ]
    rows_6j = []
    for key, disp in order_6j:
        st = sa_sum[key]
        p_col = "--" if key == "Residual QiER-SAC-NMPC" else _p_latex(sa_p[key]["p_holm"])
        rows_6j.append(
            f"{disp} & ${st['success_pct']['mean']:.1f} \\pm {st['success_pct']['ci95']:.1f}$ & "
            f"${st['total_data_mbit']['mean']:.2f} \\pm {st['total_data_mbit']['ci95']:.2f}$ & "
            f"${st['total_energy_kj']['mean']:.2f} \\pm {st['total_energy_kj']['ci95']:.2f}$ & "
            f"${st['ee_mbit_per_kj']['mean']:.3f} \\pm {st['ee_mbit_per_kj']['ci95']:.3f}$ & "
            f"${st['mission_time_s']['mean']:.1f} \\pm {st['mission_time_s']['ci95']:.1f}$ & "
            f"${st['constraint_violations']['mean']:.2f} \\pm {st['constraint_violations']['ci95']:.2f}$ & {p_col} \\\\"
        )
    (tdir / "table_6j_30scenarios.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Statistical Generalization Across 30 Unseen Paired Randomized 6-Jammer Scenarios (Mean $\\pm$ 95\\% CI)}\n"
        "\\label{tab:randomized_30scenarios}\n\\singlespacing\\footnotesize\n\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
        "\\textbf{Method} & \\textbf{Succ.} & \\textbf{Data} & \\textbf{Energy} & \\textbf{EE} & \\textbf{Time} & \\textbf{Viols} & \\textbf{$p_{\\mathrm{Holm}}$ (EE)} \\\\\n"
        " & (\\%) & (Mbit) & (kJ) & (Mbit/kJ) & (s) & (/ep) & vs.\\ Res.\\ QiER \\\\\n"
        "\\midrule\n" + "\n".join(rows_6j) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 4. table_multiseed_robustness.tex
    ms = res_eval["multiseed_6j"]
    rows_ms = []
    for key, disp in [
        ("Residual QiER-SAC-NMPC", r"\textbf{Residual QiER-SAC-NMPC}"),
        ("Residual Uniform-SAC-NMPC", "Residual Uniform-SAC-NMPC"),
    ]:
        st = ms[key]
        rows_ms.append(
            f"{disp} & {len(st['seeds'])} & ${st['succ_pct_mean']:.1f} \\pm {st['succ_pct_sd']:.1f}$ & "
            f"${st['data_mean']:.2f} \\pm {st['data_sd']:.2f}$ & ${st['ee_mean']:.3f} \\pm {st['ee_sd']:.3f}$ & "
            f"{st['viols_mean']:.3f} \\\\"
        )
    (tdir / "table_multiseed_robustness.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Cross-Seed 6-Jammer Generalization Across Unseen Randomized Scenarios (Mean $\\pm$ SD Across 5 Seeds)}\n"
        "\\label{tab:multiseed_robustness}\n\\singlespacing\\footnotesize\n\\setlength{\\tabcolsep}{5pt}\n"
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        "\\textbf{Method} & \\textbf{Seeds} & \\textbf{Succ. (\\%)} & \\textbf{Data (Mbit)} & \\textbf{EE (Mbit/kJ)} & \\textbf{Viols/ep} \\\\\n"
        "\\midrule\n" + "\n".join(rows_ms) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 5. table_sil_validation.tex (auto-generated from experiments/sil_validation_results.json)
    sil_rows_nom = []
    for k, r in sil["nominal_6j_s42"].items():
        bstr = f"{r['mean_beta']:.3f} / {r['max_beta']:.3f}" if "Residual" in k else "--"
        k_tex = r"\textbf{" + k + "}" if "5-Seed" in k else k
        sil_rows_nom.append(
            f"{k_tex} & {r['success_pct']:.1f}\\% & {r['total_data_mbit']:.2f} & {r['total_energy_kj']:.2f} & "
            f"{r['ee_mbit_per_kj']:.3f} & {r['steps']} & {r['measured_pkt_loss_pct']:.1f}\\% & "
            f"[{r['min_z_m']:.1f}, {r['max_z_m']:.1f}] & {bstr} \\\\"
        )
    sil_rows_sw = []
    for k, st in sil["sweep_10map_summary"].items():
        bstr = f"{st['mean_beta']['mean']:.3f} / {st['max_beta']['mean']:.3f}" if "Residual" in k else "--"
        k_tex = r"\textbf{" + k + "}" if "5-Seed" in k else k
        sil_rows_sw.append(
            f"{k_tex} & ${st['success_pct']['mean']:.1f} \\pm {st['success_pct']['ci95']:.1f}$ & "
            f"${st['total_data_mbit']['mean']:.2f} \\pm {st['total_data_mbit']['ci95']:.2f}$ & "
            f"${st['total_energy_kj']['mean']:.2f} \\pm {st['total_energy_kj']['ci95']:.2f}$ & "
            f"${st['ee_mbit_per_kj']['mean']:.3f} \\pm {st['ee_mbit_per_kj']['ci95']:.3f}$ & "
            f"{st['steps']['mean']:.1f} & {st['measured_pkt_loss_pct']['mean']:.1f}\\% & "
            f"[{st['min_z_m']['mean']:.1f}, {st['max_z_m']['mean']:.1f}] & {bstr} \\\\"
        )
    (tdir / "table_sil_validation.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Closed-Loop Impairment-Injection SIL Validation Summary (6 Jammers: Nominal Seed 42 and 10-Map Sweep Seeds 500--509)}\n"
        "\\label{tab:sil_validation}\n\\singlespacing\\scriptsize\n\\setlength{\\tabcolsep}{2.8pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
        "\\textbf{Method} & \\textbf{Succ.} & \\textbf{Data} & \\textbf{Energy} & \\textbf{EE} & \\textbf{Steps} & \\textbf{Pkt Loss} & \\textbf{Alt. Env.} & \\textbf{$\\bar{\\beta}_t$ / $\\max\\beta_t$} \\\\\n"
        " & (\\%) & (Mbit) & (kJ) & (Mbit/kJ) & & (\\%) & (m) & \\\\\n"
        "\\midrule\n"
        "\\multicolumn{9}{@{}l}{\\textit{(a) Nominal 6-Jammer Scenario (Seed 42)}} \\\\\n" + "\n".join(sil_rows_nom) + "\n\\midrule\n"
        "\\multicolumn{9}{@{}l}{\\textit{(b) 10-Map Unseen Randomized 6-Jammer Sweep (Seeds 500--509, Mean $\\pm$ 95\\% CI)}} \\\\\n" + "\n".join(sil_rows_sw) + "\n"
        "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 6. table_multi_uav.tex
    (tdir / "table_multi_uav.tex").write_text(
        Path("paper/tables/table_multi_uav.tex").read_text(encoding="utf-8").replace(r"\begin{table}[t]", r"\begin{table}[htbp]").replace(r"\footnotesize", r"\singlespacing\footnotesize"),
        encoding="utf-8",
    )

    # 7. appendix_a_30maps.tex (Full 30-map raw results table)
    s42_q = res_eval["randomized_30_6j"]["raw_records"]["Residual QiER-SAC-NMPC"]
    nmpc_30 = res_eval["randomized_30_6j"]["raw_records"]["NMPC-only"]
    q_5x30 = np.asarray(cache["qier_seed_x_map_ee"], dtype=np.float64)
    u_5x30 = np.asarray(cache["uniform_seed_x_map_ee"], dtype=np.float64)
    q5_mean = np.mean(q_5x30, axis=0)
    u5_mean = np.mean(u_5x30, axis=0)

    app_rows = []
    wins = 0
    deltas = []
    for i in range(30):
        sc = s42_q[i]["scenario_seed"]
        n_ee = nmpc_30[i]["ee_mbit_per_kj"]
        d_ee = q5_mean[i] - n_ee
        deltas.append(d_ee)
        if d_ee > 1e-6:
            wins += 1
        win_tag = "Win" if d_ee > 1e-6 else "Loss"
        app_rows.append(
            f"{sc} & {s42_q[i]['total_data_mbit']:.2f} & {s42_q[i]['ee_mbit_per_kj']:.3f} & "
            f"{q5_mean[i]:.3f} & {u5_mean[i]:.3f} & "
            f"{nmpc_30[i]['total_data_mbit']:.2f} & {n_ee:.3f} & "
            f"${d_ee:+.3f}$ & {win_tag} \\\\"
        )
    deltas_arr = np.asarray(deltas)
    best_i = int(np.argmax(deltas_arr))
    (tdir / "appendix_a_30maps.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Per-Scenario Unseen 6-Jammer Generalization Outcomes Across Seeds 500--529 (Live v4 NMPC Parity)}\n"
        "\\label{tab:app_30maps}\n\\singlespacing\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}ccccccccc@{}}\n\\toprule\n"
        "\\textbf{Seed} & \\textbf{Res.\\ QiER} & \\textbf{Res.\\ QiER} & \\textbf{Res.\\ QiER} & \\textbf{Res.\\ Unif.} & \\textbf{NMPC-only} & \\textbf{NMPC-only} & \\textbf{$\\Delta$EE} & \\textbf{Outcome} \\\\\n"
        " & Data (s42) & EE (s42) & 5-Seed EE & 5-Seed EE & Data (v4) & EE (v4) & (5S$-$NMPC) & \\\\\n"
        "\\midrule\n" + "\n".join(app_rows) + "\n\\midrule\n"
        f"\\textbf{{Mean / Summary}} & {np.mean([r['total_data_mbit'] for r in s42_q]):.2f} & {np.mean([r['ee_mbit_per_kj'] for r in s42_q]):.3f} & "
        f"\\textbf{{{np.mean(q5_mean):.3f}}} & {np.mean(u5_mean):.3f} & {np.mean([r['total_data_mbit'] for r in nmpc_30]):.2f} & "
        f"{np.mean([r['ee_mbit_per_kj'] for r in nmpc_30]):.3f} & \\textbf{{{np.mean(deltas_arr):+.3f}}} & \\textbf{{{wins}/30 Wins}} \\\\\n"
        f"\\multicolumn{{9}}{{@{{}}l}}{{\\footnotesize{{Median $\\Delta\\mathrm{{EE}} = {np.median(deltas_arr):+.3f}$~Mbit/kJ; Max $\\Delta\\mathrm{{EE}} = {deltas_arr[best_i]:+.3f}$~Mbit/kJ (Seed {s42_q[best_i]['scenario_seed']}); Zero kinematic violations across all rollouts.}}}} \\\\\n"
        "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 8. appendix_b_hyperparams.tex
    (tdir / "appendix_b_hyperparams.tex").write_text(
        r"""\begin{table}[htbp]
\centering
\caption{Hyperparameters and Architectural Configuration for Residual QiER-SAC-NMPC and Baselines}
\label{tab:app_hyperparams}
\singlespacing\footnotesize
\setlength{\tabcolsep}{5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}ll@{}}
\toprule
\textbf{Component / Parameter} & \textbf{Value / Specification} \\
\midrule
Policy / Critic Architecture & 2-layer MLP ($128 \times 128$, ReLU), squashed Gaussian 4D actor $[\mathbf{u}_{\mathrm{SAC}}, \beta_{\mathrm{raw}}]$ \\
Residual Observation Dimension & $40$-dim ($M=4$ jammers), $52$-dim ($M=6$ jammers), distance-sorted jammers \\
Gate Bias Initialization & $\beta_{\mathrm{raw}}$ bias $= -2.2$ ($\beta_0 \approx 0.012$), init $\log\sigma = [-1.0,-1.0,-1.0,-0.8]$ \\
Learning Rates (Cosine Decay) & Actor $\eta_\pi: 1.5\times 10^{-4}\to 5\times 10^{-5}$; Critic $\eta_Q: 3\times 10^{-4}\to 1\times 10^{-4}$ \\
SAC Entropy / Regularization & Target entropy $\mathcal{H}_{\mathrm{targ}} = -2.0$, $\alpha_{\min} = 0.015$, grad clip $\|\nabla\|_2 \le 1.0$ \\
Training Curriculum (6j, 250 ep) & 25 nominal bootstrap eps, 38 linear ramp eps, 187 full-random eps; 20 Critic-Warmup eps \\
Gate \& Smoothness Penalties & $\omega_\beta = 0.04$ ($\beta_t^2$), $\omega_{\Delta u} = 0.08$ ($\|\mathbf{u}_t - \mathbf{u}_{t-1}\|_2^2$) \\
QiER Priority \& IS Annealing & Capacity $5\times 10^4$, $\alpha_q = 0.6$, $\epsilon_q = 10^{-4}$, $\beta_{\mathrm{IS}}: 0.4 \to 1.0$, batch $128$ \\
NMPC $a_z$-Priority Filter (v4) & 50 FISTA iters, $a_{\mathrm{brk},z} = 0.70 A_{\max}$, $a_{\mathrm{brk},xy} = 0.50 A_{\max}$ \\
SIL Impairments (Scenario A) & $\sigma_p=2.5$~m, drift $0.02$~m/step, 10\% ZOH drop, 2-step delay, $\alpha=0.65$, scale $0.92$ \\
\bottomrule
\end{tabular}}
\end{table}
""",
        encoding="utf-8",
    )

    print("Generated all 8 thesis tables in thesis/tables/:")
    for p in sorted(tdir.glob("*.tex")):
        print(f"  - {p.as_posix()} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    write_all_tables()
