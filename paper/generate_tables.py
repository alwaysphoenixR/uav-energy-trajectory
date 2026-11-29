"""
Module: paper.generate_tables
Auto-generates LaTeX tables directly from configs.sim_config.SimConfig so reported
simulation and propulsion parameters in paper/main.tex match code constants 100%.
"""
from pathlib import Path
from configs.sim_config import SimConfig


_TABLE_TEMPLATE = r"""\begin{table}[t]
\centering
\caption{Simulation, Channel, Jammer, and Propulsion Parameters}
\label{tab:sim_params}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lll@{}}
\toprule
\textbf{Parameter} & \textbf{Symbol} & \textbf{Value} \\
\midrule
Airspace Volume & $X_{\max}\!\times\!Y_{\max}\!\times\!Z_{\max}$ & $__XMAX__\!\times\!__YMAX__\!\times\!__ZMAX__\text{ m}^3$ \\
Start / Destination & $\mathbf{p}_0, \mathbf{p}_f$ & $(__XS__,__YS__,__ZS__), (__XD__,__YD__,__ZD__)\text{ m}$ \\
IoT Node / Quota & $\mathbf{p}_{\text{IoT}}, R_{\text{req}}$ & $(__XI__,__YI__,0)\text{ m},\; __RREQ__\text{ Mbit}$ \\
Time Step / Horizon & $\Delta t, N_{\max}$ & $__DT__\text{ s},\; __MAXSTEPS__$ \\
Kinematic Limits & $V_{\max}, A_{\max}, k_d$ & $__VMAX__\text{ m/s},\; __AMAX__\text{ m/s}^2,\; __KD__\text{ s}^{-1}$ \\
Altitude Envelope & $[Z_{\min}, Z_{\max}]$ & $[__ZMIN__, __ZMAXA__]\text{ m}$ \\
Transmit Powers & $P_{\text{IoT}}, P_{\text{jam}}$ & $__PIOT__\text{ W},\; __PJAM__\text{ W}$ \\
Channel Constants & $\rho_0, \eta, \sigma^2, B$ & $__RHO0__,\; __ETA__,\; __NOISE__\text{ W},\; __BW__\text{ MHz}$ \\
Predictive Jammers & $M, \theta_{\text{th}}, \kappa, L_{\text{obs}}, \sigma_{\text{obs}}$ & $__MJAM__,\; __THETA__^\circ,\; __KAPPA__,\; __LOBS__,\; __SIGOBS__\text{ m}$ \\
NMPC Tracker & $N_{\text{mpc}}, L_{\text{step}}, Q, R$ & $__NMPC__,\; __LSTEP__\text{ m},\; __QW__\mathbf{I}_3,\; __RW__\mathbf{I}_3$ \\
Hover / Profile / Ind. & $P_{\text{hover}}, P_0, P_i$ & $__PHOV__\text{ W},\; __P0__\text{ W},\; __PI__\text{ W}$ \\
Rotor \& Drag & $U_{\text{tip}}, v_0, d_0, s, A$ & $__UTIP__\text{ m/s}, __V0__\text{ m/s}, __D0__, __SROT__, __ADISK__\text{ m}^2$ \\
Battery Capacity & $E_{\text{batt}}$ & $__EBATT__\text{ kJ}$ \\
\bottomrule
\end{tabular}
\end{table}
"""


def _tex_sci(val: float) -> str:
    mant_str, exp_str = f"{val:.0e}".split("e")
    mant = int(mant_str)
    exp = int(exp_str)
    if mant == 1:
        return rf"10^{{{exp}}}"
    return rf"{mant}\!\times\!10^{{{exp}}}"


def generate_params_table(
    cfg: SimConfig | None = None,
    out_path: str | Path = "paper/tables/table_params.tex",
) -> Path:
    cfg = cfg if cfg is not None else SimConfig()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    replacements = {
        "__XMAX__": f"{int(cfg.space_bounds[0])}",
        "__YMAX__": f"{int(cfg.space_bounds[1])}",
        "__ZMAX__": f"{int(cfg.space_bounds[2])}",
        "__XS__": f"{int(cfg.p_start[0])}",
        "__YS__": f"{int(cfg.p_start[1])}",
        "__ZS__": f"{int(cfg.p_start[2])}",
        "__XD__": f"{int(cfg.p_dest[0])}",
        "__YD__": f"{int(cfg.p_dest[1])}",
        "__ZD__": f"{int(cfg.p_dest[2])}",
        "__XI__": f"{int(cfg.p_iot[0])}",
        "__YI__": f"{int(cfg.p_iot[1])}",
        "__RREQ__": f"{cfg.r_required_mbit:.1f}",
        "__DT__": f"{cfg.dt:.1f}",
        "__MAXSTEPS__": f"{cfg.max_steps}",
        "__VMAX__": f"{cfg.v_max:.1f}",
        "__AMAX__": f"{cfg.a_max:.1f}",
        "__KD__": f"{cfg.k_d:.2f}",
        "__ZMIN__": f"{cfg.z_min:.0f}",
        "__ZMAXA__": f"{cfg.z_max:.0f}",
        "__PIOT__": f"{cfg.p_iot_w:.1f}",
        "__PJAM__": f"{cfg.p_jam_w:.1f}",
        "__RHO0__": _tex_sci(cfg.rho_0),
        "__ETA__": f"{cfg.eta:.1f}",
        "__NOISE__": _tex_sci(cfg.noise_w),
        "__BW__": f"{cfg.bandwidth_hz / 1e6:.0f}",
        "__MJAM__": f"{cfg.num_jammers}",
        "__THETA__": f"{cfg.theta_th_deg:.0f}",
        "__KAPPA__": f"{cfg.kappa_gain:.0f}",
        "__LOBS__": f"{cfg.l_obs}",
        "__SIGOBS__": f"{cfg.sigma_obs:.1f}",
        "__NMPC__": f"{cfg.n_mpc}",
        "__LSTEP__": f"{cfg.l_step:.1f}",
        "__QW__": f"{cfg.q_weight:.0f}",
        "__RW__": f"{cfg.r_weight:.0f}",
        "__PHOV__": f"{cfg.p_hover:.2f}",
        "__P0__": f"{cfg.p0:.2f}",
        "__PI__": f"{cfg.pi:.2f}",
        "__UTIP__": f"{cfg.u_tip:.0f}",
        "__V0__": f"{cfg.v0:.2f}",
        "__D0__": f"{cfg.d0:.1f}",
        "__SROT__": f"{cfg.s_rotor:.2f}",
        "__ADISK__": f"{cfg.a_disk:.3f}",
        "__EBATT__": f"{cfg.battery_capacity_j / 1000.0:.1f}",
    }

    tex = _TABLE_TEMPLATE
    for key, val in replacements.items():
        tex = tex.replace(key, val)

    out_file.write_text(tex, encoding="utf-8")
    return out_file


if __name__ == "__main__":
    path = generate_params_table()
    print(f"Generated {path}")
