"""Nonlinear Viscoelastic Soft-Tissue Surgical Environment & Breathing No-Go Zones.

Simulates a 3-DOF laparoscopic robotic surgical end-effector navigating a
compliant abdominal organ (liver parenchyma + stiff fibrotic tumor margin)
with breathing-induced (~0.22 Hz) and cardiac-pulsing (~1.10 Hz) anatomical
keep-out zones (hepatic arteries, portal vein, nerve bundle).

The true plant physics (Kelvin-Voigt viscoelastic compliance, anisotropic fiber
deflection, spatially varying fibrotic stiffness jump, respiratory drift, and
actuator drag) are 100% UNKNOWN to the Adaptive-Lasso CBF-DeePC controller.

Theory reference:
    A. C. Erust, F. Y. Tascikaraoglu, and I. B. Kucukdemiral,
    "Safety-critical data-enabled predictive control for wheeled mobile robot,"
    ISA Transactions 170 (2026) 92-101.
    https://doi.org/10.1016/j.isatra.2026.01.035
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class AnatomicalObstacle:
    """Static or breathing/pulsing anatomical keep-out zone (artery, vein, nerve)."""

    name: str
    kind: str                 # 'artery', 'vein', 'nerve', 'duct'
    x0: float                 # Mean center x [m]
    y0: float                 # Mean center y [m]
    radius0: float            # Mean radius [m]
    breath_amp_x: float = 0.0 # Respiratory displacement amplitude x [m]
    breath_amp_y: float = 0.0 # Respiratory displacement amplitude y [m]
    breath_freq: float = 0.22 # Respiratory frequency [Hz] (~13.2 breaths/min)
    breath_phase: float = 0.0 # Phase offset [rad]
    pulse_amp: float = 0.0    # Cardiac radial pulsation amplitude [m]
    pulse_freq: float = 1.10  # Cardiac frequency [Hz] (66 bpm)
    pulse_phase: float = 0.0  # Cardiac phase offset [rad]

    def state_at(self, t: float) -> Tuple[float, float, float]:
        """Return (x_o(t), y_o(t), r_o(t)) at time t [s]."""
        wb = 2.0 * np.pi * self.breath_freq
        wp = 2.0 * np.pi * self.pulse_freq
        x = self.x0 + self.breath_amp_x * np.sin(wb * t + self.breath_phase)
        y = self.y0 + self.breath_amp_y * np.sin(wb * t + self.breath_phase)
        r = self.radius0 + self.pulse_amp * np.sin(wp * t + self.pulse_phase)
        return float(x), float(y), float(r)

    def velocity_at(self, t: float) -> Tuple[float, float, float]:
        """Return time derivatives (dx_o/dt, dy_o/dt, dr_o/dt) at time t [s]."""
        wb = 2.0 * np.pi * self.breath_freq
        wp = 2.0 * np.pi * self.pulse_freq
        vx = self.breath_amp_x * wb * np.cos(wb * t + self.breath_phase)
        vy = self.breath_amp_y * wb * np.cos(wb * t + self.breath_phase)
        vr = self.pulse_amp * wp * np.cos(wp * t + self.pulse_phase)
        return float(vx), float(vy), float(vr)


@dataclass(frozen=True)
class SurgicalConfig:
    """Physical parameters of the laparoscopic surgical operative field."""

    dt: float = 0.10                  # Sampling period delta_t [s] (10 Hz)
    probe_radius: float = 0.0055      # Surgical probe tip radius r_r [m] (5.5 mm)
    # Control velocity limits u = [v_x, v_y, omega_r] in U
    v_max: float = 0.036              # Max linear tip speed [m/s] (36 mm/s)
    omega_max: float = 1.25           # Max instrument yaw rate [rad/s]
    # Operative workspace bounds Y (200 mm x 200 mm organ bed)
    xy_bound: float = 0.105           # |x|, |y| <= 0.105 m
    theta_bound: float = np.pi        # |theta| <= pi rad

    # Unknown nonlinear viscoelastic tissue parameters (hidden from controller!)
    fibrotic_x_center: float = 0.015  # Soft parenchyma (x < 15 mm) -> stiff fibrotic zone (x >= 15 mm)
    fibrotic_width: float = 0.018     # Smooth transition width [m]
    mobility_soft: float = 0.94       # Mobility factor in soft parenchyma
    mobility_fibrotic: float = 0.64   # Reduced mobility in stiff fibrotic scar tissue
    aniso_coupling_soft: float = 0.04 # Mild fiber cross-coupling in soft tissue
    aniso_coupling_fib: float = 0.18  # Strong anisotropic deflection in fibrotic scar
    elastic_pull_soft: float = 0.035  # Gentle tissue restoring rate [1/s]
    elastic_pull_fib: float = 0.115   # Stiffer elastic restoring rate [1/s]
    breath_drift_amp: float = 0.0018  # Background organ respiratory drift [m/s]
    breath_freq: float = 0.22         # Respiratory frequency [Hz]
    noise_std_xy: float = 0.00022     # Optical/EM surgical tracker noise [m] (0.22 mm)
    noise_std_th: float = 0.0035      # Orientation tracker noise [rad]

    @property
    def u_max(self) -> np.ndarray:
        return np.array([self.v_max, self.v_max, self.omega_max], dtype=float)

    @property
    def y_max(self) -> np.ndarray:
        return np.array([self.xy_bound, self.xy_bound, self.theta_bound], dtype=float)


def fibrotic_factor(x: float, y: float, cfg: SurgicalConfig) -> float:
    """Smooth spatial tissue stiffness field s(x, y) in [0, 1].

    0 = soft healthy liver parenchyma, 1 = stiff fibrotic scar / tumor margin.
    """
    z = (x - cfg.fibrotic_x_center + 0.25 * y) / cfg.fibrotic_width
    return float(0.5 * (1.0 + np.tanh(z)))


def surgical_dynamics_rhs(
    zeta: np.ndarray,
    u: np.ndarray,
    t: float,
    cfg: SurgicalConfig,
) -> np.ndarray:
    """True continuous-time nonlinear compliant-tissue surgical dynamics (Eq. 1 + physics).

    Includes:
      - Body-to-world SE(2) rotation R(theta) (exact Eq. 1 structure),
      - Spatially varying soft-to-fibrotic mobility & anisotropic fiber coupling,
      - Nonlinear Kelvin-Voigt viscoelastic tissue restoring force,
      - Breathing-induced background organ drift.
    """
    x, y, th = float(zeta[0]), float(zeta[1]), float(zeta[2])
    vx, vy, om = float(u[0]), float(u[1]), float(u[2])

    s = fibrotic_factor(x, y, cfg)
    mob = cfg.mobility_soft * (1.0 - s) + cfg.mobility_fibrotic * s
    aniso = cfg.aniso_coupling_soft * (1.0 - s) + cfg.aniso_coupling_fib * s
    k_el = cfg.elastic_pull_soft * (1.0 - s) + cfg.elastic_pull_fib * s

    # Nonlinear tissue resistance & anisotropic cross-axis fiber deflection
    speed_norm = np.hypot(vx, vy)
    quad_drag = 1.0 / (1.0 + (2.0 + 4.5 * s) * speed_norm)
    vx_eff = mob * quad_drag * vx - aniso * vy
    vy_eff = aniso * vx + mob * quad_drag * vy
    om_eff = (0.95 - 0.16 * s) * om + 0.35 * s * vx  # Coupled tool-tissue torque

    c, sn = np.cos(th), np.sin(th)
    dx_kin = c * vx_eff - sn * vy_eff
    dy_kin = sn * vx_eff + c * vy_eff

    # Soft-tissue viscoelastic restoring pull (nonlinear cubic stiffening)
    r2 = x * x + y * y
    visco_x = -k_el * x * (1.0 + 18.0 * r2)
    visco_y = -k_el * y * (1.0 + 18.0 * r2)

    # Smooth respiratory background drift of organ surface
    wb = 2.0 * np.pi * cfg.breath_freq
    drift_x = cfg.breath_drift_amp * np.cos(wb * t)
    drift_y = 0.70 * cfg.breath_drift_amp * np.sin(wb * t + 0.4)

    return np.array([dx_kin + visco_x + drift_x, dy_kin + visco_y + drift_y, om_eff], dtype=float)


def rk4_step_surgical(
    zeta: np.ndarray,
    u: np.ndarray,
    t: float,
    cfg: SurgicalConfig,
    rng: np.random.Generator | None = None,
    substeps: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance true surgical plant by one sampling step dt using 10-substep RK4.

    Returns:
        (zeta_true_next, y_measured_next) where y_measured includes bounded tracker noise.
    """
    h = cfg.dt / substeps
    z = np.asarray(zeta, dtype=float).copy()
    u_clipped = np.clip(np.asarray(u, dtype=float), -cfg.u_max, cfg.u_max)

    for s in range(substeps):
        ts = t + s * h
        k1 = surgical_dynamics_rhs(z, u_clipped, ts, cfg)
        k2 = surgical_dynamics_rhs(z + 0.5 * h * k1, u_clipped, ts + 0.5 * h, cfg)
        k3 = surgical_dynamics_rhs(z + 0.5 * h * k2, u_clipped, ts + 0.5 * h, cfg)
        k4 = surgical_dynamics_rhs(z + h * k3, u_clipped, ts + h, cfg)
        z += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Wrap heading to [-pi, pi]
    z[2] = float((z[2] + np.pi) % (2.0 * np.pi) - np.pi)

    if rng is not None:
        noise = np.array([
            np.clip(rng.normal(0.0, cfg.noise_std_xy), -3.0 * cfg.noise_std_xy, 3.0 * cfg.noise_std_xy),
            np.clip(rng.normal(0.0, cfg.noise_std_xy), -3.0 * cfg.noise_std_xy, 3.0 * cfg.noise_std_xy),
            np.clip(rng.normal(0.0, cfg.noise_std_th), -3.0 * cfg.noise_std_th, 3.0 * cfg.noise_std_th),
        ])
        y_meas = z + noise
    else:
        y_meas = z.copy()

    return z, y_meas


def barrier_values(
    zeta: np.ndarray,
    obstacles: Tuple[AnatomicalObstacle, ...],
    t: float,
    probe_radius: float,
) -> np.ndarray:
    """Evaluate discrete-time CBF h_{c,j}(zeta, t) = ||p - p_{o,j}(t)|| - (r_r + r_{o,j}(t)) (Eq. 11)."""
    vals = np.empty(len(obstacles), dtype=float)
    for j, obs in enumerate(obstacles):
        xo, yo, ro = obs.state_at(t)
        vals[j] = np.hypot(zeta[0] - xo, zeta[1] - yo) - (probe_radius + ro)
    return vals


@dataclass(frozen=True)
class SurgicalScenario:
    """Definition of a complete robotic surgical benchmark scenario."""

    name: str
    title: str
    duration_active: float                  # Active surgical tracking duration [s]
    zeta_init: np.ndarray                   # Safe initial calibration pose [x, y, theta]
    obstacles: Tuple[AnatomicalObstacle, ...]
    ref_fn_name: str                        # 'circle_resection', 'fibrotic_point', 'biopsy_waypoints'
    waypoints: Tuple[Tuple[float, float, float], ...] = ()

    def reference_at(self, t_active: float) -> np.ndarray:
        """Return target pose y^f(t_active) = [x_ref, y_ref, theta_ref] at active time."""
        if self.ref_fn_name == "circle_resection":
            # 50 mm radius circular tumor-margin ablation path (Case 1 / Fig. 2)
            r_circ = 0.052
            omega = 2.0 * np.pi / 36.0
            ang = -np.pi + omega * t_active
            xr = r_circ * np.cos(ang)
            yr = r_circ * np.sin(ang)
            thr = 0.25 * np.sin(ang)
            return np.array([xr, yr, thr], dtype=float)

        if self.ref_fn_name == "fibrotic_point":
            # Single deep fibrotic biopsy target across breathing hepatic artery (Case 2 / Figs. 3-5)
            return np.array([0.056, 0.048, 0.20], dtype=float)

        if self.ref_fn_name == "biopsy_waypoints":
            # Multi-site sequential surgical biopsy corridor (Case 3 / Figs. 7-8)
            wps = self.waypoints
            n_wp = len(wps)
            seg_t = self.duration_active / n_wp
            idx = min(n_wp - 1, int(t_active // seg_t))
            return np.array(wps[idx], dtype=float)

        raise ValueError(f"Unknown ref_fn_name: {self.ref_fn_name}")


def build_surgical_scenario(name: str) -> SurgicalScenario:
    """Construct one of the three realistic laparoscopic surgical scenarios."""
    if name == "tumor_resection":
        # Case 1: Circular tumor-margin ablation with two breathing/pulsing arteries on path
        obstacles = (
            AnatomicalObstacle(
                name="Superior Hepatic Artery",
                kind="artery",
                x0=0.002, y0=0.052, radius0=0.0135,
                breath_amp_x=0.0035, breath_amp_y=0.0055, breath_freq=0.22, breath_phase=0.0,
                pulse_amp=0.0014, pulse_freq=1.10, pulse_phase=0.0,
            ),
            AnatomicalObstacle(
                name="Inferior Portal Vein",
                kind="vein",
                x0=-0.002, y0=-0.052, radius0=0.0145,
                breath_amp_x=0.0040, breath_amp_y=0.0050, breath_freq=0.22, breath_phase=1.1,
                pulse_amp=0.0006, pulse_freq=1.10, pulse_phase=0.5,
            ),
        )
        return SurgicalScenario(
            name=name,
            title="Case 1: Circular Tumor-Margin Laser Resection Around Breathing Vessels",
            duration_active=38.0,
            zeta_init=np.array([-0.052, 0.000, 0.0], dtype=float),
            obstacles=obstacles,
            ref_fn_name="circle_resection",
        )

    if name == "fibrotic_biopsy":
        # Case 2: Soft parenchyma -> fibrotic tumor core biopsy across breathing hepatic artery
        obstacles = (
            AnatomicalObstacle(
                name="Hepatic Artery Bifurcation",
                kind="artery",
                x0=0.000, y0=0.002, radius0=0.0160,
                breath_amp_x=0.0045, breath_amp_y=0.0065, breath_freq=0.22, breath_phase=0.3,
                pulse_amp=0.0016, pulse_freq=1.10, pulse_phase=0.0,
            ),
        )
        return SurgicalScenario(
            name=name,
            title="Case 2: Soft-to-Fibrotic Biopsy Crossing a Breathing Hepatic Artery",
            duration_active=28.0,
            zeta_init=np.array([-0.056, -0.048, 0.0], dtype=float),
            obstacles=obstacles,
            ref_fn_name="fibrotic_point",
        )

    if name == "multi_vessel_corridor":
        # Case 3 (Hero 3D MuJoCo + Blender Scene): Multi-site biopsy through 5 critical structures
        # Spaced so opposing breathing vessels always preserve a navigable >= 14 mm surgical corridor
        obstacles = (
            AnatomicalObstacle(
                name="Left Hepatic Artery",
                kind="artery",
                x0=-0.025, y0=-0.020, radius0=0.0115,
                breath_amp_x=0.0040, breath_amp_y=0.0055, breath_freq=0.22, breath_phase=0.0,
                pulse_amp=0.0014, pulse_freq=1.10, pulse_phase=0.0,
            ),
            AnatomicalObstacle(
                name="Main Portal Vein",
                kind="vein",
                x0=0.022, y0=0.016, radius0=0.0135,
                breath_amp_x=0.0038, breath_amp_y=0.0050, breath_freq=0.22, breath_phase=1.3,
                pulse_amp=0.0007, pulse_freq=1.10, pulse_phase=0.4,
            ),
            AnatomicalObstacle(
                name="Hepatic Nerve Plexus",
                kind="nerve",
                x0=-0.014, y0=0.042, radius0=0.0105,
                breath_amp_x=0.0048, breath_amp_y=0.0035, breath_freq=0.22, breath_phase=2.1,
                pulse_amp=0.0004, pulse_freq=1.10, pulse_phase=0.8,
            ),
            AnatomicalObstacle(
                name="Common Bile Duct",
                kind="duct",
                x0=0.042, y0=-0.030, radius0=0.0110,
                breath_amp_x=0.0022, breath_amp_y=0.0030, breath_freq=0.22, breath_phase=0.7,
                pulse_amp=0.0003, pulse_freq=1.10, pulse_phase=0.2,
            ),
            AnatomicalObstacle(
                name="Inferior Vena Cava",
                kind="vein",
                x0=-0.056, y0=0.028, radius0=0.0130,
                breath_amp_x=0.000, breath_amp_y=0.000, breath_freq=0.22, breath_phase=0.0,
                pulse_amp=0.0005, pulse_freq=1.10, pulse_phase=0.0,
            ),
        )
        waypoints = (
            (-0.024,  0.012,  0.15),   # Biopsy Site 1 (soft parenchyma corridor)
            ( 0.026,  0.048,  0.25),   # Biopsy Site 2 (upper fibrotic margin)
            ( 0.056,  0.004, -0.15),   # Biopsy Site 3 (deep fibrotic core)
            ( 0.004, -0.048,  0.00),   # Biopsy Site 4 (inferior lobe margin)
        )
        return SurgicalScenario(
            name=name,
            title="Case 3: Multi-Site Biopsy Corridor with 5 Breathing & Pulsing Critical Structures",
            duration_active=44.0,
            zeta_init=np.array([-0.062, -0.052, 0.0], dtype=float),
            obstacles=obstacles,
            ref_fn_name="biopsy_waypoints",
            waypoints=waypoints,
        )

    raise ValueError(f"Unknown surgical scenario '{name}'")


def scenario_summary(cfg: SurgicalConfig) -> Dict[str, object]:
    return {
        "dt_s": cfg.dt,
        "probe_radius_mm": cfg.probe_radius * 1e3,
        "v_max_mmps": cfg.v_max * 1e3,
        "omega_max_radps": cfg.omega_max,
        "workspace_mm": [-cfg.xy_bound * 1e3, cfg.xy_bound * 1e3],
        "mobility_soft": cfg.mobility_soft,
        "mobility_fibrotic": cfg.mobility_fibrotic,
        "aniso_coupling_soft": cfg.aniso_coupling_soft,
        "aniso_coupling_fib": cfg.aniso_coupling_fib,
        "breath_freq_hz": cfg.breath_freq,
        "noise_std_xy_mm": cfg.noise_std_xy * 1e3,
    }
