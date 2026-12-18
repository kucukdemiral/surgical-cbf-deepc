"""3D MuJoCo Surgical Operating Field & Articulated Robotic Manipulator Renderer.

Constructs a rich 3D MuJoCo XML scene featuring:
  - Sterile surgical drape & recessed operating window,
  - Sculpted compliant liver parenchyma lobe + visibly distinct stiff fibrotic
    tumor-margin zone (x >= 15 mm),
  - Articulated robotic surgical arm descending through a metallic trocar port
    with exact real-time inverse kinematics to match end-effector pose (x, y, theta),
  - Breathing (0.22 Hz) and cardiac-pulsing (1.10 Hz) 3D hepatic arteries, portal
    vein, nerve bundle, and bile duct surrounded by translucent CBF safety halos,
  - Glowing target biopsy sites & live trajectory trail.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import mujoco
import numpy as np

from src.adaptive_lasso_deepc import SurgicalSimResult
from src.surgical_plant import AnatomicalObstacle, SurgicalConfig, SurgicalScenario


def _kind_rgba(kind: str) -> Tuple[str, str]:
    """Return (vessel_rgba, cbf_halo_rgba) for each anatomical structure type."""
    if kind == "artery":
        return "0.86 0.10 0.14 1.0", "1.00 0.25 0.20 0.18"
    if kind == "vein":
        return "0.14 0.34 0.78 1.0", "0.28 0.58 1.00 0.16"
    if kind == "nerve":
        return "0.94 0.72 0.12 1.0", "1.00 0.82 0.20 0.18"
    return "0.22 0.62 0.32 1.0", "0.35 0.85 0.45 0.16"


def build_surgical_mujoco_xml(
    scenario: SurgicalScenario,
    cfg: SurgicalConfig,
    n_trail: int = 80,
) -> str:
    """Generate procedural MuJoCo MJCF XML for the 3D robotic surgical scene."""
    obs_mats: List[str] = []
    obs_bodies: List[str] = []
    for j, obs in enumerate(scenario.obstacles):
        v_rgba, h_rgba = _kind_rgba(obs.kind)
        r0 = obs.radius0
        r_halo = r0 + cfg.probe_radius
        obs_mats.append(
            f'<material name="obs_core_mat_{j}" rgba="{v_rgba}" shininess="0.88" specular="0.75"/>\n'
            f'        <material name="obs_halo_mat_{j}" rgba="{h_rgba}" shininess="0.30"/>'
        )
        obs_bodies.append(f"""
        <body name="obs_{j}" mocap="true" pos="{obs.x0:.4f} {obs.y0:.4f} 0.014">
            <!-- Critical anatomical vessel / nerve core -->
            <geom name="obs_core_{j}" type="capsule" fromto="0 0 -0.010 0 0 0.016"
                  size="{r0:.4f}" material="obs_core_mat_{j}"
                  contype="0" conaffinity="0"/>
            <!-- Translucent Discrete-Time CBF safety keep-out halo (r_o + r_r) -->
            <geom name="obs_halo_{j}" type="cylinder" pos="0 0 0.004"
                  size="{r_halo:.4f} 0.016" material="obs_halo_mat_{j}"
                  contype="0" conaffinity="0"/>
        </body>""")

    # Target biopsy waypoint markers
    wp_geoms: List[str] = []
    if scenario.waypoints:
        for idx, (wx, wy, _) in enumerate(scenario.waypoints):
            wp_geoms.append(
                f'<geom name="wp_{idx}" type="cylinder" pos="{wx:.4f} {wy:.4f} 0.0145" '
                f'size="0.0055 0.0012" rgba="0.08 0.92 0.58 0.88" contype="0" conaffinity="0"/>'
            )

    # Live 3D trajectory breadcrumb beads (mocap pool updated during rendering)
    trail_bodies: List[str] = []
    for i in range(n_trail):
        trail_bodies.append(
            f'<body name="trail_{i}" mocap="true" pos="0 0 -1.0">'
            f'<geom type="sphere" size="0.0020" rgba="0.16 0.96 0.72 0.85" '
            f'contype="0" conaffinity="0"/></body>'
        )

    xml = f"""
<mujoco model="surgical_cbf_deepc">
    <compiler angle="radian"/>
    <visual>
        <global offwidth="1280" offheight="960"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.30 0.30 0.34" diffuse="0.55 0.55 0.58" specular="0.35 0.35 0.38"/>
        <rgba haze="0.04 0.07 0.11 1"/>
    </visual>
    <asset>
        <texture name="drape_tex" type="2d" builtin="checker" rgb1="0.06 0.24 0.30" rgb2="0.05 0.21 0.27" width="128" height="128"/>
        <material name="drape_mat" texture="drape_tex" texrepeat="12 12" roughness="0.85" specular="0.08"/>
        <material name="tissue_soft" rgba="0.72 0.28 0.26 1.0" shininess="0.82" specular="0.65" reflectance="0.08"/>
        <material name="tissue_fibrotic" rgba="0.78 0.44 0.38 1.0" shininess="0.70" specular="0.48" reflectance="0.05"/>
        <material name="titanium" rgba="0.78 0.82 0.86 1.0" shininess="0.92" specular="0.85" reflectance="0.18"/>
        <material name="sterile_white" rgba="0.94 0.96 0.98 1.0" shininess="0.65" specular="0.45"/>
        <material name="carbon_joint" rgba="0.18 0.22 0.28 1.0" shininess="0.75" specular="0.50"/>
        <material name="ring_steel" rgba="0.74 0.80 0.85 1.0" shininess="0.90" specular="0.80"/>
        <material name="cavity_mat" rgba="0.42 0.14 0.15 1.0" shininess="0.70"/>
        <material name="tip_mat" rgba="0.10 0.95 0.65 1.0" shininess="0.95" specular="0.90"/>
        {"".join(obs_mats)}
    </asset>

    <worldbody>
        <!-- Overhead surgical OR shadowless spotlight + fill lights -->
        <light name="or_main" pos="0.04 -0.14 0.42" dir="-0.10 0.32 -1.0"
               diffuse="0.95 0.96 1.0" specular="0.85 0.85 0.90" directional="false" cutoff="55"/>
        <light name="or_rim" pos="-0.22 0.18 0.28" dir="0.55 -0.45 -0.70"
               diffuse="0.40 0.52 0.65" specular="0.45 0.50 0.55" directional="false" cutoff="70"/>
        <light name="endo_fill" pos="0.16 0.12 0.18" dir="-0.6 -0.4 -0.7"
               diffuse="0.35 0.30 0.30" specular="0.30 0.25 0.25" directional="false" cutoff="65"/>

        <camera name="or_hero" pos="0.02 -0.215 0.175" xyaxes="1 0 0 0 0.62 0.78" fovy="44"/>
        <camera name="endo_top" pos="0.00 -0.015 0.265" xyaxes="1 0 0 0 1 0.05" fovy="46"/>

        <!-- Operating table & sterile blue surgical drape -->
        <geom name="table_drape" type="plane" pos="0 0 0" size="0.8 0.8 0.01" material="drape_mat"/>

        <!-- Sterile surgical retractor ring framing the 22 cm operative field -->
        <geom name="ring_base" type="cylinder" pos="0 0 0.004" size="0.118 0.004"
              material="ring_steel" contype="0" conaffinity="0"/>
        <geom name="cavity_bed" type="cylinder" pos="0 0 0.006" size="0.108 0.004"
              material="cavity_mat" contype="0" conaffinity="0"/>

        <!-- Sculpted compliant organ parenchyma (left/center soft tissue) -->
        <geom name="lobe_main" type="ellipsoid" pos="-0.018 -0.004 0.002"
              size="0.092 0.088 0.013" material="tissue_soft" contype="0" conaffinity="0"/>
        <geom name="lobe_upper" type="ellipsoid" pos="-0.032 0.042 0.003"
              size="0.056 0.044 0.011" material="tissue_soft" contype="0" conaffinity="0"/>
        <!-- Stiff fibrotic tumor-margin region (right lobe x >= 15 mm, visibly distinct) -->
        <geom name="lobe_fibrotic" type="ellipsoid" pos="0.044 0.010 0.0028"
              size="0.055 0.072 0.012" material="tissue_fibrotic" contype="0" conaffinity="0"/>
        <geom name="tumor_margin_ring" type="cylinder" pos="0.046 0.012 0.0142"
              size="0.042 0.0006" rgba="0.96 0.78 0.30 0.28" contype="0" conaffinity="0"/>

        <!-- Static robotic base column & trocar cannula collar outside operative field -->
        <body name="robot_pedestal" pos="0.165 0.135 0.0">
            <geom type="cylinder" pos="0 0 0.11" size="0.024 0.11" material="sterile_white"/>
            <geom type="sphere" pos="0 0 0.22" size="0.027" material="carbon_joint"/>
        </body>

        <!-- Trocar RCM entry port -->
        <body name="trocar_port" pos="0.085 0.095 0.145">
            <geom type="cylinder" pos="0 0 0" size="0.011 0.016" material="titanium"/>
            <geom type="cylinder" pos="0 0 0.016" size="0.014 0.004" rgba="0.06 0.58 0.56 1.0"/>
        </body>

        <!-- Articulated robotic upper arm & wrist link (updated via IK mocap) -->
        <body name="arm_upper" mocap="true" pos="0.12 0.11 0.19">
            <geom name="arm_upper_geom" type="capsule" fromto="0 0 0 0 0 0.05" size="0.012" material="sterile_white"/>
            <geom name="arm_elbow" type="sphere" pos="0 0 0.05" size="0.015" material="carbon_joint"/>
        </body>

        <!-- Laparoscopic instrument shaft & precision micro-surgical probe tip -->
        <body name="probe_shaft" mocap="true" pos="0 0 0.05">
            <geom name="shaft_geom" type="capsule" fromto="0 0 0 0 0 0.18" size="0.0032" material="titanium"/>
            <geom name="collar_geom" type="cylinder" pos="0 0 0.014" size="0.0052 0.006" material="carbon_joint"/>
            <!-- Surgical probe tip (changes color from emerald to amber when CBF intervenes!) -->
            <geom name="probe_tip" type="sphere" pos="0 0 0.0" size="{cfg.probe_radius:.4f}"
                  material="tip_mat"/>
            <!-- Active laser ring around probe tip -->
            <geom name="probe_ring" type="cylinder" pos="0 0 -0.003" size="{cfg.probe_radius + 0.0025:.4f} 0.0008"
                  rgba="0.15 1.0 0.72 0.65" contype="0" conaffinity="0"/>
        </body>

        <!-- Target biopsy waypoint markers -->
        {"".join(wp_geoms)}

        <!-- Anatomical keep-out structures (breathing & pulsing) -->
        {"".join(obs_bodies)}

        <!-- Live trajectory breadcrumbs -->
        {"".join(trail_bodies)}
    </worldbody>
</mujoco>
"""
    return xml


def _quat_from_z_axis(direction: np.ndarray) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] aligning local +z with `direction`."""
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    d /= norm
    z_axis = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z_axis, d), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z_axis, d)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(dot)
    return np.array([np.cos(angle / 2.0), *(np.sin(angle / 2.0) * axis)])


def render_mujoco_surgical_frames(
    result: SurgicalSimResult,
    scenario: SurgicalScenario,
    cfg: SurgicalConfig,
    frame_indices: List[int],
    width: int = 760,
    height: int = 580,
    camera: str = "or_hero",
) -> List[np.ndarray]:
    """Render 3D MuJoCo frames of the robotic surgical arm & breathing organs."""
    n_trail = 80
    xml = build_surgical_mujoco_xml(scenario, cfg, n_trail=n_trail)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    # Cache mocap & geom IDs
    trocar_pos = np.array([0.085, 0.095, 0.145], dtype=float)
    shoulder_pos = np.array([0.165, 0.135, 0.220], dtype=float)

    shaft_mid = model.body("probe_shaft").mocapid[0]
    upper_mid = model.body("arm_upper").mocapid[0]
    obs_mids = [model.body(f"obs_{j}").mocapid[0] for j in range(len(scenario.obstacles))]
    obs_core_gids = [model.geom(f"obs_core_{j}").id for j in range(len(scenario.obstacles))]
    obs_halo_gids = [model.geom(f"obs_halo_{j}").id for j in range(len(scenario.obstacles))]
    obs_halo_mids = [model.material(f"obs_halo_mat_{j}").id for j in range(len(scenario.obstacles))]
    trail_mids = [model.body(f"trail_{i}").mocapid[0] for i in range(n_trail)]

    tip_mat_id = model.material("tip_mat").id
    ring_gid = model.geom("probe_ring").id
    upper_gid = model.geom("arm_upper_geom").id
    elbow_gid = model.geom("arm_elbow").id

    frames: List[np.ndarray] = []
    surface_z = 0.019

    for k in frame_indices:
        x_r, y_r, _ = result.zeta_true[k]
        tip_pos = np.array([x_r, y_r, surface_z], dtype=float)

        # RCM Trocar kinematics: shaft passes strictly from tip through trocar_pos
        shaft_dir = trocar_pos - tip_pos
        shaft_dir /= np.linalg.norm(shaft_dir)
        shaft_top = tip_pos + 0.185 * shaft_dir

        data.mocap_pos[shaft_mid] = tip_pos
        data.mocap_quat[shaft_mid] = _quat_from_z_axis(shaft_dir)

        # Upper articulated arm links shoulder_pos -> shaft_top
        arm_vec = shaft_top - shoulder_pos
        arm_len = float(np.linalg.norm(arm_vec))
        data.mocap_pos[upper_mid] = shoulder_pos
        data.mocap_quat[upper_mid] = _quat_from_z_axis(arm_vec)
        model.geom_pos[upper_gid] = np.array([0.0, 0.0, 0.5 * arm_len])
        model.geom_size[upper_gid, 1] = 0.5 * arm_len
        model.geom_pos[elbow_gid] = np.array([0.0, 0.0, arm_len])

        # Highlight probe tip amber-red whenever Discrete-Time CBF-QP intervenes!
        if result.cbf_active[k]:
            model.mat_rgba[tip_mat_id] = np.array([1.0, 0.56, 0.10, 1.0])
            model.geom_rgba[ring_gid] = np.array([1.0, 0.42, 0.08, 0.85])
        else:
            model.mat_rgba[tip_mat_id] = np.array([0.10, 0.95, 0.65, 1.0])
            model.geom_rgba[ring_gid] = np.array([0.15, 1.00, 0.72, 0.60])

        # Update breathing & cardiac-pulsing anatomical obstacles
        for j, obs in enumerate(scenario.obstacles):
            xo, yo, ro = result.obs_states[k, j]
            data.mocap_pos[obs_mids[j]] = np.array([xo, yo, 0.014])
            model.geom_size[obs_core_gids[j], 0] = ro
            model.geom_size[obs_halo_gids[j], 0] = ro + cfg.probe_radius
            # Brighten halo when probe approaches within 8 mm of barrier
            h_j = result.h_vals[k, j]
            base_alpha = 0.45 if h_j < 0.008 else 0.18
            model.mat_rgba[obs_halo_mids[j], 3] = base_alpha

        # Update 3D trajectory trail beads on organ surface
        hist_idx = np.linspace(0, k, min(n_trail, k + 1), dtype=int)
        for ti in range(n_trail):
            if ti < len(hist_idx):
                hk = int(hist_idx[ti])
                data.mocap_pos[trail_mids[ti]] = np.array([
                    result.zeta_true[hk, 0],
                    result.zeta_true[hk, 1],
                    0.0152,
                ])
            else:
                data.mocap_pos[trail_mids[ti]] = np.array([0.0, 0.0, -1.0])

        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())

    renderer.close()
    return frames
