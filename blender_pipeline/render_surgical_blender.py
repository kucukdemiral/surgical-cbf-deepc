"""Photorealistic Blender 4.5 LTS Endoscopic Surgical Render Pipeline.

Reads frame-accurate closed-loop trajectories exported by `src.run_benchmark`
(`results/blender_surgical_recording.json`) and renders a photorealistic 3D
robotic laparoscopic surgical scene with:
  - Polar-displaced wet subsurface-scattering liver parenchyma transitioning
    smoothly into paler collagen-rich stiff fibrotic tumor-margin tissue,
  - Anatomically sculpted curved, glossy, breathing (0.22 Hz) and cardiac-
    pulsing (1.10 Hz) hepatic arteries, portal vein, nerve plexus & bile duct,
  - Augmented-reality holographic Discrete-Time CBF safety keep-out halos,
  - Articulated titanium & ceramic surgical manipulator descending through a
    metallic trocar RCM cannula with active micro-laser tip lighting,
  - Dramatic shadowless OR spotlight + endoscopic depth-of-field.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--hero-only", action="store_true")
    parser.add_argument("--hero-frame-idx", type=int, default=-1)
    return parser.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _set_input(node, names, value) -> None:
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        if nm in node.inputs:
            node.inputs[nm].default_value = value
            return


def _make_organ_material() -> bpy.types.Material:
    """Deep, glossy, wet subsurface-scattering living liver tissue + fibrotic margin."""
    mat = bpy.data.materials.new("WetOrganTissue")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])

    # Soft parenchyma (x < 15 mm) -> paler dense fibrotic margin (x >= 15 mm)
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = -0.002
    map_range.inputs["From Max"].default_value = 0.036
    map_range.clamp = True
    nt.links.new(sep_xyz.outputs["X"], map_range.inputs["Value"])

    # Multi-scale organic vascular mottling noise
    noise_col = nt.nodes.new("ShaderNodeTexNoise")
    noise_col.inputs["Scale"].default_value = 32.0
    noise_col.inputs["Detail"].default_value = 8.0
    noise_col.inputs["Roughness"].default_value = 0.65
    nt.links.new(tex_coord.outputs["Object"], noise_col.inputs["Vector"])

    # Rich dark hepatic burgundy -> live crimson-mahogany parenchyma
    ramp_soft = nt.nodes.new("ShaderNodeValToRGB")
    ramp_soft.color_ramp.elements[0].position = 0.25
    ramp_soft.color_ramp.elements[0].color = (0.14, 0.018, 0.024, 1.0)
    ramp_soft.color_ramp.elements[1].position = 0.78
    ramp_soft.color_ramp.elements[1].color = (0.36, 0.055, 0.052, 1.0)
    nt.links.new(noise_col.outputs["Fac"], ramp_soft.inputs["Fac"])

    # Dense fibrous rose-tan scar tissue
    ramp_fib = nt.nodes.new("ShaderNodeValToRGB")
    ramp_fib.color_ramp.elements[0].position = 0.25
    ramp_fib.color_ramp.elements[0].color = (0.32, 0.11, 0.095, 1.0)
    ramp_fib.color_ramp.elements[1].position = 0.80
    ramp_fib.color_ramp.elements[1].color = (0.52, 0.24, 0.19, 1.0)
    nt.links.new(noise_col.outputs["Fac"], ramp_fib.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    nt.links.new(map_range.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(ramp_soft.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(ramp_fib.outputs["Color"], mix_col.inputs["B"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    # Organic hepatic lobule & capillary micro-relief bump map
    noise_bump = nt.nodes.new("ShaderNodeTexNoise")
    noise_bump.inputs["Scale"].default_value = 78.0
    noise_bump.inputs["Detail"].default_value = 9.0
    noise_bump.inputs["Roughness"].default_value = 0.58
    nt.links.new(tex_coord.outputs["Object"], noise_bump.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.0028
    nt.links.new(noise_bump.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Living tissue Subsurface Scattering + glossy wet serous membrane Clearcoat
    _set_input(bsdf, "Roughness", 0.26)
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.35)
    _set_input(bsdf, "Subsurface Scale", 0.006)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.96)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.05)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.72)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_simple_pbr(
    name: str,
    rgba: tuple,
    roughness: float = 0.25,
    metallic: float = 0.0,
    coat: float = 0.0,
    subsurf: float = 0.0,
    emission_rgba: tuple | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    _set_input(bsdf, "Base Color", rgba)
    _set_input(bsdf, "Roughness", roughness)
    _set_input(bsdf, "Metallic", metallic)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), coat)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.06)
    if subsurf > 0.0:
        _set_input(bsdf, ("Subsurface Weight", "Subsurface"), subsurf)
        _set_input(bsdf, "Subsurface Scale", 0.004)
    if emission_rgba is not None and emission_strength > 0.0:
        _set_input(bsdf, ("Emission Color", "Emission"), emission_rgba)
        _set_input(bsdf, "Emission Strength", emission_strength)
    if alpha < 0.999:
        _set_input(bsdf, "Alpha", alpha)
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _create_circular_organ_mesh(mat_organ: bpy.types.Material) -> bpy.types.Object:
    """Create a flush circular polar-grid sculpted 3D organ lobe (zero protruding corners!)."""
    n_rings = 38
    n_seg = 72
    rad_max = 0.110

    verts = [(0.0, 0.0, 0.0165)]
    for ir in range(1, n_rings + 1):
        r = rad_max * (ir / n_rings)
        frac = r / rad_max
        for iseg in range(n_seg):
            ang = 2.0 * math.pi * iseg / n_seg
            x = r * math.cos(ang)
            y = r * math.sin(ang)
            dome = 0.0155 * max(0.0, 1.0 - frac ** 2.2)
            undul = (
                0.0020 * math.sin(26.0 * x + 14.0 * y)
                + 0.0016 * math.cos(20.0 * y - 12.0 * x)
                + 0.0028 * math.exp(-((x - 0.044) ** 2 + (y - 0.010) ** 2) / 0.0016)
            )
            z = 0.001 + dome + undul * (1.0 - frac ** 2)
            verts.append((x, y, z))

    faces = []
    # Center fan
    for iseg in range(n_seg):
        v1 = 1 + iseg
        v2 = 1 + (iseg + 1) % n_seg
        faces.append((0, v1, v2))
    # Concentric quads
    for ir in range(1, n_rings):
        ring0 = 1 + (ir - 1) * n_seg
        ring1 = 1 + ir * n_seg
        for iseg in range(n_seg):
            nxt = (iseg + 1) % n_seg
            faces.append((ring0 + iseg, ring1 + iseg, ring1 + nxt, ring0 + nxt))

    mesh = bpy.data.meshes.new("CircularOrganMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new("OrganSurface", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat_organ)
    return obj


def _create_anatomical_vessel_arch(name: str, mat: bpy.types.Material, yaw_rad: float) -> bpy.types.Object:
    """Create an organic curved tubular vessel arch emerging smoothly from tissue.

    Unit-normalized radius = 1.0 in X-Y so scaling by (r_o, r_o, r_o) matches
    exact mathematical keep-out radius r_o(t) while looking like a real 3D blood vessel!
    """
    curve_data = bpy.data.curves.new(f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.62
    curve_data.bevel_resolution = 10
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("BEZIER")
    pts = [
        (-1.15, -0.35, -0.55),
        (-0.42, -0.08,  0.32),
        ( 0.00,  0.04,  0.52),
        ( 0.44,  0.12,  0.30),
        ( 1.15,  0.38, -0.55),
    ]
    spline.bezier_points.add(len(pts) - 1)
    for i, co in enumerate(pts):
        bp = spline.bezier_points[i]
        bp.co = Vector(co)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_euler = (0.0, 0.0, yaw_rad)
    obj.data.materials.append(mat)
    return obj


def _align_cylinder_between(obj: bpy.types.Object, p1: Vector, p2: Vector, radius: float) -> None:
    diff = p2 - p1
    length = diff.length
    if length < 1e-6:
        return
    obj.location = 0.5 * (p1 + p2)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(diff.normalized())
    obj.scale = (radius, radius, length)


def build_and_render(args: argparse.Namespace) -> None:
    rec = json.loads(Path(args.recording).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _clear_scene()
    scene = bpy.context.scene

    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
    vt_items = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vt_items else "Filmic"
    scene.view_settings.exposure = -0.65

    # Moody sterile surgical suite ambient
    world = bpy.data.worlds.new("OR_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.010, 0.022, 0.036, 1.0)
        bg.inputs["Strength"].default_value = 0.22

    # PBR Materials
    mat_organ = _make_organ_material()
    mat_drape = _make_simple_pbr("SterileDrape", (0.018, 0.095, 0.130, 1.0), roughness=0.86)
    mat_steel = _make_simple_pbr("BrushedTitanium", (0.68, 0.72, 0.78, 1.0), roughness=0.22, metallic=0.94)
    mat_white = _make_simple_pbr("SterileCeramic", (0.88, 0.91, 0.95, 1.0), roughness=0.26, coat=0.55)
    mat_carbon = _make_simple_pbr("CarbonJoint", (0.07, 0.09, 0.12, 1.0), roughness=0.32, metallic=0.40)
    mat_teal_ring = _make_simple_pbr("TrocarAccent", (0.03, 0.52, 0.48, 1.0), roughness=0.22, coat=0.50)
    mat_wp = _make_simple_pbr(
        "BiopsyTarget", (0.08, 0.95, 0.62, 1.0), roughness=0.18,
        emission_rgba=(0.08, 1.0, 0.65, 1.0), emission_strength=4.0, alpha=0.92
    )
    mat_trail = _make_simple_pbr(
        "LaserTrail", (0.10, 0.96, 0.80, 1.0), roughness=0.2,
        emission_rgba=(0.12, 1.0, 0.82, 1.0), emission_strength=3.2
    )
    mat_tip_nom = _make_simple_pbr(
        "TipNominal", (0.08, 0.98, 0.68, 1.0), roughness=0.12,
        emission_rgba=(0.10, 1.0, 0.70, 1.0), emission_strength=6.0
    )
    mat_tip_cbf = _make_simple_pbr(
        "TipCBFActive", (1.0, 0.36, 0.04, 1.0), roughness=0.12,
        emission_rgba=(1.0, 0.32, 0.03, 1.0), emission_strength=9.5
    )

    vessel_mats = {
        "artery": _make_simple_pbr("HepaticArtery", (0.58, 0.015, 0.025, 1.0), roughness=0.12, coat=0.98, subsurf=0.30),
        "vein": _make_simple_pbr("PortalVein", (0.03, 0.12, 0.48, 1.0), roughness=0.14, coat=0.95, subsurf=0.25),
        "nerve": _make_simple_pbr("NervePlexus", (0.78, 0.52, 0.05, 1.0), roughness=0.20, coat=0.80, subsurf=0.22),
        "duct": _make_simple_pbr("BileDuct", (0.07, 0.36, 0.14, 1.0), roughness=0.18, coat=0.88, subsurf=0.22),
    }

    # 1. Sterile surgical drape table + metallic circular retractor ring
    bpy.ops.mesh.primitive_plane_add(size=1.6, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_drape)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.112, minor_radius=0.0085, major_segments=72, minor_segments=24,
        location=(0.0, 0.0, 0.009)
    )
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_steel)

    # Subtle glowing AR ring delineating the fibrotic tumor margin
    mat_fib_ring = _make_simple_pbr(
        "FibroticAR", (0.98, 0.68, 0.16, 1.0), roughness=0.2,
        emission_rgba=(1.0, 0.66, 0.12, 1.0), emission_strength=2.2, alpha=0.50
    )
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.044, minor_radius=0.0007, major_segments=64, minor_segments=12,
        location=(0.046, 0.010, 0.0185)
    )
    bpy.context.active_object.data.materials.append(mat_fib_ring)

    # 2. Flush circular sculpted wet liver bed
    _create_circular_organ_mesh(mat_organ)

    # 3. Articulated robotic surgical arm + trocar RCM port (clearly visible in frame!)
    shoulder_pos = Vector((0.145, 0.115, 0.195))
    trocar_pos = Vector((0.074, 0.080, 0.122))

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.020, depth=0.195, location=(0.145, 0.115, 0.0975))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_white)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.024, location=shoulder_pos)
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_carbon)

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0095, depth=0.024, location=trocar_pos)
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_steel)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0115, minor_radius=0.0028, major_segments=32, minor_segments=16,
        location=(trocar_pos.x, trocar_pos.y, trocar_pos.z + 0.010)
    )
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_teal_ring)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=1.0, depth=1.0)
    arm_upper = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    arm_upper.data.materials.append(mat_white)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.0135)
    elbow_joint = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    elbow_joint.data.materials.append(mat_carbon)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=1.0, depth=1.0)
    probe_shaft = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    probe_shaft.data.materials.append(mat_steel)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=rec["probe_radius_m"])
    probe_tip = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    probe_tip.data.materials.append(mat_tip_nom)

    tip_light_data = bpy.data.lights.new("LaserTipLight", type="POINT")
    tip_light_data.energy = 0.055
    tip_light_data.color = (0.12, 1.0, 0.72)
    tip_light_data.shadow_soft_size = 0.008
    tip_light = bpy.data.objects.new("LaserTipLight", tip_light_data)
    scene.collection.objects.link(tip_light)

    # 4. Biopsy target glowing beacons
    for wp in rec["waypoints"]:
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0052, minor_radius=0.0011, major_segments=32, minor_segments=12,
            location=(wp[0], wp[1], 0.0182)
        )
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(mat_wp)

    # 5. Organic breathing & pulsing anatomical vessel arches + glowing AR CBF rings
    vessel_yaws = [0.55, -0.45, 0.20, -0.85, 1.15]
    obs_cores = []
    obs_halos = []
    obs_halo_mats = []
    for j, meta in enumerate(rec["obstacles_meta"]):
        core = _create_anatomical_vessel_arch(
            f"Vessel_{j}", vessel_mats.get(meta["kind"], vessel_mats["artery"]),
            vessel_yaws[j % len(vessel_yaws)]
        )
        obs_cores.append(core)

        h_mat = _make_simple_pbr(
            f"CBFHalo_{j}", (0.10, 0.90, 0.96, 1.0), roughness=0.2,
            emission_rgba=(0.10, 0.90, 0.96, 1.0), emission_strength=2.6, alpha=0.70
        )
        bpy.ops.mesh.primitive_torus_add(
            major_radius=1.0, minor_radius=0.048, major_segments=56, minor_segments=14,
            location=(meta["x0"], meta["y0"], 0.0205)
        )
        halo = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        halo.data.materials.append(h_mat)
        obs_halos.append(halo)
        obs_halo_mats.append(h_mat)

    # 6. Pre-allocated glowing 3D laser trajectory trail beads
    n_trail = 90
    trail_objs = []
    for _ in range(n_trail):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0017, location=(0.0, 0.0, -1.0))
        b = bpy.context.active_object
        b.data.materials.append(mat_trail)
        trail_objs.append(b)

    # 7. Focused Surgical OR Lighting (dramatic contrast + crisp wet specular glints!)
    def _add_light(name, ltype, loc, target, energy, color, spot_deg=42.0, radius=0.045):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "SPOT":
            ld.spot_size = math.radians(spot_deg)
            ld.spot_blend = 0.50
            ld.shadow_soft_size = radius
        elif ltype == "AREA":
            ld.size = radius
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_mode = "QUATERNION"
        lo.rotation_quaternion = (Vector(target) - lo.location).to_track_quat("-Z", "Y")
        return lo

    _add_light("OR_KeySpot", "SPOT", (0.05, -0.16, 0.40), (0.0, 0.0, 0.015), 14.5, (0.98, 0.98, 1.0), 42.0, 0.04)
    _add_light("Endo_WarmFill", "AREA", (-0.20, -0.12, 0.22), (0.0, 0.0, 0.015), 1.6, (1.0, 0.85, 0.80), radius=0.12)
    _add_light("OR_CoolRim", "SPOT", (-0.18, 0.22, 0.25), (0.01, 0.0, 0.02), 5.2, (0.55, 0.80, 1.0), 50.0, 0.06)

    # 8. Endoscopic Camera framing the entire surgical ring, trocar port & articulated arm
    cam_data = bpy.data.cameras.new("SurgicalCam")
    cam_data.lens = 40.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = 0.31
    cam_data.dof.aperture_fstop = 6.3
    cam = bpy.data.objects.new("SurgicalCam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = Vector((0.014, -0.252, 0.208))
    cam_dir = Vector((0.008, 0.008, 0.022)) - cam.location
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = cam_dir.to_track_quat("-Z", "Y")
    scene.camera = cam

    K = len(rec["t_active"])
    probe_r = float(rec["probe_radius_m"])
    if args.hero_only:
        idx = args.hero_frame_idx if args.hero_frame_idx >= 0 else int(K * 0.48)
        frame_indices = [idx]
    else:
        frame_indices = list(range(0, K, args.stride))
        if frame_indices[-1] != K - 1:
            frame_indices.append(K - 1)

    surface_z = 0.0205
    for f_num, k in enumerate(frame_indices):
        xr, yr, _ = rec["zeta_true"][k]
        tip_pos = Vector((xr, yr, surface_z))
        cbf_on = bool(rec["cbf_active"][k])

        shaft_dir = (trocar_pos - tip_pos).normalized()
        shaft_top = tip_pos + 0.165 * shaft_dir
        _align_cylinder_between(probe_shaft, tip_pos, shaft_top, 0.0028)
        _align_cylinder_between(arm_upper, shoulder_pos, shaft_top, 0.0108)
        elbow_joint.location = shaft_top
        probe_tip.location = tip_pos

        probe_tip.data.materials[0] = mat_tip_cbf if cbf_on else mat_tip_nom
        tip_light.location = tip_pos + Vector((0.0, 0.0, 0.012))
        tip_light_data.color = (1.0, 0.38, 0.05) if cbf_on else (0.12, 1.0, 0.72)
        tip_light_data.energy = 0.11 if cbf_on else 0.055

        for j, (core, halo, h_mat) in enumerate(zip(obs_cores, obs_halos, obs_halo_mats)):
            xo, yo, ro = rec["obs_states"][k][j]
            h_val = float(rec["h_vals"][k][j])
            core.location = Vector((xo, yo, 0.0175))
            core.scale = (ro, ro, ro * 1.15)

            r_halo = ro + probe_r
            halo.location = Vector((xo, yo, 0.0210))
            halo.scale = (r_halo, r_halo, r_halo)

            bsdf_h = h_mat.node_tree.nodes.get("Principled BSDF")
            if h_val < 0.012:
                _set_input(bsdf_h, "Base Color", (1.0, 0.25, 0.08, 1.0))
                _set_input(bsdf_h, ("Emission Color", "Emission"), (1.0, 0.24, 0.06, 1.0))
                _set_input(bsdf_h, "Emission Strength", 6.5)
            else:
                _set_input(bsdf_h, "Base Color", (0.10, 0.90, 0.96, 1.0))
                _set_input(bsdf_h, ("Emission Color", "Emission"), (0.10, 0.90, 0.96, 1.0))
                _set_input(bsdf_h, "Emission Strength", 2.4)

        n_show = min(n_trail, k + 1)
        for ti in range(n_trail):
            if ti < n_show:
                hk = int(round(ti * k / max(1, n_show - 1)))
                tx, ty, _ = rec["zeta_true"][hk]
                trail_objs[ti].location = Vector((tx, ty, 0.0180))
            else:
                trail_objs[ti].location = Vector((0.0, 0.0, -1.0))

        out_png = out_dir / ("hero.png" if args.hero_only else f"frame_{f_num:04d}.png")
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)

    print(f"Rendered {len(frame_indices)} Blender 4.5 surgical frame(s) into {out_dir}")


if __name__ == "__main__":
    build_and_render(_parse_args())
