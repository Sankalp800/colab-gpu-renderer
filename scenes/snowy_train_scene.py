"""Blender Python (bpy) scene generator: Cinematic Train in a Snowy Hilly Forest.

Designed to run headless on a Google Colab T4 GPU (Cycles CUDA + OpenImageDenoise)
or locally on Windows/Linux. Compatible with both Blender 3.x and 4.x.

Usage:
    blender --background --python scenes/snowy_train_scene.py -- \
        --output-dir output/snowy_train_frames \
        --width 1280 --height 720 --fps 24 --duration 6 --samples 24
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Tuple

import bpy
from mathutils import Vector

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
RAIL_GAUGE_HALF = 0.72
BALLAST_TOP_Z = 0.0
SLEEPER_HEIGHT = 0.14
RAIL_HEIGHT = 0.14
RAIL_TOP_Z = BALLAST_TOP_Z + SLEEPER_HEIGHT + RAIL_HEIGHT  # 0.28 m

IS_BLENDER_4 = bpy.app.version >= (4, 0, 0)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render 3D snowy hilly forest train animation in Blender.")
    parser.add_argument("--output-dir", type=str, default="output/snowy_train_frames")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=6.0, help="Duration in seconds.")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per frame.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_bsdf(
    bsdf,
    base_color: Tuple[float, float, float, float],
    roughness: float = 0.5,
    metallic: float = 0.0,
    specular: float = 0.5,
    emission_color: Tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> None:
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = specular

    if emission_color is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = emission_color
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength


def make_material(name: str, **kwargs) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        set_bsdf(bsdf, **kwargs)
    return mat


def assign_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def set_smooth(obj: bpy.types.Object) -> None:
    if obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = True


def parent_to(child: bpy.types.Object, parent: bpy.types.Object) -> None:
    child.parent = parent
    child.matrix_parent_inverse = parent.matrix_world.inverted()


def make_box(name: str, size: Tuple[float, float, float], location: Tuple[float, float, float], mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_material(obj, mat)
    return obj


def make_cylinder(
    name: str,
    radius: float,
    depth: float,
    location: Tuple[float, float, float],
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertices: int = 24,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    if mat is not None:
        assign_material(obj, mat)
    set_smooth(obj)
    return obj


# ---------------------------------------------------------------------------
# Terrain height function (keeps railway corridor cleanly flat at x = 0)
# ---------------------------------------------------------------------------
def terrain_height(x: float, y: float) -> float:
    abs_x = abs(x)
    # Smoothly flat valley corridor for the railway track (|x| <= 3.2 m).
    if abs_x <= 3.2:
        return -0.25
    t = min(1.0, (abs_x - 3.2) / 14.0)
    corridor_blend = t * t * (3.0 - 2.0 * t)

    # Rolling snowy hills rising on both sides of the valley
    base_slope = (abs_x - 3.2) * 0.34
    undulation = (
        math.sin(y * 0.065 + x * 0.04) * 3.8
        + math.cos(y * 0.11 - x * 0.09) * 2.1
        + math.sin(y * 0.028) * 2.6
    )
    return -0.25 + corridor_blend * max(0.0, base_slope + undulation)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def build_materials() -> dict[str, bpy.types.Material]:
    snow = make_material(
        "Snow",
        base_color=(0.88, 0.93, 0.99, 1.0),
        roughness=0.55,
        specular=0.45,
    )
    # Subtle sparkle/bump on snow
    nt = snow.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 35.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    ballast = make_material("Ballast", base_color=(0.28, 0.30, 0.34, 1.0), roughness=0.92, specular=0.15)
    wood = make_material("SleeperWood", base_color=(0.14, 0.09, 0.06, 1.0), roughness=0.85, specular=0.2)
    rail_steel = make_material("RailSteel", base_color=(0.48, 0.52, 0.58, 1.0), roughness=0.26, metallic=0.92)
    loco_dark = make_material("LocoDark", base_color=(0.07, 0.08, 0.10, 1.0), roughness=0.38, metallic=0.65)
    loco_red = make_material("LocoRed", base_color=(0.56, 0.09, 0.09, 1.0), roughness=0.35, metallic=0.25)
    brass = make_material("Brass", base_color=(0.85, 0.66, 0.24, 1.0), roughness=0.25, metallic=0.92)
    coach_body = make_material("CoachBody", base_color=(0.10, 0.22, 0.17, 1.0), roughness=0.36, metallic=0.25)
    coach_roof = make_material("CoachRoof", base_color=(0.76, 0.82, 0.89, 1.0), roughness=0.6, metallic=0.0)
    window_glow = make_material(
        "WindowGlow",
        base_color=(1.0, 0.78, 0.38, 1.0),
        roughness=0.15,
        emission_color=(1.0, 0.72, 0.28, 1.0),
        emission_strength=8.0,
    )
    headlamp_glow = make_material(
        "HeadlampGlow",
        base_color=(1.0, 0.95, 0.80, 1.0),
        roughness=0.1,
        emission_color=(1.0, 0.92, 0.72, 1.0),
        emission_strength=28.0,
    )
    pine_trunk = make_material("PineTrunk", base_color=(0.16, 0.10, 0.06, 1.0), roughness=0.9)
    pine_leaf = make_material("PineLeaf", base_color=(0.04, 0.14, 0.09, 1.0), roughness=0.78)
    smoke = make_material(
        "Smoke",
        base_color=(0.72, 0.77, 0.85, 1.0),
        roughness=0.95,
        specular=0.05,
    )
    mountain = make_material("Mountain", base_color=(0.68, 0.77, 0.90, 1.0), roughness=0.75, specular=0.2)
    snowflake = make_material(
        "Snowflake",
        base_color=(0.95, 0.97, 1.0, 1.0),
        roughness=0.4,
        emission_color=(0.82, 0.90, 1.0, 1.0),
        emission_strength=1.2,
    )

    return {
        "snow": snow,
        "ballast": ballast,
        "wood": wood,
        "rail_steel": rail_steel,
        "loco_dark": loco_dark,
        "loco_red": loco_red,
        "brass": brass,
        "coach_body": coach_body,
        "coach_roof": coach_roof,
        "window_glow": window_glow,
        "headlamp_glow": headlamp_glow,
        "pine_trunk": pine_trunk,
        "pine_leaf": pine_leaf,
        "smoke": smoke,
        "mountain": mountain,
        "snowflake": snowflake,
    }


# ---------------------------------------------------------------------------
# Environment: snowy valley, distant mountains, railway track, pine forest
# ---------------------------------------------------------------------------
def build_terrain(mats: dict[str, bpy.types.Material]) -> None:
    nx, ny = 76, 104
    size_x, size_y = 120.0, 170.0
    verts = []
    faces = []

    for j in range(ny + 1):
        y = -85.0 + (j / ny) * size_y
        for i in range(nx + 1):
            x = -size_x / 2.0 + (i / nx) * size_x
            z = terrain_height(x, y)
            verts.append((x, y, z))

    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + (nx + 1) + 1
            d = a + (nx + 1)
            faces.append((a, b, c, d))

    mesh = bpy.data.meshes.new("SnowyTerrainMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("SnowyTerrain", mesh)
    bpy.context.collection.objects.link(obj)
    assign_material(obj, mats["snow"])
    set_smooth(obj)


def build_distant_mountains(mats: dict[str, bpy.types.Material], rng: random.Random) -> None:
    peaks = [
        (-48.0, 118.0, 42.0, 38.0),
        (-16.0, 132.0, 48.0, 46.0),
        (22.0, 128.0, 46.0, 43.0),
        (56.0, 114.0, 40.0, 35.0),
        (-68.0, 88.0, 36.0, 32.0),
        (68.0, 92.0, 36.0, 30.0),
    ]
    for idx, (px, py, radius, height) in enumerate(peaks):
        bpy.ops.mesh.primitive_cone_add(
            vertices=7,
            radius1=radius,
            radius2=1.5 + rng.uniform(0.0, 2.0),
            depth=height,
            location=(px, py, height * 0.42),
            rotation=(0.0, 0.0, rng.uniform(0.0, math.pi)),
        )
        peak = bpy.context.active_object
        peak.name = f"MountainPeak_{idx}"
        assign_material(peak, mats["mountain"])
        # Add snowy cap cone
        bpy.ops.mesh.primitive_cone_add(
            vertices=7,
            radius1=radius * 0.50,
            radius2=1.2,
            depth=height * 0.45,
            location=(px, py, height * 0.72),
            rotation=peak.rotation_euler,
        )
        cap = bpy.context.active_object
        cap.name = f"MountainCap_{idx}"
        assign_material(cap, mats["snow"])


def build_track(mats: dict[str, bpy.types.Material]) -> None:
    # Raised ballast bed along Y
    make_box("TrackBallast", (3.5, 165.0, 0.34), (0.0, 0.0, -0.17), mats["ballast"])

    # Two continuous steel rails
    for side, sx in (("Left", -RAIL_GAUGE_HALF), ("Right", RAIL_GAUGE_HALF)):
        make_box(f"Rail_{side}", (0.11, 165.0, RAIL_HEIGHT), (sx, 0.0, SLEEPER_HEIGHT + RAIL_HEIGHT * 0.5), mats["rail_steel"])

    # Wooden sleepers spaced along Y (share one mesh for speed)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -76.0, SLEEPER_HEIGHT * 0.5))
    proto = bpy.context.active_object
    proto.name = "Sleeper_0"
    proto.scale = (2.25, 0.24, SLEEPER_HEIGHT)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_material(proto, mats["wood"])
    sleeper_mesh = proto.data

    idx = 1
    y = -75.2
    while y <= 76.0:
        s = bpy.data.objects.new(f"Sleeper_{idx}", sleeper_mesh)
        s.location = (0.0, y, SLEEPER_HEIGHT * 0.5)
        bpy.context.collection.objects.link(s)
        y += 0.85
        idx += 1


def create_pine_tree_meshes(mats: dict[str, bpy.types.Material]) -> tuple[bpy.types.Mesh, bpy.types.Mesh, bpy.types.Mesh]:
    # Trunk proto
    bpy.ops.mesh.primitive_cylinder_add(vertices=7, radius=0.18, depth=1.8, location=(0, 0, -50))
    t_obj = bpy.context.active_object
    assign_material(t_obj, mats["pine_trunk"])
    trunk_mesh = t_obj.data
    bpy.data.objects.remove(t_obj, do_unlink=True)

    # Foliage tier proto (cone)
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=1.35, radius2=0.12, depth=2.1, location=(0, 0, -50))
    f_obj = bpy.context.active_object
    assign_material(f_obj, mats["pine_leaf"])
    foliage_mesh = f_obj.data
    bpy.data.objects.remove(f_obj, do_unlink=True)

    # Snow cap proto
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=1.12, radius2=0.08, depth=0.75, location=(0, 0, -50))
    c_obj = bpy.context.active_object
    assign_material(c_obj, mats["snow"])
    cap_mesh = c_obj.data
    bpy.data.objects.remove(c_obj, do_unlink=True)

    return trunk_mesh, foliage_mesh, cap_mesh


def build_forest(mats: dict[str, bpy.types.Material], rng: random.Random) -> None:
    trunk_mesh, foliage_mesh, cap_mesh = create_pine_tree_meshes(mats)
    placed = 0
    attempts = 0
    while placed < 120 and attempts < 600:
        attempts += 1
        side = -1.0 if rng.random() < 0.5 else 1.0
        dist = rng.uniform(5.2, 42.0)
        x = side * dist
        y = rng.uniform(-55.0, 82.0)

        # Keep immediate camera lane open so camera view is unobstructed
        if 4.5 <= x <= 14.0 and -8.0 <= y <= 24.0:
            continue

        z = terrain_height(x, y)
        scale = rng.uniform(0.75, 1.55)
        yaw = rng.uniform(0.0, math.tau)

        trunk = bpy.data.objects.new(f"PineTrunk_{placed}", trunk_mesh)
        trunk.location = (x, y, z + 0.8 * scale)
        trunk.scale = (scale, scale, scale)
        trunk.rotation_euler = (0.0, 0.0, yaw)
        bpy.context.collection.objects.link(trunk)

        for tier in range(4):
            ts = scale * (1.0 - tier * 0.21)
            tz = z + (1.7 + tier * 1.15) * scale
            fol = bpy.data.objects.new(f"PineFol_{placed}_{tier}", foliage_mesh)
            fol.location = (x, y, tz)
            fol.scale = (ts, ts, scale * 0.92)
            fol.rotation_euler = (0.0, 0.0, yaw + tier * 0.4)
            bpy.context.collection.objects.link(fol)

            cap = bpy.data.objects.new(f"PineSnow_{placed}_{tier}", cap_mesh)
            cap.location = (x, y, tz + 0.72 * scale)
            cap.scale = (ts * 0.92, ts * 0.92, scale * 0.85)
            cap.rotation_euler = fol.rotation_euler
            bpy.context.collection.objects.link(cap)

        placed += 1


# ---------------------------------------------------------------------------
# Train (locomotive + tender + 2 glowing passenger coaches)
# ---------------------------------------------------------------------------
def add_wheel_pair(
    name: str,
    y_local: float,
    radius: float,
    parent: bpy.types.Object,
    mat_wheel: bpy.types.Material,
    wheels_list: list[bpy.types.Object],
) -> None:
    z_center = RAIL_TOP_Z + radius
    for side, sx in (("L", -RAIL_GAUGE_HALF), ("R", RAIL_GAUGE_HALF)):
        w = make_cylinder(
            f"{name}_{side}",
            radius=radius,
            depth=0.18,
            location=(sx, y_local, z_center),
            rotation=(0.0, math.pi * 0.5, 0.0),
            vertices=20,
            mat=mat_wheel,
        )
        parent_to(w, parent)
        wheels_list.append(w)


def build_train(mats: dict[str, bpy.types.Material]) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    root = bpy.data.objects.new("SnowTrain", None)
    bpy.context.collection.objects.link(root)
    wheels: list[bpy.types.Object] = []

    # ---- Locomotive (front at y = +4.6) ----
    # Chassis frame
    parent_to(make_box("LocoFrame", (2.15, 8.8, 0.42), (0.0, 0.2, 1.05), mats["loco_dark"]), root)
    # Red front buffer beam / cowcatcher accent
    parent_to(make_box("LocoBufferBeam", (2.25, 0.45, 0.55), (0.0, 4.65, 1.05), mats["loco_red"]), root)
    # Cylindrical boiler
    boiler = make_cylinder(
        "LocoBoiler",
        radius=0.88,
        depth=5.4,
        location=(0.0, 1.7, 2.08),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        vertices=28,
        mat=mats["loco_dark"],
    )
    parent_to(boiler, root)
    # Brass boiler bands
    for by in (0.0, 1.6, 3.2):
        band = make_cylinder(
            f"BoilerBand_{by}",
            radius=0.90,
            depth=0.12,
            location=(0.0, by, 2.08),
            rotation=(math.pi * 0.5, 0.0, 0.0),
            vertices=28,
            mat=mats["brass"],
        )
        parent_to(band, root)

    # Smokestack chimney
    parent_to(make_cylinder("Smokestack", 0.28, 1.25, (0.0, 3.55, 3.22), vertices=20, mat=mats["loco_dark"]), root)
    parent_to(make_cylinder("SmokestackRim", 0.36, 0.16, (0.0, 3.55, 3.82), vertices=20, mat=mats["brass"]), root)
    # Steam dome
    parent_to(make_cylinder("SteamDome", 0.34, 0.65, (0.0, 1.25, 3.02), vertices=20, mat=mats["brass"]), root)

    # Cab
    parent_to(make_box("LocoCab", (2.42, 2.65, 2.35), (0.0, -2.55, 2.38), mats["loco_dark"]), root)
    parent_to(make_box("LocoCabRoof", (2.68, 3.15, 0.20), (0.0, -2.55, 3.62), mats["coach_roof"]), root)
    # Warm glowing cab windows
    parent_to(make_box("CabWinL", (0.08, 1.25, 0.72), (-1.22, -2.50, 2.75), mats["window_glow"]), root)
    parent_to(make_box("CabWinR", (0.08, 1.25, 0.72), (1.22, -2.50, 2.75), mats["window_glow"]), root)
    parent_to(make_box("CabWinF", (1.65, 0.08, 0.58), (0.0, -1.21, 2.82), mats["window_glow"]), root)

    # Glowing headlamp
    headlamp_housing = make_cylinder(
        "HeadlampHousing",
        radius=0.28,
        depth=0.45,
        location=(0.0, 4.52, 2.32),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        vertices=20,
        mat=mats["brass"],
    )
    parent_to(headlamp_housing, root)
    headlamp_lens = make_cylinder(
        "HeadlampLens",
        radius=0.22,
        depth=0.08,
        location=(0.0, 4.74, 2.32),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        vertices=20,
        mat=mats["headlamp_glow"],
    )
    parent_to(headlamp_lens, root)

    # Spotlight beam shining forward down the snowy tracks
    bpy.ops.object.light_add(type="SPOT", location=(0.0, 4.95, 2.32), rotation=(math.radians(-82.0), 0.0, 0.0))
    spot = bpy.context.active_object
    spot.name = "TrainHeadlampSpot"
    spot.data.energy = 16000.0
    spot.data.color = (1.0, 0.90, 0.70)
    spot.data.spot_size = math.radians(46.0)
    spot.data.spot_blend = 0.55
    spot.data.shadow_soft_size = 0.35
    parent_to(spot, root)

    # Locomotive wheels
    for wy in (3.3, 1.4, -0.35, -2.0):
        add_wheel_pair(f"LocoWheel_{wy}", wy, 0.58, root, mats["loco_red"], wheels)

    # ---- Coal Tender ----
    parent_to(make_box("TenderFrame", (2.15, 4.6, 0.40), (0.0, -6.9, 1.02), mats["loco_dark"]), root)
    parent_to(make_box("TenderBody", (2.32, 4.4, 1.55), (0.0, -6.9, 1.95), mats["loco_dark"]), root)
    for wy in (-5.5, -8.3):
        add_wheel_pair(f"TenderWheel_{wy}", wy, 0.44, root, mats["loco_dark"], wheels)

    # ---- Two Passenger Coaches with warm glowing windows ----
    for c_idx, center_y in enumerate((-14.6, -24.8)):
        cname = f"Coach_{c_idx}"
        parent_to(make_box(f"{cname}_Frame", (2.25, 9.2, 0.36), (0.0, center_y, 1.00), mats["loco_dark"]), root)
        parent_to(make_box(f"{cname}_Body", (2.48, 9.0, 2.18), (0.0, center_y, 2.25), mats["coach_body"]), root)
        parent_to(make_box(f"{cname}_Roof", (2.68, 9.25, 0.34), (0.0, center_y, 3.45), mats["coach_roof"]), root)
        # Glowing brass-framed windows on both sides
        for w_idx in range(4):
            wy = center_y - 3.0 + w_idx * 2.0
            for side, sx in (("L", -1.25), ("R", 1.25)):
                parent_to(
                    make_box(f"{cname}_Win_{w_idx}_{side}", (0.08, 1.18, 0.78), (sx, wy, 2.52), mats["window_glow"]),
                    root,
                )
        # Soft warm window bounce light on snow
        bpy.ops.object.light_add(type="AREA", location=(2.1, center_y, 2.3), rotation=(math.radians(90.0), 0.0, math.radians(-90.0)))
        area = bpy.context.active_object
        area.name = f"{cname}_WarmLight"
        area.data.energy = 140.0
        area.data.color = (1.0, 0.75, 0.35)
        area.data.size = 6.5
        parent_to(area, root)

        for wy in (center_y + 3.2, center_y + 2.0, center_y - 2.0, center_y - 3.2):
            add_wheel_pair(f"{cname}_Wheel_{wy}", wy, 0.42, root, mats["loco_dark"], wheels)

    return root, wheels


# ---------------------------------------------------------------------------
# Animated smoke puffs & falling snow
# ---------------------------------------------------------------------------
def animate_smoke(
    train_start_y: float,
    train_end_y: float,
    total_frames: int,
    mats: dict[str, bpy.types.Material],
    rng: random.Random,
) -> None:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.45, location=(0, 0, -50))
    proto = bpy.context.active_object
    assign_material(proto, mats["smoke"])
    set_smooth(proto)
    smoke_mesh = proto.data
    bpy.data.objects.remove(proto, do_unlink=True)

    num_puffs = 26
    life = 44  # frames per puff
    for p in range(num_puffs):
        puff = bpy.data.objects.new(f"SmokePuff_{p}", smoke_mesh)
        bpy.context.collection.objects.link(puff)

        birth = int((p / num_puffs) * (total_frames + life)) - life
        for f in range(1, total_frames + 1, 2):
            age = (f - birth) % (total_frames + life)
            if age < 0 or age > life:
                puff.scale = (0.01, 0.01, 0.01)
                puff.location = (0.0, 0.0, -50.0)
            else:
                # Train position at puff birth frame
                birth_frame = max(1, min(total_frames, f - age))
                bt = (birth_frame - 1) / max(1, total_frames - 1)
                stack_y = train_start_y + (train_end_y - train_start_y) * bt + 3.55
                u = age / life
                px = math.sin(p * 1.7 + u * 2.5) * 0.65 * u + rng.uniform(-0.08, 0.08) * u
                py = stack_y - u * 6.5
                pz = 3.95 + u * 5.4
                sc = 0.45 + 2.35 * (u ** 0.72)
                if u > 0.75:
                    sc *= max(0.05, (1.0 - u) / 0.25)
                puff.location = (px, py, pz)
                puff.scale = (sc, sc * 1.15, sc * 0.85)
            puff.keyframe_insert(data_path="location", frame=f)
            puff.keyframe_insert(data_path="scale", frame=f)


def animate_snowfall(total_frames: int, mats: dict[str, bpy.types.Material], rng: random.Random) -> None:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.045, location=(0, 0, -50))
    proto = bpy.context.active_object
    assign_material(proto, mats["snowflake"])
    flake_mesh = proto.data
    bpy.data.objects.remove(proto, do_unlink=True)

    for i in range(90):
        flake = bpy.data.objects.new(f"Snowflake_{i}", flake_mesh)
        bpy.context.collection.objects.link(flake)
        x0 = rng.uniform(-10.0, 14.0)
        y0 = rng.uniform(-10.0, 32.0)
        z0 = rng.uniform(1.0, 14.0)
        speed_z = rng.uniform(0.04, 0.09)
        drift_x = rng.uniform(-0.02, 0.02)
        s = rng.uniform(0.6, 1.45)
        flake.scale = (s, s, s)

        flake.location = (x0, y0, z0)
        flake.keyframe_insert(data_path="location", frame=1)
        flake.location = (
            x0 + drift_x * total_frames,
            y0 + math.sin(i) * 1.2,
            z0 - speed_z * total_frames,
        )
        flake.keyframe_insert(data_path="location", frame=total_frames)


# ---------------------------------------------------------------------------
# Lighting, sky world, camera & Cycles GPU configuration
# ---------------------------------------------------------------------------
def setup_world_and_lights() -> None:
    world = bpy.data.worlds.new("AlpineTwilightWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.85

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.14, 0.22, 0.36, 1.0)
    mid = ramp.color_ramp.elements.new(0.18)
    mid.color = (0.34, 0.36, 0.50, 1.0)
    ramp.color_ramp.elements[-1].position = 0.65
    ramp.color_ramp.elements[-1].color = (0.04, 0.08, 0.20, 1.0)

    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Gentle cool moonlight / alpine key light
    bpy.ops.object.light_add(type="SUN", location=(20.0, -15.0, 28.0), rotation=(math.radians(58.0), 0.0, math.radians(135.0)))
    sun = bpy.context.active_object
    sun.name = "AlpineMoonKey"
    sun.data.energy = 1.9
    sun.data.color = (0.72, 0.84, 1.0)
    sun.data.angle = math.radians(2.5)

    # Subtle warm horizon rim fill
    bpy.ops.object.light_add(type="SUN", location=(-22.0, 30.0, 14.0), rotation=(math.radians(78.0), 0.0, math.radians(-30.0)))
    rim = bpy.context.active_object
    rim.name = "HorizonWarmRim"
    rim.data.energy = 0.55
    rim.data.color = (1.0, 0.72, 0.50)
    rim.data.angle = math.radians(6.0)


def aim_camera(cam: bpy.types.Object, target: Vector) -> None:
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera_and_animation(
    train_root: bpy.types.Object,
    wheels: list[bpy.types.Object],
    total_frames: int,
) -> tuple[float, float]:
    train_start_y = -24.0
    train_end_y = 14.0

    # Linear smooth train travel along +Y
    train_root.location = (0.0, train_start_y, 0.0)
    train_root.keyframe_insert(data_path="location", frame=1)
    train_root.location = (0.0, train_end_y, 0.0)
    train_root.keyframe_insert(data_path="location", frame=total_frames)
    if train_root.animation_data and train_root.animation_data.action:
        for fc in train_root.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    # Spin wheels proportionally to distance traveled
    travel = train_end_y - train_start_y
    for w in wheels:
        # Approximate wheel radius from vertex bounding box or fixed scale
        rad = 0.50
        rot_angle = -(travel / rad)
        w.rotation_euler = (0.0, math.pi * 0.5, 0.0)
        w.keyframe_insert(data_path="rotation_euler", frame=1)
        w.rotation_euler = (rot_angle, math.pi * 0.5, 0.0)
        w.keyframe_insert(data_path="rotation_euler", frame=total_frames)

    # Cinematic tracking camera ahead & alongside the locomotive
    bpy.ops.object.camera_add(location=(9.8, 1.0, 3.0))
    cam = bpy.context.active_object
    cam.name = "CinemaCamera"
    cam.data.lens = 35.0
    cam.data.clip_end = 500.0
    bpy.context.scene.camera = cam

    for f in range(1, total_frames + 1, 4):
        t = (f - 1) / max(1, total_frames - 1)
        ty = train_start_y + travel * t
        cam.location = (9.8 - 2.0 * t, ty + 14.5 - 3.5 * t, 2.8 + 0.9 * t)
        aim_camera(cam, Vector((0.0, ty + 1.8, 2.05)))
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_euler", frame=f)

    # Ensure final frame keyframe
    cam.location = (7.8, train_end_y + 11.0, 3.7)
    aim_camera(cam, Vector((0.0, train_end_y + 1.8, 2.05)))
    cam.keyframe_insert(data_path="location", frame=total_frames)
    cam.keyframe_insert(data_path="rotation_euler", frame=total_frames)

    return train_start_y, train_end_y


def configure_render(args: argparse.Namespace, total_frames: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.render.image_settings.file_format = "PNG"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_dir / "frame_")

    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4

    # Filmic / AgX color management for cinematic highlights
    try:
        scene.view_settings.view_transform = "AgX" if IS_BLENDER_4 else "Filmic"
    except TypeError:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.15

    # Enable denoising safely
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        scene.cycles.use_denoising = False

    # Configure GPU (CUDA on Colab T4) with automatic CPU fallback
    use_gpu = False
    if args.device in ("auto", "gpu"):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            cuda_devices = [d for d in prefs.devices if d.type == "CUDA"]
            if cuda_devices:
                for d in prefs.devices:
                    d.use = d.type == "CUDA"
                scene.cycles.device = "GPU"
                use_gpu = True
                print(f"[Cycles] Using GPU (CUDA): {[d.name for d in cuda_devices]}")
            else:
                print("[Cycles] No CUDA GPU found; falling back to CPU.")
        except Exception as exc:
            print(f"[Cycles] GPU setup failed ({exc}); falling back to CPU.")

    if not use_gpu:
        if args.device == "gpu":
            raise RuntimeError("GPU rendering requested (--device gpu), but no CUDA GPU was detected.")
        scene.cycles.device = "CPU"


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    total_frames = max(1, int(round(args.fps * args.duration)))

    print(
        f"[Scene] Building snowy hilly forest train scene: "
        f"{args.width}x{args.height} @ {args.fps}fps, {args.duration}s ({total_frames} frames), "
        f"{args.samples} samples"
    )

    clear_scene()
    mats = build_materials()
    build_terrain(mats)
    build_distant_mountains(mats, rng)
    build_track(mats)
    build_forest(mats, rng)
    train_root, wheels = build_train(mats)
    setup_world_and_lights()
    train_start_y, train_end_y = setup_camera_and_animation(train_root, wheels, total_frames)
    animate_smoke(train_start_y, train_end_y, total_frames, mats, rng)
    animate_snowfall(total_frames, mats, rng)
    configure_render(args, total_frames)

    print("[Scene] Starting headless render...")
    bpy.ops.render.render(animation=True)
    print(f"[Scene] Done! Frames written to {args.output_dir}")


if __name__ == "__main__":
    main()
