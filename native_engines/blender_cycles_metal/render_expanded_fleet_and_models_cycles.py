#!/usr/bin/env python3
"""
Teleion Expanded Multi-Domain Apple Silicon Metal GPU Cycles Path-Tracer
========================================================================
Path-traces 13 brand-new museum-grade hero renders + a 96-frame (4.0s @ 24fps)
multi-model animated cinema film on Blender 5.3.1 Apple M2 Metal GPU + OIDN + AgX:
  1-6:  6 New Real-CAD Aircraft (F-15C Eagle, P-51D Bare-Aluminum Mustang,
        Concorde Supersonic Airliner, A-10C Warthog, B-1B Lancer, V-22 Osprey)
  7:    3-Ship Heritage Flight Formation (SR-71A + F-15C + P-51D together!)
  8-10: 3 Official NASA Spacecraft (JWST Gold Mirrors in Orbit, Apollo Lunar
        Module on Cratered Regolith, Mars 2020 Perseverance on Jezero Terrain)
  11-13: 3 Official Khronos PBR Heroes (CarConcept Clearcoat Supercar,
        ChronographWatch 85mm Macro, DragonDispersion 12-Bounce Optical Glass)
  Film: `media/videos/native_03_expanded_fleet_and_nasa_cycles_metal.mp4`

Run via:
  /Applications/Blender.app/Contents/MacOS/Blender -b --python \
    native_engines/blender_cycles_metal/render_expanded_fleet_and_models_cycles.py -- --mode all
"""
import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import bpy
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO_ROOT / "aerospace_3d" / "models"
RAW_CAD_ROOT = Path("/tmp/teleion_expanded_cad")
HDRI_SKY = REPO_ROOT / "media" / "hdri" / "kloppenheim_06_puresky_1k.hdr"
HDRI_OVERCAST = REPO_ROOT / "media" / "hdri" / "kloppenheim_06_puresky_1k.hdr"
HDRI_STUDIO = REPO_ROOT / "media" / "hdri" / "cyclorama_hard_light_1k.hdr"
IMAGES_DIR = REPO_ROOT / "media" / "images"
VIDEOS_DIR = REPO_ROOT / "media" / "videos"
BENCH_PATH = REPO_ROOT / "benchmarks" / "native_expanded_fleet_cycles_stats.json"


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles_metal(samples: int = 80, width: int = 1600, height: int = 900, exposure: float = 0.12, max_bounces: int = 8) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = max(6, max_bounces)
    scene.cycles.transparent_max_bounces = 8

    dev = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                dev = f"METAL ({d.name})"
            else:
                d.use = False
        if dev.startswith("METAL"):
            scene.cycles.device = "GPU"
    except Exception as exc:
        print(f"Metal fallback: {exc}", flush=True)

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            pass
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = exposure
    return dev


def setup_hdri_world(hdri_path: Path, rot_deg: float = 115.0, strength: float = 1.25) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("TeleionWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    mp = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
    bg.inputs["Strength"].default_value = strength
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_space_world(star_density: float = 180.0, ambient: float = 0.012) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("SpaceWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = star_density
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.0, 0.97, 0.92, 1.0)
    ramp.color_ramp.elements[1].position = 0.042
    ramp.color_ramp.elements[1].color = (0.002, 0.004, 0.010, 1.0)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = 0.85
    mix.inputs["A"].default_value = (ambient, ambient * 1.2, ambient * 1.8, 1.0)
    nt.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.6
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_studio_world(top_col=(0.04, 0.045, 0.055, 1.0), bot_col=(0.012, 0.014, 0.018, 1.0)) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = top_col
    bg.inputs["Strength"].default_value = 0.35
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def import_glb_objects(glb_path: Path, smooth: bool = True):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == "MESH"]
    if smooth:
        for obj in meshes:
            if obj.data and hasattr(obj.data, "polygons"):
                for poly in obj.data.polygons:
                    poly.use_smooth = True
    return added, meshes


def get_world_bbox(objs):
    mn = Vector((1e18, 1e18, 1e18))
    mx = Vector((-1e18, -1e18, -1e18))
    bpy.context.view_layer.update()
    for o in objs:
        if o.type != "MESH" or not o.data or len(o.data.vertices) == 0:
            continue
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x); mn.y = min(mn.y, wc.y); mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x); mx.y = max(mx.y, wc.y); mx.z = max(mx.z, wc.z)
    center = 0.5 * (mn + mx)
    size = mx - mn
    radius = max(size.length * 0.5, 0.05)
    return mn, mx, center, size, radius


def build_flush_aerospace_material(
    name: str,
    base_rgb: tuple,
    metallic: float,
    roughness: float,
    coat_weight: float = 0.18,
    coat_rough: float = 0.10,
    anisotropic: float = 0.0,
    seam_scale: float = 1.4,
    grime_strength: float = 0.14,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Multi-scale organic weathering + anisotropic brushed micro-grain (ZERO uniform grid stripes, AP-C09!)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.72
    noise_macro.inputs["Detail"].default_value = 7.0
    noise_macro.inputs["Roughness"].default_value = 0.58

    noise_meso = nt.nodes.new("ShaderNodeTexNoise")
    noise_meso.inputs["Scale"].default_value = 4.2
    noise_meso.inputs["Detail"].default_value = 8.0
    noise_meso.inputs["Roughness"].default_value = 0.62

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 65.0
    noise_micro.inputs["Detail"].default_value = 12.0
    noise_micro.inputs["Roughness"].default_value = 0.68

    nt.links.new(tc.outputs["Object"], noise_macro.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise_meso.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise_micro.inputs["Vector"])

    # Modulate base color subtly with macro airflow weathering + meso tonal panel sheen
    mix_grime = nt.nodes.new("ShaderNodeMix")
    mix_grime.data_type = "RGBA"
    mix_grime.blend_type = "MULTIPLY"
    mix_grime.inputs["Factor"].default_value = grime_strength
    mix_grime.inputs["A"].default_value = (*base_rgb, 1.0)
    nt.links.new(noise_macro.outputs["Fac"], mix_grime.inputs["B"])

    mix_meso = nt.nodes.new("ShaderNodeMix")
    mix_meso.data_type = "RGBA"
    mix_meso.blend_type = "MULTIPLY"
    mix_meso.inputs["Factor"].default_value = 0.14
    nt.links.new(mix_grime.outputs["Result"], mix_meso.inputs["A"])
    nt.links.new(noise_meso.outputs["Fac"], mix_meso.inputs["B"])
    nt.links.new(mix_meso.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Metallic"].default_value = metallic
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = max(0.06, roughness - 0.08)
    map_r.inputs["To Max"].default_value = min(0.88, roughness + 0.13)
    nt.links.new(noise_macro.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if "Anisotropic" in bsdf.inputs and anisotropic > 0.0:
        bsdf.inputs["Anisotropic"].default_value = anisotropic

    bump_micro = nt.nodes.new("ShaderNodeBump")
    bump_micro.inputs["Strength"].default_value = 0.035
    bump_micro.inputs["Distance"].default_value = 0.0012
    nt.links.new(noise_micro.outputs["Fac"], bump_micro.inputs["Height"])
    nt.links.new(bump_micro.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_canopy_glass(name: str, tint=(0.76, 0.84, 0.90, 1.0)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = tint
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.03
    bsdf.inputs["IOR"].default_value = 1.52
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.92
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_wet_runway(z_level: float, size: float = 1200.0) -> None:
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z_level))
    plane = bpy.context.active_object
    plane.name = "WetRunway"
    mat = bpy.data.materials.new("WetAsphaltRunway")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    puddle = nt.nodes.new("ShaderNodeTexNoise")
    puddle.inputs["Scale"].default_value = 0.14
    puddle.inputs["Detail"].default_value = 5.0
    puddle.inputs["Roughness"].default_value = 0.55

    asphalt = nt.nodes.new("ShaderNodeTexNoise")
    asphalt.inputs["Scale"].default_value = 45.0
    asphalt.inputs["Detail"].default_value = 12.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.36
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1.0)  # glossy wet puddle mirror
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)  # damp dark tarmac

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.35
    col_ramp.color_ramp.elements[0].color = (0.020, 0.022, 0.026, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.65
    col_ramp.color_ramp.elements[1].color = (0.055, 0.058, 0.064, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], puddle.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], asphalt.inputs["Vector"])
    nt.links.new(puddle.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(puddle.outputs["Fac"], col_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.04
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
        bsdf.inputs["Coat Roughness"].default_value = 0.05
    nt.links.new(asphalt.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    plane.data.materials.append(mat)


def build_planetary_terrain(z_level: float, mode: str = "lunar", radius: float = 280.0) -> None:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=128, y_subdivisions=128, size=radius, location=(0.0, 0.0, z_level))
    terr = bpy.context.active_object
    terr.name = f"Terrain_{mode}"
    # Procedural geometric undulations & crater bowls
    mesh = terr.data
    for v in mesh.vertices:
        x, y = v.co.x, v.co.y
        r = math.hypot(x, y)
        # Keep center landing pad flatter so spacecraft legs/wheels sit grounded
        pad = min(1.0, max(0.0, (r - 4.0) / 14.0))
        h = (
            0.35 * math.sin(x * 0.13) * math.cos(y * 0.11)
            + 0.18 * math.sin(x * 0.37 + y * 0.29)
            + 0.07 * math.cos(x * 0.91 - y * 0.77)
        )
        # Sculpt realistic impact crater rim around offset centers
        for cx, cy, cr, cd in [(18.0, 14.0, 9.0, 1.3), (-22.0, 19.0, 13.0, 1.8), (8.0, -20.0, 7.5, 0.9)]:
            d = math.hypot(x - cx, y - cy) / cr
            if d < 1.35:
                bowl = -cd * max(0.0, 1.0 - d * d) + 0.35 * cd * math.exp(-((d - 1.02) / 0.16) ** 2)
                h += bowl
        v.co.z = h * pad + 0.03 * math.sin(x * 2.1) * math.cos(y * 1.9)
    for p in mesh.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new(f"Regolith_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 1.6; n1.inputs["Detail"].default_value = 12.0; n1.inputs["Roughness"].default_value = 0.65
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 18.0; n2.inputs["Detail"].default_value = 14.0; n2.inputs["Roughness"].default_value = 0.72
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    if mode == "lunar":
        ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.11, 0.11, 0.115, 1.0)
        ramp.color_ramp.elements[1].position = 0.78; ramp.color_ramp.elements[1].color = (0.31, 0.31, 0.32, 1.0)
    else:  # Mars Jezero crater iron-oxide dust & basalt
        ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.20, 0.085, 0.045, 1.0)
        ramp.color_ramp.elements[1].position = 0.78; ramp.color_ramp.elements[1].color = (0.52, 0.26, 0.13, 1.0)
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.38; bump.inputs["Distance"].default_value = 0.05
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    nt.links.new(n1.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.94
    nt.links.new(n2.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    terr.data.materials.append(mat)


def add_camera(loc: Vector, target: Vector, lens_mm: float = 55.0, fstop: float = 0.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.02
    cam_data.clip_end = 5000.0
    if fstop > 0.0:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = (target - loc).length
        cam_data.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    direction = target - loc
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def add_sun(energy: float, color=(1.0, 0.96, 0.90), rot_deg=(48, 0, 145), angle_deg=0.6):
    ld = bpy.data.lights.new("KeySun", type="SUN")
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(angle_deg)
    lo = bpy.data.objects.new("KeySun", ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    return lo


def add_area_light(name: str, loc: Vector, target: Vector, energy: float, size_x: float, size_y: float, color=(1.0, 0.98, 0.95)):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.shape = "RECTANGLE"
    ld.energy = energy
    ld.size = size_x
    ld.size_y = size_y
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    return lo


def compress_png_under_cap(path: Path, max_bytes: int = 1_620_000) -> int:
    sz = path.stat().st_size
    if sz <= max_bytes:
        return sz
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    tmp = path.with_suffix(".opt.png")
    for sc in ("1440:-1", "1280:-1"):
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(path), "-vf", f"scale={sc}:flags=lanczos", "-compression_level", "9", str(tmp)], check=True)
        if tmp.stat().st_size <= max_bytes:
            tmp.replace(path)
            return path.stat().st_size
    tmp.replace(path)
    return path.stat().st_size


def assign_aircraft_materials(meshes, cfg):
    skin = build_flush_aerospace_material(
        f"{cfg['id']}_skin", cfg["rgb"], cfg["metallic"], cfg["roughness"],
        coat_weight=cfg.get("coat", 0.22), coat_rough=cfg.get("coat_r", 0.08),
        anisotropic=cfg.get("aniso", 0.0), seam_scale=cfg.get("seam_scale", 1.35),
        grime_strength=cfg.get("grime", 0.14),
    )
    glass = build_canopy_glass(f"{cfg['id']}_glass", tint=cfg.get("glass_tint", (0.76, 0.85, 0.92, 1.0)))
    nozzle = build_flush_aerospace_material(
        f"{cfg['id']}_nozzle", (0.18, 0.19, 0.22), 0.94, 0.26, coat_weight=0.05, anisotropic=0.45, seam_scale=4.0, grime_strength=0.22
    )
    interior = build_flush_aerospace_material(
        f"{cfg['id']}_int", (0.05, 0.055, 0.065), 0.20, 0.72, coat_weight=0.0, seam_scale=3.0, grime_strength=0.10
    )
    for obj in meshes:
        for idx, slot in enumerate(obj.material_slots):
            mn = (slot.material.name if slot.material else "").lower()
            if "glass" in mn:
                obj.material_slots[idx].material = glass
            elif "nozzle" in mn:
                obj.material_slots[idx].material = nozzle
            elif "interior" in mn:
                obj.material_slots[idx].material = interior
            else:
                obj.material_slots[idx].material = skin


AIRCRAFT_RENDERS = [
    {"id": "f15c",     "out": "39_cycles_metal_f15c_eagle.png",   "rgb": (0.36, 0.42, 0.49), "metallic": 0.44, "roughness": 0.36, "coat": 0.22, "aniso": 0.15, "hdri": "overcast", "rot": 140.0, "az": 42,  "el": 15, "dist": 2.15, "glass_tint": (0.82, 0.86, 0.90, 1.0)},
    {"id": "p51d",     "out": "40_cycles_metal_p51d_mustang.png", "rgb": (0.82, 0.85, 0.89), "metallic": 0.95, "roughness": 0.17, "coat": 0.30, "aniso": 0.65, "hdri": "sky",      "rot": 105.0, "az": 44,  "el": 16, "dist": 2.12, "glass_tint": (0.88, 0.92, 0.96, 1.0)},
    {"id": "concorde", "out": "41_cycles_metal_concorde.png",     "rgb": (0.91, 0.92, 0.94), "metallic": 0.12, "roughness": 0.18, "coat": 0.85, "coat_r": 0.05, "hdri": "sky",     "rot": 122.0, "az": 136, "el": 14, "dist": 2.18, "glass_tint": (0.14, 0.18, 0.24, 1.0)},
    {"id": "a10",      "out": "42_cycles_metal_a10_warthog.png",  "rgb": (0.34, 0.37, 0.40), "metallic": 0.26, "roughness": 0.52, "coat": 0.08, "grime": 0.24, "hdri": "overcast", "rot": 155.0, "az": 38,  "el": 16, "dist": 2.15, "glass_tint": (0.78, 0.84, 0.88, 1.0)},
    {"id": "b1b",      "out": "43_cycles_metal_b1b_lancer.png",   "rgb": (0.14, 0.16, 0.18), "metallic": 0.42, "roughness": 0.38, "coat": 0.16, "aniso": 0.20, "hdri": "sky",      "rot": 95.0,  "az": 44,  "el": 15, "dist": 2.10, "glass_tint": (0.28, 0.34, 0.40, 1.0)},
    {"id": "v22",      "out": "44_cycles_metal_v22_osprey.png",   "rgb": (0.28, 0.31, 0.35), "metallic": 0.25, "roughness": 0.50, "coat": 0.10, "grime": 0.20, "hdri": "overcast", "rot": 130.0, "az": 40,  "el": 17, "dist": 2.18, "glass_tint": (0.72, 0.80, 0.86, 1.0)},
]


def render_new_aircraft_stills(stats: dict) -> None:
    for cfg in AIRCRAFT_RENDERS:
        t0 = time.time()
        reset_scene()
        dev = configure_cycles_metal(samples=72, width=1600, height=900, exposure=0.14)
        hdri = HDRI_SKY if cfg["hdri"] == "sky" else HDRI_OVERCAST
        setup_hdri_world(hdri, rot_deg=cfg["rot"], strength=1.22)
        _, meshes = import_glb_objects(MODELS_DIR / f"{cfg['id']}_real_cad.glb")
        assign_aircraft_materials(meshes, cfg)
        mn, mx, ctr, sz, rad = get_world_bbox(meshes)
        build_wet_runway(z_level=mn.z - 0.18, size=1400.0)
        add_sun(energy=3.2 if cfg["hdri"] == "sky" else 2.2, rot_deg=(46, 0, cfg["rot"] + 25), angle_deg=1.1)

        az = math.radians(cfg["az"])
        el = math.radians(cfg["el"])
        d = rad * cfg["dist"]
        # In Blender Z-up after glTF import, nose is at +Y or -Y -> check narrowest end along Y!
        loc = ctr + Vector((math.sin(az) * math.cos(el) * d, -math.cos(az) * math.cos(el) * d, math.sin(el) * d))
        add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.04)), lens_mm=56.0, fstop=0.0)

        out = IMAGES_DIR / cfg["out"]
        bpy.context.scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        b = compress_png_under_cap(out)
        dt = time.time() - t0
        stats["renders"][cfg["id"]] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
        print(f"  CYCLES_STILL {cfg['id']:14s}: {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)


def render_3ship_formation(stats: dict) -> None:
    t0 = time.time()
    reset_scene()
    dev = configure_cycles_metal(samples=72, width=1600, height=900, exposure=0.18)
    setup_hdri_world(HDRI_SKY, rot_deg=110.0, strength=1.32)
    add_sun(energy=3.8, color=(1.0, 0.94, 0.84), rot_deg=(42, 0, 130), angle_deg=0.8)

    # Lead: SR-71A Blackbird | Starboard Wing: F-15C Eagle | Port Wing: P-51D Bare-Aluminum Mustang
    spec_list = [
        ("sr71", (0.0, 0.0, 0.0),    (0.08, 0.09, 0.11), 0.62, 0.34, 0.16, 0.0),
        ("f15c", (10.8, 5.5, -1.6),  (0.36, 0.42, 0.49), 0.44, 0.36, 0.22, 0.15),
        ("p51d", (-11.2, 6.2, 1.8),  (0.84, 0.87, 0.91), 0.96, 0.16, 0.30, 0.65),
    ]
    all_meshes = []
    for aid, offset, rgb, met, rgh, coat, aniso in spec_list:
        added, meshes = import_glb_objects(MODELS_DIR / f"{aid}_real_cad.glb")
        assign_aircraft_materials(meshes, {"id": aid, "rgb": rgb, "metallic": met, "roughness": rgh, "coat": coat, "aniso": aniso})
        for o in added:
            if o.parent is None:
                o.location = Vector(offset)
                o.rotation_euler = Euler((math.radians(4.5), math.radians(-14.0), 0.0), "XYZ")
        all_meshes.extend(meshes)

    mn, mx, ctr, sz, rad = get_world_bbox(all_meshes)
    loc = ctr + Vector((rad * 1.15, -rad * 1.48, rad * 0.36))
    add_camera(loc, ctr + Vector((0.0, 0.5, 0.0)), lens_mm=50.0)

    out = IMAGES_DIR / "45_cycles_metal_3ship_heritage_formation.png"
    bpy.context.scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    b = compress_png_under_cap(out)
    dt = time.time() - t0
    stats["renders"]["formation_3ship"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
    print(f"  CYCLES_STILL formation_3ship: {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)


def render_nasa_spacecraft_stills(stats: dict) -> None:
    # 1. NASA JWST in Deep Space Orbit
    t0 = time.time()
    reset_scene()
    dev = configure_cycles_metal(samples=80, width=1600, height=900, exposure=0.25)
    setup_space_world(star_density=240.0, ambient=0.008)
    _, meshes = import_glb_objects(MODELS_DIR / "nasa_jwst.glb")
    mn, mx, ctr, sz, rad = get_world_bbox(meshes)
    # Crisp solar key + cool Earthshine rim fill
    add_sun(energy=6.5, color=(1.0, 0.97, 0.92), rot_deg=(52, 0, 132), angle_deg=0.53)
    add_area_light("EarthShineRim", ctr + Vector((-rad * 2.2, rad * 1.8, -rad * 1.2)), ctr, energy=180.0 * rad, size_x=rad * 2.5, size_y=rad * 2.5, color=(0.35, 0.62, 1.0))
    loc = ctr + Vector((rad * 1.38, -rad * 1.48, rad * 0.62))
    add_camera(loc, ctr, lens_mm=55.0)
    out = IMAGES_DIR / "46_cycles_metal_nasa_jwst.png"
    bpy.context.scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    b = compress_png_under_cap(out)
    dt = time.time() - t0
    stats["renders"]["nasa_jwst"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
    print(f"  CYCLES_STILL nasa_jwst     : {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)

    # 2. NASA Apollo Lunar Module on Cratered Lunar Regolith (keep crisp angular NASA normals!)
    t0 = time.time()
    reset_scene()
    dev = configure_cycles_metal(samples=64, width=1600, height=900, exposure=0.20)
    setup_space_world(star_density=220.0, ambient=0.004)
    _, meshes = import_glb_objects(MODELS_DIR / "nasa_apollo_lm.glb", smooth=False)
    mn, mx, ctr, sz, rad = get_world_bbox(meshes)
    build_planetary_terrain(z_level=mn.z - 0.04, mode="lunar", radius=max(120.0, rad * 26.0))
    add_sun(energy=6.2, color=(1.0, 0.98, 0.95), rot_deg=(64, 0, 138), angle_deg=0.53)
    add_area_light("LunarFill", ctr + Vector((-rad * 1.6, -rad * 1.2, rad * 0.4)), ctr, energy=18.0 * rad, size_x=rad * 2.0, size_y=rad * 1.5, color=(0.82, 0.85, 0.92))
    loc = ctr + Vector((rad * 1.88, -rad * 1.95, rad * 0.52))
    add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.04)), lens_mm=50.0)
    out = IMAGES_DIR / "47_cycles_metal_nasa_apollo_lm.png"
    bpy.context.scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    b = compress_png_under_cap(out)
    dt = time.time() - t0
    stats["renders"]["nasa_apollo_lm"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
    print(f"  CYCLES_STILL nasa_apollo_lm: {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)

    # 3. NASA Mars 2020 Perseverance Rover on Jezero Crater Terrain
    pers_glb = RAW_CAD_ROOT / "nasa" / "perseverance.glb"
    if pers_glb.is_file():
        t0 = time.time()
        reset_scene()
        dev = configure_cycles_metal(samples=72, width=1600, height=900, exposure=0.20)
        # Warm dusty butterscotch Martian sky dome
        scene = bpy.context.scene
        w = bpy.data.worlds.new("MarsSky")
        scene.world = w
        w.use_nodes = True
        nt = w.node_tree; nt.nodes.clear()
        out_w = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (0.58, 0.34, 0.21, 1.0)
        ramp.color_ramp.elements[1].position = 0.45; ramp.color_ramp.elements[1].color = (0.28, 0.18, 0.14, 1.0)
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.15
        nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

        _, meshes = import_glb_objects(pers_glb)
        mn, mx, ctr, sz, rad = get_world_bbox(meshes)
        build_planetary_terrain(z_level=mn.z - 0.02, mode="mars", radius=max(120.0, rad * 28.0))
        add_sun(energy=4.8, color=(1.0, 0.86, 0.72), rot_deg=(54, 0, 128), angle_deg=1.4)
        loc = ctr + Vector((rad * 1.48, -rad * 1.52, rad * 0.48))
        add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.06)), lens_mm=52.0)
        out = IMAGES_DIR / "48_cycles_metal_nasa_perseverance.png"
        bpy.context.scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        b = compress_png_under_cap(out)
        dt = time.time() - t0
        stats["renders"]["nasa_perseverance"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
        print(f"  CYCLES_STILL nasa_persever : {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)


def render_khronos_pbr_heroes(stats: dict) -> None:
    # 1. Khronos CarConcept Supercar in Wet Dark Automotive Studio
    car_glb = RAW_CAD_ROOT / "khronos" / "CarConcept.glb"
    if car_glb.is_file():
        t0 = time.time()
        reset_scene()
        dev = configure_cycles_metal(samples=88, width=1600, height=900, exposure=0.22)
        setup_hdri_world(HDRI_STUDIO, rot_deg=85.0, strength=0.72)
        _, meshes = import_glb_objects(car_glb)
        mn, mx, ctr, sz, rad = get_world_bbox(meshes)
        build_wet_runway(z_level=mn.z - 0.005, size=max(80.0, rad * 35.0))
        add_area_light("OverheadStrip", ctr + Vector((0.0, 0.0, rad * 2.2)), ctr, energy=180.0 * rad * rad, size_x=rad * 3.2, size_y=rad * 0.7, color=(0.98, 0.99, 1.0))
        add_area_light("WarmRim", ctr + Vector((-rad * 2.4, rad * 1.6, rad * 0.9)), ctr, energy=110.0 * rad * rad, size_x=rad * 1.6, size_y=rad * 1.1, color=(1.0, 0.84, 0.64))
        loc = ctr + Vector((rad * 1.88, -rad * 2.08, rad * 0.48))
        add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.04)), lens_mm=60.0, fstop=5.6)
        out = IMAGES_DIR / "49_cycles_metal_khronos_supercar.png"
        bpy.context.scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        b = compress_png_under_cap(out)
        dt = time.time() - t0
        stats["renders"]["khronos_supercar"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
        print(f"  CYCLES_STILL khronos_car   : {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)

    # 2. Khronos ChronographWatch 85mm Macro Luxury Studio
    watch_glb = RAW_CAD_ROOT / "khronos" / "ChronographWatch.glb"
    if watch_glb.is_file():
        t0 = time.time()
        reset_scene()
        dev = configure_cycles_metal(samples=96, width=1600, height=900, exposure=0.25, max_bounces=10)
        setup_hdri_world(HDRI_STUDIO, rot_deg=60.0, strength=0.82)
        _, meshes = import_glb_objects(watch_glb)
        mn, mx, ctr, sz, rad = get_world_bbox(meshes)
        build_wet_runway(z_level=mn.z - 0.002 * rad, size=max(4.0, rad * 25.0))
        add_area_light("MacroKey", ctr + Vector((rad * 1.8, -rad * 1.2, rad * 2.4)), ctr, energy=160.0 * rad * rad, size_x=rad * 2.2, size_y=rad * 1.6, color=(1.0, 0.98, 0.94))
        add_area_light("CoolAccent", ctr + Vector((-rad * 2.0, rad * 1.4, rad * 1.2)), ctr, energy=90.0 * rad * rad, size_x=rad * 1.8, size_y=rad * 1.2, color=(0.76, 0.88, 1.0))
        loc = ctr + Vector((rad * 1.18, -rad * 2.28, rad * 1.88))
        add_camera(loc, ctr, lens_mm=80.0, fstop=5.6)
        out = IMAGES_DIR / "50_cycles_metal_khronos_chronograph.png"
        bpy.context.scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        b = compress_png_under_cap(out)
        dt = time.time() - t0
        stats["renders"]["khronos_chronograph"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
        print(f"  CYCLES_STILL khronos_watch : {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)

    # 3. Khronos DragonDispersion — 12-Bounce Physical Glass + Chromatic Dispersion!
    drag_glb = RAW_CAD_ROOT / "khronos" / "DragonDispersion.glb"
    if drag_glb.is_file():
        t0 = time.time()
        reset_scene()
        dev = configure_cycles_metal(samples=112, width=1600, height=900, exposure=0.22, max_bounces=12)
        setup_hdri_world(HDRI_SKY, rot_deg=140.0, strength=0.72)
        _, meshes = import_glb_objects(drag_glb)
        mn, mx, ctr, sz, rad = get_world_bbox(meshes)
        build_wet_runway(z_level=mn.z - 0.002 * rad, size=max(10.0, rad * 25.0))
        add_area_light("BackRim", ctr + Vector((-rad * 1.4, rad * 2.2, rad * 1.4)), ctr, energy=260.0 * rad * rad, size_x=rad * 2.0, size_y=rad * 1.4, color=(1.0, 0.95, 0.86))
        add_area_light("SideKey", ctr + Vector((rad * 2.2, -rad * 1.0, rad * 1.6)), ctr, energy=150.0 * rad * rad, size_x=rad * 1.8, size_y=rad * 1.4, color=(0.82, 0.92, 1.0))
        loc = ctr + Vector((rad * 1.25, -rad * 1.65, rad * 0.52))
        add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.04)), lens_mm=70.0, fstop=3.5)
        out = IMAGES_DIR / "51_cycles_metal_khronos_dragon_dispersion.png"
        bpy.context.scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        b = compress_png_under_cap(out)
        dt = time.time() - t0
        stats["renders"]["khronos_dragon_dispersion"] = {"file": f"media/images/{out.name}", "sec": round(dt, 2), "bytes": b, "device": dev}
        print(f"  CYCLES_STILL khronos_dragon: {dt:5.2f}s | {b/1024:.0f} KiB | {dev}", flush=True)


def write_cinema_soundtrack(wav_path: Path, dur_s: float = 4.0, sr: int = 48000) -> None:
    n = int(dur_s * sr)
    samples = []
    for i in range(n):
        t = i / sr
        hit = math.exp(-((t - 0.06) / 0.045) ** 2) * 0.42 * math.sin(2 * math.pi * (130 + 300 * t) * t)
        shot_u = (t % 1.0)
        swell = math.exp(-((shot_u - 0.30) / 0.25) ** 2)
        bass = 0.24 * math.sin(2 * math.pi * (55.0 + 4.0 * math.sin(0.8 * t)) * t)
        harm = 0.11 * math.sin(2 * math.pi * 165.0 * t + 0.4) * (0.65 + 0.35 * swell)
        shimmer = 0.06 * math.sin(2 * math.pi * 330.0 * t) * swell
        env = min(1.0, t / 0.03) * min(1.0, (dur_s - t) / 0.16)
        v = (bass + harm + shimmer + hit) * env * 0.65
        pan = 0.5 + 0.28 * math.sin(2 * math.pi * 0.5 * t)
        l = max(-0.85, min(0.85, v * (0.88 + 0.24 * (1 - pan))))
        r = max(-0.85, min(0.85, v * (0.88 + 0.24 * pan)))
        samples.append(struct.pack("<hh", int(l * 32767), int(r * 32767)))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(b"".join(samples))


def render_multimodel_cycles_film(stats: dict) -> None:
    """Render 96-frame (4.0s @ 24fps) 4-shot Apple M2 Metal GPU Cycles showcase film."""
    fps = 24
    shot_frames = 24
    t_start = time.time()
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    with tempfile.TemporaryDirectory(prefix="teleion_cycles_exp_") as td:
        tmp = Path(td)
        f_idx = 0

        # 4 distinct visual & material domains: Bare Aluminum Mustang -> Concorde -> NASA JWST -> Khronos Supercar
        film_shots = [
            ("p51d",     "aircraft", AIRCRAFT_RENDERS[1]),
            ("concorde", "aircraft", AIRCRAFT_RENDERS[2]),
            ("jwst",     "space",    None),
            ("supercar", "studio",   None),
        ]
        for s_name, kind, cfg in film_shots:
            reset_scene()
            configure_cycles_metal(samples=24, width=1280, height=720, exposure=0.18)
            if kind == "aircraft":
                setup_hdri_world(HDRI_SKY, rot_deg=cfg["rot"], strength=1.24)
                _, meshes = import_glb_objects(MODELS_DIR / f"{cfg['id']}_real_cad.glb")
                assign_aircraft_materials(meshes, cfg)
                mn, mx, ctr, sz, rad = get_world_bbox(meshes)
                build_wet_runway(z_level=mn.z - 0.18, size=1200.0)
                add_sun(energy=3.2, rot_deg=(46, 0, cfg["rot"] + 25), angle_deg=1.0)
                dist = rad * cfg["dist"]
                az0, az1, el0 = 32.0, 68.0, 14.0
            elif kind == "space":
                setup_space_world(star_density=240.0, ambient=0.008)
                _, meshes = import_glb_objects(MODELS_DIR / "nasa_jwst.glb")
                mn, mx, ctr, sz, rad = get_world_bbox(meshes)
                add_sun(energy=6.5, color=(1.0, 0.97, 0.92), rot_deg=(52, 0, 132), angle_deg=0.53)
                add_area_light("EarthShine", ctr + Vector((-rad * 2.2, rad * 1.8, -rad * 1.2)), ctr, energy=180.0 * rad, size_x=rad * 2.5, size_y=rad * 2.5, color=(0.35, 0.62, 1.0))
                dist = rad * 2.02
                az0, az1, el0 = 28.0, 66.0, 22.0
            else:
                setup_hdri_world(HDRI_STUDIO, rot_deg=85.0, strength=0.72)
                _, meshes = import_glb_objects(RAW_CAD_ROOT / "khronos" / "CarConcept.glb")
                mn, mx, ctr, sz, rad = get_world_bbox(meshes)
                build_wet_runway(z_level=mn.z - 0.005, size=max(80.0, rad * 35.0))
                add_area_light("OverheadStrip", ctr + Vector((0.0, 0.0, rad * 2.2)), ctr, energy=180.0 * rad * rad, size_x=rad * 3.2, size_y=rad * 0.7, color=(0.98, 0.99, 1.0))
                add_area_light("WarmRim", ctr + Vector((-rad * 2.4, rad * 1.6, rad * 0.9)), ctr, energy=110.0 * rad * rad, size_x=rad * 1.6, size_y=rad * 1.1, color=(1.0, 0.84, 0.64))
                dist = rad * 2.68
                az0, az1, el0 = 26.0, 62.0, 14.0

            cam = add_camera(ctr + Vector((dist, 0, 0)), ctr, lens_mm=58.0)
            for k in range(shot_frames):
                u = k / max(shot_frames - 1, 1)
                az = math.radians(az0 + (az1 - az0) * u)
                el = math.radians(el0 + 3.5 * math.sin(u * math.pi))
                d_cur = dist * (1.03 - 0.08 * u)
                loc = ctr + Vector((math.sin(az) * math.cos(el) * d_cur, -math.cos(az) * math.cos(el) * d_cur, math.sin(el) * d_cur))
                cam.location = loc
                cam.rotation_euler = (ctr - loc).to_track_quat("-Z", "Y").to_euler()
                bpy.context.scene.render.filepath = str(tmp / f"f_{f_idx:04d}.png")
                bpy.ops.render.render(write_still=True)
                f_idx += 1
            print(f"  CYCLES_FILM shot {s_name:10s} done ({f_idx}/{len(film_shots)*shot_frames})", flush=True)

        wav = tmp / "score.wav"
        write_cinema_soundtrack(wav, dur_s=f_idx / fps)
        out_mp4 = VIDEOS_DIR / "native_03_expanded_fleet_and_nasa_cycles_metal.mp4"
        for crf in (23, 25, 27):
            subprocess.run([
                ffmpeg, "-y", "-v", "error", "-framerate", str(fps),
                "-i", str(tmp / "f_%04d.png"), "-i", str(wav),
                "-r", str(fps), "-fps_mode", "cfr",
                "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4),
            ], check=True)
            if out_mp4.stat().st_size <= 1_720_000:
                break

        dt = time.time() - t_start
        stats["film"] = {
            "file": f"media/videos/{out_mp4.name}",
            "frames": f_idx,
            "sec": round(dt, 2),
            "sec_per_frame": round(dt / max(f_idx, 1), 3),
            "bytes": out_mp4.stat().st_size,
        }
        print(f"  CYCLES_FILM COMPLETE: {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KiB) in {dt:.1f}s ({dt/f_idx:.2f}s/f)", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "stills", "polish", "film"])
    args = ap.parse_args(argv)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads(BENCH_PATH.read_text(encoding="utf-8")) if BENCH_PATH.is_file() else {"engine": "Blender 5.3.1 Cycles Apple Metal GPU + OIDN + AgX", "renders": {}}

    if args.mode in ("all", "stills"):
        render_new_aircraft_stills(stats)
        render_3ship_formation(stats)
        render_nasa_spacecraft_stills(stats)
        render_khronos_pbr_heroes(stats)
    elif args.mode == "polish":
        # Re-render the polished aircraft, tight 3-ship formation, crisp Apollo LM & full-framed Supercar/Watch!
        for cfg in [c for c in AIRCRAFT_RENDERS if c["id"] in ("f15c", "p51d", "concorde", "a10", "v22")]:
            t0 = time.time()
            reset_scene()
            dev = configure_cycles_metal(samples=56, width=1600, height=900, exposure=0.14)
            hdri = HDRI_SKY if cfg["hdri"] == "sky" else HDRI_OVERCAST
            setup_hdri_world(hdri, rot_deg=cfg["rot"], strength=1.22)
            _, meshes = import_glb_objects(MODELS_DIR / f"{cfg['id']}_real_cad.glb")
            assign_aircraft_materials(meshes, cfg)
            mn, mx, ctr, sz, rad = get_world_bbox(meshes)
            build_wet_runway(z_level=mn.z - 0.18, size=1400.0)
            add_sun(energy=3.2 if cfg["hdri"] == "sky" else 2.2, rot_deg=(46, 0, cfg["rot"] + 25), angle_deg=1.1)
            az, el, d = math.radians(cfg["az"]), math.radians(cfg["el"]), rad * cfg["dist"]
            loc = ctr + Vector((math.sin(az) * math.cos(el) * d, -math.cos(az) * math.cos(el) * d, math.sin(el) * d))
            add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.04)), lens_mm=56.0)
            out = IMAGES_DIR / cfg["out"]
            bpy.context.scene.render.filepath = str(out)
            bpy.ops.render.render(write_still=True)
            b = compress_png_under_cap(out)
            stats["renders"][cfg["id"]] = {"file": f"media/images/{out.name}", "sec": round(time.time() - t0, 2), "bytes": b, "device": dev}
            print(f"  POLISH_STILL {cfg['id']:14s}: {time.time()-t0:5.2f}s | {b/1024:.0f} KiB", flush=True)
        render_3ship_formation(stats)
        # Re-render full-framed Supercar & Watch + crisp Apollo LM
        for fn_id, glb, out_name, loc_mul, lens in [
            ("khronos_supercar", RAW_CAD_ROOT / "khronos" / "CarConcept.glb", "49_cycles_metal_khronos_supercar.png", (1.92, -2.14, 0.50), 58.0),
            ("khronos_chronograph", RAW_CAD_ROOT / "khronos" / "ChronographWatch.glb", "50_cycles_metal_khronos_chronograph.png", (1.25, -2.35, 1.95), 76.0),
        ]:
            t0 = time.time()
            reset_scene()
            dev = configure_cycles_metal(samples=64, width=1600, height=900, exposure=0.22)
            setup_hdri_world(HDRI_STUDIO, rot_deg=78.0, strength=0.76)
            _, meshes = import_glb_objects(glb)
            mn, mx, ctr, sz, rad = get_world_bbox(meshes)
            build_wet_runway(z_level=mn.z - 0.004 * max(rad, 0.1), size=max(10.0, rad * 30.0))
            add_area_light("TopStrip", ctr + Vector((0.0, 0.0, rad * 2.4)), ctr, energy=180.0 * rad * rad, size_x=rad * 3.0, size_y=rad * 1.1, color=(0.99, 0.99, 1.0))
            add_area_light("WarmRim", ctr + Vector((-rad * 2.2, rad * 1.5, rad * 1.1)), ctr, energy=105.0 * rad * rad, size_x=rad * 1.8, size_y=rad * 1.2, color=(1.0, 0.86, 0.68))
            loc = ctr + Vector((rad * loc_mul[0], rad * loc_mul[1], rad * loc_mul[2]))
            add_camera(loc, ctr + Vector((0.0, 0.0, sz.z * 0.03)), lens_mm=lens, fstop=5.6)
            out = IMAGES_DIR / out_name
            bpy.context.scene.render.filepath = str(out)
            bpy.ops.render.render(write_still=True)
            b = compress_png_under_cap(out)
            stats["renders"][fn_id] = {"file": f"media/images/{out.name}", "sec": round(time.time() - t0, 2), "bytes": b, "device": dev}
            print(f"  POLISH_STILL {fn_id:14s}: {time.time()-t0:5.2f}s | {b/1024:.0f} KiB", flush=True)
    if args.mode in ("all", "film", "polish"):
        render_multimodel_cycles_film(stats)

    BENCH_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
