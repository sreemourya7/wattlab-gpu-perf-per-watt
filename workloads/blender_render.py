"""Workload: a Cycles render in Blender (the professional-visualization domain).

Run through Blender, not plain Python:

    blender --background --factory-startup --python-exit-code 1 --python blender_render.py -- --samples 256

It builds its own small scene (no .blend file to download), renders it on the
GPU with a fixed number of samples, and reports the work done in megasamples:

    megasamples = width x height x samples / 1,000,000

Adaptive sampling and denoising are switched off so that every run does exactly
the same amount of work.
"""

import argparse
import math
import sys
import time

import bpy


def parse_args() -> argparse.Namespace:
    # Blender keeps its own arguments; ours come after a lone "--".
    own = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--grid", type=int, default=6, help="objects per side of the grid")
    parser.add_argument("--backend", default="CUDA", help="CUDA or OPTIX")
    parser.add_argument("--allow-cpu", action="store_true", help="render on the CPU if no GPU is found")
    return parser.parse_args(own)


def use_gpu(backend: str) -> list[str]:
    """Switch Cycles to the GPU. Returns the names of the GPU devices enabled."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    if hasattr(prefs, "refresh_devices"):
        prefs.refresh_devices()
    else:
        prefs.get_devices()
    enabled = []
    for device in prefs.devices:
        device.use = device.type == backend
        if device.use:
            enabled.append(device.name)
    return enabled


def build_scene(grid: int) -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
    spacing = 2.6
    offset = (grid - 1) * spacing / 2
    for ix in range(grid):
        for iy in range(grid):
            bpy.ops.mesh.primitive_monkey_add(
                size=1.6, location=(ix * spacing - offset, iy * spacing - offset, 1.1)
            )
            monkey = bpy.context.active_object
            monkey.rotation_euler = (0.0, 0.0, 0.5 * (ix + iy))
            monkey.modifiers.new(name="smooth", type="SUBSURF").render_levels = 2
            material = bpy.data.materials.new(name=f"m{ix}_{iy}")
            material.use_nodes = True
            shader = material.node_tree.nodes.get("Principled BSDF")
            if shader is not None:
                shader.inputs["Base Color"].default_value = (0.2 + 0.13 * ix, 0.5, 0.9 - 0.13 * iy, 1.0)
                shader.inputs["Roughness"].default_value = 0.15 + 0.1 * ((ix + iy) % 4)
                shader.inputs["Metallic"].default_value = 1.0 if (ix + iy) % 3 == 0 else 0.0
            monkey.data.materials.append(material)

    bpy.ops.object.light_add(type="AREA", location=(6, -6, 12))
    light = bpy.context.active_object
    light.data.energy = 4000
    light.data.size = 8
    light.rotation_euler = (math.radians(35), 0, math.radians(45))

    bpy.ops.object.camera_add(location=(0, -24, 15), rotation=(math.radians(60), 0, 0))
    bpy.context.scene.camera = bpy.context.active_object


def main() -> None:
    args = parse_args()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    gpus = use_gpu(args.backend)
    if gpus:
        scene.cycles.device = "GPU"
        print(f"device: {', '.join(gpus)} ({args.backend})", flush=True)
    elif args.allow_cpu:
        scene.cycles.device = "CPU"
        print("device: CPU (no GPU device found)", flush=True)
    else:
        raise RuntimeError(f"no {args.backend} GPU device found; try --backend OPTIX or --allow-cpu")

    build_scene(args.grid)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False

    print("WATTLAB_BEGIN", flush=True)
    start = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    elapsed = time.perf_counter() - start
    print("WATTLAB_END", flush=True)

    megasamples = args.width * args.height * args.samples / 1e6
    print(f"resolution={args.width}x{args.height} samples={args.samples} elapsed={elapsed:.3f}s", flush=True)
    print(f"megasamples: {megasamples:.3f}", flush=True)


main()
