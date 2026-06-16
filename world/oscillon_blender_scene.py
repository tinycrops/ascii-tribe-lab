"""world/oscillon_blender_scene.py — build & render the Oscillon constellation.

Run INSIDE Blender (headless):
  blender --background --python world/oscillon_blender_scene.py -- still
  blender --background --python world/oscillon_blender_scene.py -- anim

Reads oscillon_points.json and builds each 3-D space-curve as a glowing emissive
tube (Laposky's photographed beam, made volumetric), floating above a dark glossy
floor printed with a faint oscilloscope graticule. A fog-glow in the compositor
gives the long-exposure bloom; the camera orbits the constellation. Cycles/GPU.
"""
import bpy, json, math, os, sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PTS = os.path.join(HERE, "oscillon_points.json")
OUT_STILL = os.path.join(HERE, "oscillon_render_hero.png")
OUT_ANIM = os.path.join(HERE, "oscillon_render")          # blender appends frames/ext
OUT_MP4 = os.path.join(HERE, "oscillon_blender.mp4")

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = argv[0] if argv else "still"


# ── clean slate ───────────────────────────────────────────────────────────────
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def emission(name, rgb, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def build_curve(item, location, scale):
    cu = bpy.data.curves.new(item["name"], type="CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 2
    cu.bevel_depth = 0.017
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    pts = item["points"]
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    ob = bpy.data.objects.new(item["name"], cu)
    ob.location = location
    ob.scale = (scale, scale, scale)
    bpy.context.collection.objects.link(ob)
    # glowing tube + a faint glass-like core gives it body
    ob.data.materials.append(emission("em_" + item["name"], item["hue"], 2.4))
    return ob


def graticule_floor():
    # dark glossy plane
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -3.2))
    floor = bpy.context.active_object
    m = bpy.data.materials.new("floor"); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.01, 0.02, 0.02, 1)
    bsdf.inputs["Roughness"].default_value = 0.18
    bsdf.inputs["Metallic"].default_value = 0.4
    floor.data.materials.append(m)
    # faint emissive graticule (oscilloscope screen grid) just above the floor
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24,
                                    size=40, location=(0, 0, -3.18))
    grid = bpy.context.active_object
    wf = grid.modifiers.new("wf", "WIREFRAME")
    wf.thickness = 0.012
    grid.data.materials.append(emission("graticule", (0.06, 0.5, 0.22), 1.1))


def setup_camera_and_orbit(n_frames=0, still_angle_deg=35.0):
    target = bpy.data.objects.new("target", None)
    target.location = (0, 0, 0.2)
    bpy.context.collection.objects.link(target)
    cam_data = bpy.data.cameras.new("cam"); cam_data.lens = 52
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.collection.objects.link(pivot)
    cam.parent = pivot
    cam.location = (0, -13.5, 4.4)
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    if n_frames > 1:                       # orbit: spin the pivot a full turn
        try:
            bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
        except Exception:
            pass
        pivot.rotation_euler = (0, 0, 0)
        pivot.keyframe_insert("rotation_euler", frame=1)
        pivot.rotation_euler = (0, 0, math.radians(360))
        pivot.keyframe_insert("rotation_euler", frame=n_frames)
    else:
        pivot.rotation_euler = (0, 0, math.radians(still_angle_deg))
    return cam, pivot


def world_haze():
    """A whisper of volume scatter so the beams glow into the air (the photographic
    bloom itself is added in post, in system Python, for version-stability)."""
    sc = bpy.context.scene
    w = sc.world
    nt = w.node_tree
    bg = nt.nodes.get("Background")
    out = nt.nodes.get("World Output")
    scatter = nt.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (0.3, 0.7, 0.5, 1)
    scatter.inputs["Density"].default_value = 0.004
    if out:
        nt.links.new(scatter.outputs["Volume"], out.inputs["Volume"])


def enable_gpu():
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                if any(d.type == backend for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = (d.type in (backend, "CPU"))
                    bpy.context.scene.cycles.device = "GPU"
                    print(f"[oscillon] Cycles GPU via {backend}")
                    return backend
            except Exception as e:
                print("[oscillon] backend", backend, "failed:", e)
    except Exception as e:
        print("[oscillon] GPU setup failed, CPU:", e)
    return None


def main():
    reset()
    data = json.loads(open(PTS).read())["oscillons"]

    # constellation layout: hero in the centre, the rest on a ring
    ring = [o for o in data if o["scale"] < 1.4]
    hero = [o for o in data if o["scale"] >= 1.4] or [data[0]]
    for o in hero:
        build_curve(o, (0, 0, 0.4), o["scale"])
    R = 4.0
    for i, o in enumerate(ring):
        a = 2 * math.pi * i / max(1, len(ring))
        z = 0.4 + 0.9 * math.sin(a * 1.5)
        build_curve(o, (R * math.cos(a), R * math.sin(a), z), o["scale"])

    graticule_floor()

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    enable_gpu()
    sc.cycles.use_denoising = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.01, 1)
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.render.film_transparent = False
    world_haze()
    sc.render.image_settings.file_format = "PNG"

    if MODE == "anim":
        n = 72
        setup_camera_and_orbit(n)
        sc.frame_start, sc.frame_end = 1, n
        sc.cycles.samples = 40
        sc.render.filepath = os.path.join(HERE, "oscillon_blender_frames", "f")
        bpy.ops.render.render(animation=True)
        print("[oscillon] wrote frame sequence to oscillon_blender_frames/")
    else:
        setup_camera_and_orbit(0)              # static, flattering angle
        sc.cycles.samples = 160
        sc.render.filepath = os.path.join(HERE, "oscillon_render_hero_raw.png")
        bpy.ops.render.render(write_still=True)
        print("[oscillon] wrote oscillon_render_hero_raw.png")


main()
