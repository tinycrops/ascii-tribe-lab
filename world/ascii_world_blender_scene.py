"""world/ascii_world_blender_scene.py — render the unified ASCII world flythrough.

Run inside Blender (headless):
  blender --background --python world/ascii_world_blender_scene.py

Reads world_scene.json (entities + the agent's camera path, from ascii_world.py)
and oscillon_points.json (the 3-D curve geometry + hues). Builds:
  * a dark glossy floor with a faint oscilloscope graticule,
  * Ben Laposky's Oscillons as glowing neon tubes (slowly turning),
  * each creature as an emissive ASCII billboard that always faces the camera, and
  * the camera keyframed along the agent's recorded exploration path.
Renders a PNG sequence (bloom is added in post, system Python). Cycles / GPU.
"""
import bpy, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = ARGV[0] if ARGV else "anim"
SCENE = json.load(open(os.path.join(HERE, "world_scene.json")))
PTS = {o["name"]: o for o in json.load(open(os.path.join(HERE, "oscillon_points.json")))["oscillons"]}
KEY_SPACING = 2     # animation frames between recorded path points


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


def graticule_floor():
    bpy.ops.mesh.primitive_plane_add(size=160, location=(0, 0, 0))
    floor = bpy.context.active_object
    m = bpy.data.materials.new("floor"); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.01, 0.02, 0.02, 1)
    b.inputs["Roughness"].default_value = 0.16
    b.inputs["Metallic"].default_value = 0.5
    floor.data.materials.append(m)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=40,
                                    size=160, location=(0, 0, 0.02))
    grid = bpy.context.active_object
    grid.modifiers.new("wf", "WIREFRAME").thickness = 0.02
    grid.data.materials.append(emission("graticule", (0.05, 0.45, 0.2), 0.6))


def build_oscillon(ent, n_frames):
    rec = PTS[ent["name"]]
    cu = bpy.data.curves.new(ent["name"], type="CURVE")
    cu.dimensions = "3D"; cu.bevel_depth = 0.02; cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    pts = rec["points"]
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    ob = bpy.data.objects.new(ent["name"], cu)
    ob.location = ent["pos"]; s = ent["scale"]; ob.scale = (s, s, s)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(emission("em_" + ent["name"], rec["hue"], 2.6))
    # slow turn for life
    try:
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    except Exception:
        pass
    ob.rotation_euler = (0, 0, 0); ob.keyframe_insert("rotation_euler", frame=1)
    ob.rotation_euler = (0, 0, math.radians(180)); ob.keyframe_insert("rotation_euler", frame=n_frames)
    return ob


def build_billboard(ent, cam):
    img = bpy.data.images.load(os.path.join(HERE, ent["img"]))
    bpy.ops.mesh.primitive_plane_add(size=1)
    pl = bpy.context.active_object
    # fit to a consistent HEIGHT so creatures stand at eye level (wide ASCII art
    # stays wide); sit on the ground.
    H = 2.8
    a = ent["aspect"]
    w, h = H * a, H
    pl.scale = (w, h, 1)
    pl.location = (ent["pos"][0], ent["pos"][1], h / 2 + 0.15)
    print(f"[ascii_world] billboard {ent['label']} -> w={w:.1f} h={h:.1f}")
    # material: emissive ASCII, dark pixels transparent (floating green art)
    m = bpy.data.materials.new("bb_" + ent["label"]); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
    tex.interpolation = "Closest"
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 7.0
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(tex.outputs["Color"], bw.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(bw.outputs["Val"], mix.inputs["Fac"])     # dark→transparent, bright→emit
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    pl.data.materials.append(m)
    con = pl.constraints.new("TRACK_TO")            # always face the camera
    con.target = cam
    con.track_axis = "TRACK_Z"; con.up_axis = "UP_Y"
    return pl


def build_camera_path():
    path = SCENE["camera_path"]
    n_frames = 1 + (len(path) - 1) * KEY_SPACING
    cam_data = bpy.data.cameras.new("cam"); cam_data.lens = 30      # wide, immersive
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    target = bpy.data.objects.new("look", None)
    bpy.context.collection.objects.link(target)
    con = cam.constraints.new("TRACK_TO")
    con.target = target; con.track_axis = "TRACK_NEGATIVE_Z"; con.up_axis = "UP_Y"
    try:
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "BEZIER"
    except Exception:
        pass
    for i, p in enumerate(path):
        fr = 1 + i * KEY_SPACING
        cam.location = p["cam"]; cam.keyframe_insert("location", frame=fr)
        target.location = p["target"]; target.keyframe_insert("location", frame=fr)
    return cam, n_frames


def enable_gpu():
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = (d.type in (backend, "CPU"))
                bpy.context.scene.cycles.device = "GPU"
                print("[ascii_world] Cycles GPU via", backend)
                return
    except Exception as e:
        print("[ascii_world] GPU setup failed:", e)


def main():
    reset()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    enable_gpu()
    sc.cycles.use_denoising = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.01, 1)
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = 1280; sc.render.resolution_y = 720

    cam, n_frames = build_camera_path()
    graticule_floor()
    for ent in SCENE["entities"]:
        if ent["type"] == "oscillon":
            build_oscillon(ent, n_frames)
        else:
            build_billboard(ent, cam)

    sc.render.image_settings.file_format = "PNG"
    if MODE == "test":
        sc.frame_set(n_frames)
        sc.cycles.samples = 64
        sc.render.filepath = os.path.join(HERE, "ascii_world_test.png")
        bpy.ops.render.render(write_still=True)
        print("[ascii_world] wrote ascii_world_test.png")
        return
    sc.frame_start, sc.frame_end = 1, n_frames
    sc.cycles.samples = 28
    sc.render.filepath = os.path.join(HERE, "ascii_world_frames", "f")
    print(f"[ascii_world] rendering {n_frames} frames")
    bpy.ops.render.render(animation=True)
    print("[ascii_world] done")


main()
