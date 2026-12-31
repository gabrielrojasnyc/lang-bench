"""The 3D shots of the film. Run inside Blender:
blender -b --factory-startup -P film.py -- <hook|cpu|gpu|token|close> <output folder> [part/parts | video frame ...]
GEIST_FONTS is the fonts folder of the geist npm package. SIZE=2000x800 renders a wide cover instead."""
import os
import random
import sys
from math import radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from timing import story, video_frames

FONTS = Path(os.environ["GEIST_FONTS"])
SHOTS = {"hook": (0, 75), "cpu": (75, 270), "gpu": (270, 435), "token": (435, 615), "close": (615, 720)}

# Tokens per second: cpu/results/results.md (plain loop) and gpu/results/results.md (Qwen3 1.7B)
RACES = {
    "cpu": {"C++": 184.2, "Rust": 183.0, "Java": 162.2, "Go": 143.7, "Node.js": 95.3, "Python": 2.79},
    "gpu": {"C++": 123.0, "Rust": 122.6, "Java": 123.0, "Go": 122.8, "Node.js": 121.9, "Python": 123.1},
}
# Start and end of the race. It shows one real second in slow motion, so speeds are constant and true.
RACE_FRAMES = {"cpu": (90, 195), "gpu": (285, 375)}
TRACK, LANE = 10.0, 1.7

# Milliseconds per token for Java, drawn three units to the millisecond
ENGINE_MS, JAVA_MS, SCALE = 8.10, 0.03, 3.0

WHITE, ROSE = (0.9, 0.92, 1.0), (1.0, 0.035, 0.13)
random.seed(7)
link = lambda obj: bpy.context.collection.objects.link(obj) or obj


def glow(color, strength, fade=(12, 48), flicker=False):
    """Light that dims with distance, so the hall dissolves into black."""
    m = bpy.data.materials.new("glow")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    out, emit = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*color, 1)
    view, ramp = nodes.new("ShaderNodeCameraData"), nodes.new("ShaderNodeMapRange")
    for name, value in zip(("From Min", "From Max", "To Min", "To Max"), (*fade, strength, 0)):
        ramp.inputs[name].default_value = value
    links.new(view.outputs["View Distance"], ramp.inputs["Value"])
    source = ramp.outputs["Result"]
    if flicker:
        life, times = nodes.new("ShaderNodeAttribute"), nodes.new("ShaderNodeMath")
        life.attribute_name, times.operation = "life", "MULTIPLY"
        links.new(source, times.inputs[0])
        links.new(life.outputs["Fac"], times.inputs[1])
        source = times.outputs["Value"]
    links.new(source, emit.inputs["Strength"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def solid(color, roughness, specular=0.5):
    m = bpy.data.materials.new("solid")
    m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = specular
    return m


def boxes(items, mat):
    """items: (centre, size, life). One mesh, however many boxes."""
    verts, faces, lives = [], [], []
    for (cx, cy, cz), (sx, sy, sz), life in items:
        n = len(verts)
        verts += [(cx + a * sx / 2, cy + b * sy / 2, cz + c * sz / 2)
                  for c in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces += [tuple(n + i for i in f) for f in
                  ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
        lives += [life] * 6
    mesh = bpy.data.meshes.new("boxes")
    mesh.from_pydata(verts, [], faces)
    mesh.attributes.new("life", "FLOAT", "FACE").data.foreach_set("value", lives)
    mesh.materials.append(mat)
    return link(bpy.data.objects.new("boxes", mesh))


def lines(segments, width, mat):
    curve = bpy.data.curves.new("lines", "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", width / 2, 0
    for start, end in segments:
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co, spline.points[1].co = (*start, 1), (*end, 1)
    curve.materials.append(mat)
    return link(bpy.data.objects.new("lines", curve))


def edges(low, high):
    (a, b, c), (d, e, f) = low, high
    p = [(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(p[i], p[j]) for i, j in pairs]


def font(path):
    return bpy.data.fonts.load(str(FONTS / path), check_existing=True)


def text(body, location, size, mat, face="geist-sans/Geist-Bold.ttf", outline=0, depth=0, align="CENTER"):
    curve = bpy.data.curves.new("text", "FONT")
    curve.body, curve.size, curve.font, curve.align_x = body, size, font(face), align
    curve.extrude = depth
    if outline:
        curve.fill_mode, curve.bevel_depth, curve.bevel_resolution = "NONE", outline, 0
    curve.materials.append(mat)
    obj = link(bpy.data.objects.new("text", curve))
    obj.location, obj.rotation_euler = location, (radians(90), 0, 0)
    return obj


def camera(shots, lens):
    """shots: (frame, position, look-at point[, lens])"""
    data = bpy.data.cameras.new("camera")
    data.lens, data.clip_start = lens, 0.01
    data.sensor_fit, data.sensor_height = "VERTICAL", 45  # the same height of view at any picture width
    cam = link(bpy.data.objects.new("camera", data))
    cam.rotation_mode = "QUATERNION"
    path = []
    for frame, position, target, *zoom in shots:
        turn = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y")
        path.append((frame, Vector(position), turn, zoom[0] if zoom else lens))
    bpy.context.scene.camera = cam

    def place(frame):
        """Smooth start and stop between shots, plus a slight handheld drift."""
        before = max((p for p in path if p[0] <= frame), key=lambda p: p[0], default=path[0])
        after = min((p for p in path if p[0] >= frame), key=lambda p: p[0], default=path[-1])
        span = after[0] - before[0]
        t = (frame - before[0]) / span if span else 0
        t = t * t * t * (t * (6 * t - 15) + 10)
        drift = Vector((sin(frame / 19), sin(frame / 23 + 1), sin(frame / 17 + 2))) * 0.012
        cam.location = before[1].lerp(after[1], t) + drift
        cam.rotation_quaternion = before[2].slerp(after[2], t)
        data.lens = before[3] + (after[3] - before[3]) * t
    return cam, place


def hall(near=-14, far=70, half=8.5, height=9.5, level=0.55):
    """An original warehouse: portal frames, roof trusses, windows, side stairs."""
    strong, faint, roof = [], [], []
    for y in range(near, far, 5):
        for s in (-1, 1):
            x = s * half
            strong += edges((x - 0.16, y - 0.16, 0), (x + 0.16, y + 0.16, height))
            faint += [((x, y, z), (x, y + 5, z)) for z in (1.1, 3.4, 5.6, 7.8)]
            faint += [((x, y + 2.5, 3.4), (x, y + 2.5, 7.8))]
        roof += [((-half, y, height), (half, y, height)), ((-half, y, height - 1.1), (half, y, height - 1.1))]
        steps = 10
        for i in range(steps):
            a, b = -half + 2 * half * i / steps, -half + 2 * half * (i + 1) / steps
            low, high = height - 1.1, height
            roof.append(((a, y, low if i % 2 else high), (b, y, high if i % 2 else low)))
    for x in (-half, -half / 2, 0, half / 2, half):
        roof.append(((x, near, height), (x, far, height)))
    for start in (6, 31):
        for i in range(14):
            y, z = start + i * 0.55, i * 0.36
            for s in (-1, 1):
                a, b = s * (half - 0.3), s * (half - 2.0)
                faint += [((a, y, z), (b, y, z)), ((a, y, z), (a, y, z + 0.36)), ((b, y, z), (b, y, z + 0.36)),
                          ((a, y, z + 0.36), (a, y + 0.55, z + 0.36)), ((b, y, z + 0.36), (b, y + 0.55, z + 0.36))]
    lines(strong, 0.028, glow(WHITE, level))
    lines(faint, 0.016, glow(WHITE, level * 0.6))
    beams = lines(roof, 0.02, glow(WHITE, level * 0.8))
    floor = solid((0.004, 0.004, 0.005), 0.16, 0.6)
    boxes([((0, 25, -0.05), (120, 160, 0.1), 1)], floor)
    return beams


def drifting_pixels(count, center, spread, mat, update):
    """Ribbons of square pixels that crawl along the walls and floor."""
    seeds = [(random.random(), random.gauss(0, 1), random.gauss(0, 1), random.random()) for _ in range(count)]
    obj = boxes([((0, 0, 0), (1, 1, 1), 1)] * count, mat)
    corners = [(a, b, c) for c in (-0.5, 0.5) for a, b in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]

    def move(frame):
        coords, lives = [], []
        for u, g, h, phase in seeds:
            along = (u + frame * 0.0016) % 1
            y = round((center[1] + (along - 0.5) * spread[1]) / 0.13) * 0.13
            wave = sin(along * 9 + 1) * spread[0]
            x = round((center[0] + wave + g * 0.35) / 0.13) * 0.13
            z = max(0.02, round((center[2] + sin(along * 6) * spread[2] + h * 0.3 * (spread[2] > 0)) / 0.13) * 0.13)
            for a, b, c in corners:
                coords += (x + a * 0.115, y + b * 0.115, z + c * 0.03)
            lives += [max(0.05, sin(frame * 0.12 + phase * 40) * 0.5 + 0.5)] * 6
        obj.data.vertices.foreach_set("co", coords)
        obj.data.attributes["life"].data.foreach_set("value", lives)
        obj.data.update()
    update.append(move)


def stage(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.eevee.use_raytracing = True
    scene.render.resolution_x, scene.render.resolution_y = map(int, os.environ.get("SIZE", "1080x1350").split("x"))
    scene.render.fps = 30
    scene.render.use_motion_blur = False
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("black")
    scene.world.use_nodes = True
    next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND").inputs["Color"].default_value = (0, 0, 0, 1)
    return scene


def hook(update):
    hall()
    bright, rose, body = glow(WHITE, 1.6), glow(ROSE, 2.4), solid((0.006, 0.006, 0.008), 0.25)
    y = 8.0
    for word, x, z, mat in (("JAVA", 0, 5.55, rose), ("O", -0.95, 3.2, bright), ("R", 1.0, 3.2, bright), ("RUST?", 0, 0.85, bright)):
        text(word, (x, y, z), 2.75, body, depth=0.22)
        text(word, (x, y, z), 2.75, mat, outline=0.022, depth=0.24)
    drifting_pixels(700, (0, 14, 0.03), (4, 40, 0), glow(WHITE, 1.1, flicker=True), update)
    drifting_pixels(500, (-8.3, 16, 4.5), (0.05, 34, 2.6), glow(WHITE, 0.9, flicker=True), update)
    o = (-0.95, y, 4.17)
    return camera([(0, (1.6, -1.2, 2.6), (0, 8, 3.9)), (46, (0.5, 0.2, 3.4), (-0.1, 8, 4.05)),
                   (74, (o[0], 9.6, o[2]), (o[0], 30, 3.6))], 26)


def race(name, update):
    roof = hall(level=0.38)
    start, end = RACE_FRAMES[name]
    speeds, fastest = RACES[name], max(RACES[name].values())
    grid = [((x * LANE, 0, 0.01), (x * LANE, TRACK, 0.01)) for x in range(-3, 4)]
    ticks = [((-3 * LANE, d, 0.01), (3 * LANE, d, 0.01)) for d in (0, TRACK)]
    lines(grid, 0.014, glow(WHITE, 0.35))
    lines(ticks, 0.05, glow(WHITE, 1.0))
    lines(edges((-3 * LANE, TRACK - 0.02, 0), (3 * LANE, TRACK + 0.02, 2.2)), 0.03, glow(WHITE, 0.7))
    drifting_pixels(500, (-8.3, 16, 4.5), (0.05, 34, 2.6), glow(WHITE, 0.7, flicker=True), update)
    drifting_pixels(500, (8.3, 14, 3.5), (0.05, 34, 2.6), glow(WHITE, 0.7, flicker=True), update)
    runners = []
    for i, (language, speed) in enumerate(speeds.items()):
        x, color = (i - 2.5) * LANE, ROSE if language == "Java" else WHITE
        head = boxes([((0, -0.3, 0.32), (0.62, 0.6, 0.6), 1)], glow(color, 2.6, (25, 80)))
        beam = boxes([((0, 0.5, 0.05), (0.4, 1, 0.06), 1)], glow(color, 0.75, (25, 80)))
        sparks = []
        for _ in range(230):
            back = random.random() ** 1.7
            sparks.append(((round(random.gauss(0, 0.2) / 0.1) * 0.1, -0.7 - round(back * 44) * 0.1,
                            0.08 + round(random.random() * (1 - back) * 6) * 0.1), (0.085, 0.085, 0.085),
                           (1 - back) * random.uniform(0.3, 1)))
        tail = boxes(sparks, glow(color, 1.9, (25, 80), flicker=True))
        label = text(language, (x, 0, 1.55), 0.37, glow(color, 1.5, (30, 90)))
        count = text("0", (x, 0, 1.08), 0.42, glow(color, 1.5, (30, 90)), "geist-mono/GeistMono-Bold.ttf")
        for obj in (head, beam, tail):
            obj.location.x = x
        plate = boxes([((0, 0, 0), (1.3, 0.95, 0.01), 1)], glow(WHITE, 0))  # keeps lines from crossing the numbers
        runners.append((speed, head, beam, tail, label, count, plate))
    if name == "cpu":
        path = [(75, (1.2, -4.4, 1.0), (-0.4, 9, 1.0)), (100, (0.6, -3.8, 1.3), (-0.3, 9, 0.8)),
                (184, (0, -2.6, 18.5), (0, 6.7, 0), 53), (269, (0, -1.8, 18.2), (0, 6.7, 0), 54)]
    else:
        path = [(270, (0, -4.6, 1.0), (0, 9, 0.9)), (296, (0, -3.6, 1.4), (0, 9, 0.8)),
                (366, (0, -2.6, 18.5), (0, 6.7, 0), 53), (434, (0, -1.8, 18.2), (0, 6.7, 0), 54)]
    cam, place = camera(path, 30)

    def move(frame):
        t = min(max((frame - start) / (end - start), 0), 1)
        roof.hide_render = cam.location.z > 7.5
        for speed, head, beam, tail, label, count, plate in runners:
            y = TRACK * speed / fastest * t
            head.location.y = tail.location.y = y
            beam.scale.y = max(y, 0.001)
            travelled = min(1, y / 4.5)
            tail.scale.y, tail.hide_render = max(travelled, 0.001), y < 0.8
            for obj, above, behind in ((label, 1.2, 0), (count, 0.62, 0), (plate, 1.02, -0.05)):
                obj.location = Vector((head.location.x, y, 0.4)) + cam.rotation_quaternion @ Vector((0, above, behind))
                obj.scale = [1.22 if cam.location.z > 14 else 1 + 0.22 * max(0, cam.location.z - 6) / 8] * 3
                obj.rotation_mode, obj.rotation_quaternion = "QUATERNION", cam.rotation_quaternion
            final = frame >= end
            count.data.body = f"{speed:.1f}" if final else f"{speed * t:.0f}"
    update.append(move)
    return cam, place


def token(update):
    hall(near=-40, far=60, half=16, height=13, level=0.3)
    length, tail = ENGINE_MS * SCALE, JAVA_MS * SCALE
    size = 3.0
    low, high = (-length, 0, 0.0), (0, size, size)
    boxes([((-length / 2, size / 2, size / 2), (length, size, size), 1)], solid((0.012, 0.012, 0.015), 0.3))
    lines(edges(low, high), 0.03, glow(WHITE, 1.3, (10, 45)))
    marks = [((-length + ms * SCALE, -0.01, 0), (-length + ms * SCALE, -0.01, 0.35 if ms % 1 else 0.8))
             for ms in [i / 4 for i in range(int(ENGINE_MS * 4) + 1)]]
    lines(marks, 0.022, glow(WHITE, 1.0, (8, 30)))
    for ms in range(1, 9):
        text(str(ms), (-length + ms * SCALE + 0.1, -0.02, 0.5), 0.36, glow(WHITE, 1.0, (8, 30)),
             "geist-mono/GeistMono-Bold.ttf", align="LEFT")
    cells = [(x, z) for x in range(int(length / 0.15)) for z in range(7, 19)]
    chosen = random.sample(cells, 900)
    grid = boxes([((-length + 0.075 + x * 0.15, -0.012, z * 0.15), (0.125, 0.02, 0.125), 1) for x, z in chosen],
                 glow(WHITE, 0.95, (9, 34), flicker=True))
    phases = [random.random() * 6.28 for _ in chosen]
    boxes([((tail / 2, size / 2, size / 2), (tail, size, size), 1)], glow(ROSE, 2.6, (30, 90)))

    def move(frame):
        lives = []
        for (x, _), p in zip(chosen, phases):
            lives += [max(0.03, sin(x * 0.12 - frame * 0.35 + p) * 0.6 + 0.25)] * 6
        grid.data.attributes["life"].data.foreach_set("value", lives)
        grid.data.update()
    update.append(move)
    # Seen from the left, so the end face never makes Java's share look bigger than it is.
    return camera([(435, (-length - 4.2, -5.6, 3.9), (-length + 3, 1, 1.4)),
                   (460, (-length - 1.6, -4.2, 2.9), (-length + 0.6, 0, 1.5)),
                   (550, (-1.5, -3.6, 2.5), (-0.1, 0, 1.75)),
                   (614, (-0.95, -2.3, 2.25), (-0.06, 0, 1.85))], 26)


def close(update):
    hall(level=0.42)
    drifting_pixels(900, (0, 16, 0.03), (4.5, 44, 0), glow(ROSE, 1.7, flicker=True), update)
    drifting_pixels(500, (-8.3, 16, 4.5), (0.05, 34, 2.6), glow(WHITE, 0.6, flicker=True), update)
    return camera([(615, (0, -9.0, 2.2), (0, 20, 3.4)), (719, (0, -3.0, 2.9), (0, 20, 3.7))], 26)


name, output, *frames = sys.argv[sys.argv.index("--") + 1:]
scene, update = stage(name), []
build = {"hook": hook, "token": token, "close": close}.get(name, lambda u: race(name, u))
_, place = build(update)
todo = video_frames(*SHOTS[name])
if frames and "/" in frames[0]:
    part, parts = map(int, frames[0].split("/"))
    todo = todo[part - 1::parts]
elif frames:
    todo = map(int, frames)
for frame in todo:
    moment = story(frame)
    place(moment)
    for move in update:
        move(moment)
    scene.render.filepath = f"{output}/{frame:04d}.png"
    bpy.ops.render.render(write_still=True)
