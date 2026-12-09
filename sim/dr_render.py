"""Domain-randomized re-render of a VALIDATED physics replay (docs/specs/S9_sim_dr_collect.md).

    /isaac-sim/python.sh sim/dr_render.py config=<dr_config.json> ep=<prep episode dir> log=<physics_log.json from
        physics_replay.py pose_log=1> object=<object USD> object_id=<id> variants=0,1 out=<render root>
        [src_root_host=<source LeRobot dataset dir on the host, for the export step>] [max_frames=0] [stride=1]
        [override=<json merged into the sampled parameters, for tests>] [override_file=<json file, same>]
        [serve=<port>: S10 closed loop render server, see below]

serve=<port> (2026-11-30, S10 closed loop): build ONE variant's scene exactly as below, then render on request instead of
from a finished log. sim/physics_replay.py policy=... render_port=<port> writes log=<init json> (frame 0 only: link and
cup poses, bin, link names) after its settle, this process waits for that file, builds the scene and sets the exposure
on frame 0, then listens on 127.0.0.1:<port>. Per request (4-byte length + .npz): link_poses (n, 7) and cup_pose (7,) in
the physics log's [x y z qw qx qy qz]; reply: front-left and wrist uint8 RGB at the real lens sizes. No render lag here
(the physics side delays the images); the scene parameters go to <out>/<variant dir>/manifest.json as usual.

What it does, per variant (one new stage each):
- Robot: the same asset as the replay, physics off; every link is placed at the world pose the physics replay logged
  for that frame, so contacts and tracking residuals are kept. Skin: the black matte override
  (assets/omx_f/omx_f_material_override.usda, as sim/render_black_replay.py) or the asset's own materials.
- Object: the variant USD (the one the replay validated), placed at its logged pose; appearance randomized
  (printed / plain paper, plastic, metal, ceramic, patterned: a texture made here + an OmniPBR material).
- Scene (EricC 2026-10-31): no table -- the ground IS the old table top (z = 0, where the cup stands), only the robot's
  riser (the platform under the base, 14.4 cm) stays, so every height relative to the arm is unchanged. Ground
  outdoors (sky, optional sun; campus-style surfaces and surroundings, no walls -- the former room mode was removed
  2026-11-05) or a studio; NVIDIA Base MDL materials or plain colours;
  HDRI dome light; extra sphere lights; optional props on the ground outside the arm's reach. The physics table is
  the same plane without an edge (physics_replay.py, 2026-11-05), so an object never ends below z = 0; if one does (a
  replay from before that change) it is rejected: on a ground it would sink.
- Cameras: front-left and wrist with the calibrated lenses (padded pinhole render remapped to the real distortion,
  as physics_replay.py); the wrist camera is a child of link5.
- Capture: Isaac Replicator (render products, rgb + instance segmentation annotators, orchestrator.step with RTX
  subframes). The randomization itself is sampled here with numpy from a per-variant seed and written as plain USD,
  so every value is in the manifest (S5 section 5 item 1: a variant must be traceable to its source and parameters).
Output: <out>/<object_id>_<episode dir>_v<k>/{front-left,wrist}/frame_NNNNN.jpg + manifest.json (the format
scripts/sim_replay_augment.py reads: action and observation.state are the SOURCE episode's, unchanged).
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

A = dict(a.split("=", 1) for a in sys.argv[1:])
HERE = Path(__file__).resolve().parent


def _repo():
    for c in (A.get("repo"), os.environ.get("OMX_REPO")):
        if c:
            return Path(c)
    for p in HERE.parents:
        if (p / "calibration").is_dir() and (p / "reach_logger").is_dir():
            return p
    return Path(r"D:\teleoperation_pick_place")


REPO = _repo()


def P(x):
    p = Path(x)
    return p if p.is_absolute() or p.exists() else REPO / p


sys.path[:0] = [str(HERE), str(REPO / "sim"), str(REPO)]
import numpy as np  # noqa: E402
import camera_distortion as cd  # noqa: E402
import dr_ground as DG  # noqa: E402

CFG = json.loads(Path(A["config"]).read_text())
CC = CFG["cameras"]; RC = CFG["render"]


def _object_params():
    """This object's objects.geometry entry, from the objects.json sim/dr_objects.py wrote next to the object USD
    (2026-11-13: a "shape": "bottle" gets the bottle look below instead of the cup textures). {} if not found."""
    j = Path(A["object"]).parent / "objects.json"
    try:
        for o in json.loads(j.read_text())["objects"]:
            if o["id"] == A.get("object_id"):
                return o
    except (OSError, ValueError, KeyError) as e:
        print(f"object params: {j} not readable ({e}); using the cup look", flush=True)
    return {}


OBJ = _object_params()
I = cd.load_model(P(CC["front_left_intr"])); Iw = cd.load_model(P(CC["wrist_intr"]))


def lens_maps(m):
    us, vs = np.meshgrid(np.arange(m.width, dtype=np.float64), np.arange(m.height, dtype=np.float64))
    ideal = cd.undistort_pixels(np.stack([us.ravel(), vs.ravel()], 1), m)
    cx, cy = m.K[0, 2], m.K[1, 2]
    hw = int(math.ceil(max(np.abs(ideal[:, 0] - cx).max(), m.width / 2))) + 2
    hh = int(math.ceil(max(np.abs(ideal[:, 1] - cy).max(), m.height / 2))) + 2
    return 2 * hw, 2 * hh, (ideal[:, 0] - cx + hw).reshape(m.height, m.width).astype(np.float32), (ideal[:, 1] - cy + hh).reshape(m.height, m.width).astype(np.float32)


RW, RH, MX, MY = lens_maps(I); RWw, RHw, MXw, MYw = lens_maps(Iw)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": RW, "height": RH, **({"renderer": A["renderer"]} if "renderer" in A else {}),
                   **({"extra_args": A["kit_args"].split()} if "kit_args" in A else {})})   # kit_args="--/persistent/rtx/modes/rt2/enabled=true" for render tests   # renderer=PathTracing for render tests
import carb.settings  # noqa: E402
import cv2  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation as Rr, Slerp  # noqa: E402
import inspect  # noqa: E402
try:
    import omni.replicator.core as rep
except ImportError:
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.replicator.core", True)
    import omni.replicator.core as rep
REP_STEP = dict(delta_time=0.0)
if "pause_timeline" in inspect.signature(rep.orchestrator.step).parameters:
    REP_STEP["pause_timeline"] = True
carb.settings.get_settings().set("/rtx/post/dlss/execMode", 0)
for _k, _v in json.loads(A.get("rtx", "{}")).items():   # render tests: rtx='{"/rtx/translucency/worldEps": 0.001}'
    carb.settings.get_settings().set(_k, _v)
AP = 20.955

E = json.load(open(Path(A["ep"]) / "episode.json"))
SERVE = int(A.get("serve", "0"))
# 2026-12-10: save_depth=1 also writes the simulator's metric depth (distance_to_image_plane = z along the optical axis, which a
# lens distortion does not change) for both cameras: <cam>_depth/frame_NNNNN.png, uint16 millimetres, 0 = no surface. Sampled with the SAME
# real-lens remap as the rgb but NEAREST, never interpolated (a blend across an edge is a depth that exists nowhere). Default 0 = nothing changes.
SAVE_DEPTH = int(A.get("save_depth", "0"))
if SERVE:   # the physics side writes its frame-0 log after the settle; wait for it
    import time as _time
    for _ in range(3600):
        if Path(A["log"]).exists():
            _time.sleep(0.5); break
        _time.sleep(1.0)
LOG = json.load(open(A["log"]))
ROWS = LOG["log"]
assert ROWS and "link_poses" in ROWS[0], "the replay was run without pose_log=1"
LINK_NAMES = [p.rsplit("/", 1)[-1] for p in LOG["link_bodies"]]
REPLAY_ASSET = P(LOG["args"].get("asset", "assets/omx_f_generated/omx_f_real.usda"))
N = len(E["state"])
# poses per source frame: frame 0 = the first logged pose (the replay logs frames 1..N-1)
POSE = {0: ROWS[0]}
for r in ROWS:
    POSE[r["frame"]] = r
FRAMES = [f for f in range(N) if f in POSE or f == 0]
if int(A.get("stride", RC.get("stride", 1))) > 1:
    FRAMES = FRAMES[::int(A.get("stride", RC.get("stride", 1)))]
if int(A.get("max_frames", RC.get("max_frames", 0))):
    FRAMES = FRAMES[:int(A.get("max_frames", RC.get("max_frames", 0)))]
if "only_frames" in A:   # 2026-11-20 debug: render just these source frames (e.g. only_frames=400,406)
    _keep = {int(x) for x in A["only_frames"].split(",")}; FRAMES = [f for f in FRAMES if f in _keep]
LAG = 0.0 if SERVE else float(CC.get("render_lag_frames", 0.0))


def M44(p):   # [x y z qw qx qy qz] -> 4x4
    T = np.eye(4); T[:3, :3] = Rr.from_quat([p[4], p[5], p[6], p[3]]).as_matrix(); T[:3, 3] = p[:3]
    return T


def pose_at(t, key, i=None):
    """pose at (possibly fractional) frame t: lerp position, slerp rotation."""
    t = min(max(t, 0.0), max(POSE)); a = int(math.floor(t)); b = min(a + 1, max(POSE))
    while a not in POSE:
        a -= 1
    while b not in POSE and b < max(POSE):
        b += 1
    pa = POSE[a][key] if i is None else POSE[a][key][i]; pb = POSE[b][key] if i is None else POSE[b][key][i]
    if a == b or abs(t - a) < 1e-9:
        return M44(pa)
    w = (t - a) / (b - a)
    T = np.eye(4); T[:3, 3] = (1 - w) * np.array(pa[:3]) + w * np.array(pb[:3])
    rs = Rr.from_quat([[pa[4], pa[5], pa[6], pa[3]], [pb[4], pb[5], pb[6], pb[3]]])
    T[:3, :3] = Slerp([0, 1], rs)([w]).as_matrix()[0]
    return T


def gf(T):
    return Gf.Matrix4d(np.asarray(T, float).T.tolist())


def usd_cam(T_cv):
    T = np.array(T_cv, float); T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return T


def ext_matrix(path, table_z=True):
    X = json.load(open(P(path))); q = X["quat_wxyz"]
    T = np.eye(4); T[:3, :3] = Rr.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); T[:3, 3] = X["pos_m"]
    if table_z:
        T[2, 3] -= X.get("table_top_z", 0.0)
    return T


TFL = ext_matrix(CC["front_left_ext"]); X5C = ext_matrix(CC["wrist_ext"], table_z=False)


# ------------------------------------------------------------------------------------------------- geometry helpers
def box_mesh(stage, path, size, center, uv_scale=1.0):
    """axis-aligned box with per-face planar UVs in metres x uv_scale (so MDL textures keep a physical scale)."""
    sx, sy, sz = [s / 2 for s in size]; cx, cy, cz = center
    pts, fc, fi, st = [], [], [], []
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
             ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
    half = np.array([sx, sy, sz])
    for n, u, v in faces:
        n, u, v = map(np.array, (n, u, v))
        hu, hv = abs(u @ half), abs(v @ half); c0 = np.array([cx, cy, cz]) + n * abs(n @ half)
        base = len(pts)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c0 + a * hu * u + b * hv * v; pts.append(p); st.append(((a * hu) * uv_scale, (b * hv) * uv_scale))
        fc.append(4); fi.extend([base, base + 1, base + 2, base + 3])
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.GetFaceVertexCountsAttr().Set(fc); m.GetFaceVertexIndicesAttr().Set(fi); m.GetSubdivisionSchemeAttr().Set("none")
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, s)) for s in st]))
    return m.GetPrim()


def mdl_material(stage, path, url):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(url), "mdl"); sh.SetSourceAssetSubIdentifier(Path(url).stem, "mdl")
    out = mat.CreateSurfaceOutput("mdl"); out.ConnectToSource(sh.ConnectableAPI(), "out")
    mat.CreateVolumeOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out"); mat.CreateDisplacementOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def omnipbr(stage, path, color=None, texture=None, rough=0.6, metal=0.0, spec=0.5):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl"); sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    if color is not None:
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    if texture is not None:
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metal))
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(spec))
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateVolumeOutput("mdl"), mat.CreateDisplacementOutput("mdl")):
        o.ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def label(prim, name):
    """instance segmentation needs a semantic label; old and new schema, whichever this Isaac has"""
    try:
        from pxr import UsdSemantics
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([name]); return
    except Exception:
        pass
    try:
        from pxr import Semantics
        s = Semantics.SemanticsAPI.Apply(prim, "Semantics"); s.CreateSemanticTypeAttr().Set("class"); s.CreateSemanticDataAttr().Set(name)
    except Exception as e:
        print("no semantics schema:", e, flush=True)


# ------------------------------------------------------------------------------------------------- randomization
def choice_w(rng, d):
    k = list(d); w = np.array([d[x] for x in k], float); return k[rng.choice(len(k), p=w / w.sum())]


def U(rng, ab):
    return float(rng.uniform(ab[0], ab[1]))


def kelvin_rgb(k):   # approximate blackbody colour (Tanner Helland), for the plain lights' tint
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    return [min(max(c, 0), 255) / 255 for c in (r, g, b)]


def object_texture(rng, kind, out_png, look=None):
    """texture for the cup UV layout of sim/dr_objects.py: rows 0..0.96 = outer wall (v up), 0.97..1 = inside.
    kind "real_cup" (override only, 2026-11-30): the real 10/14-10/16 paper cup -- white upper wall, a dark brown band over
    the lower band_frac of the wall (front-left 10/16 ep00 frame 0: band ~0.45 of the visible wall, colour from the same
    crop scaled by the white wall's shading, 推論), no print; `look` = s["cup_look"] overrides base / band_frac / band_color."""
    W, H = 512, 512
    img = np.zeros((H, W, 3), np.float32)
    ap = CFG["objects"]["appearance"]
    base = rng.uniform(0.15, 0.95, 3)
    if kind in ("printed_paper", "plain_paper"):
        base = np.array([0.93, 0.91, 0.86]) * rng.uniform(0.9, 1.05) if rng.random() < 0.6 else base
    img[:] = base
    vrow = lambda v: int((1 - v) * (H - 1))   # noqa: E731  (image row 0 = v 1)
    params = {"kind": kind, "base": base.round(3).tolist()}
    if kind == "real_cup":
        lk = {"base": [0.93, 0.91, 0.86], "band_frac": 0.45, "band_color": [0.40, 0.31, 0.08], **(look or {})}
        base = np.array(lk["base"], float); img[:] = base; bh = float(lk["band_frac"]) * 0.96
        img[vrow(bh):vrow(0) + 1] = lk["band_color"]
        params.update(base=base.round(3).tolist(), band_frac=lk["band_frac"], band_color=lk["band_color"])
    elif kind == "printed_paper":   # a dark band at the bottom like the real cup, plus a random print
        bh = U(rng, ap["band_height_frac"]) * 0.96; bc = rng.uniform(0.05, 0.6, 3)
        img[vrow(bh):vrow(0) + 1] = bc; params.update(band_frac=round(bh / 0.96, 3), band_color=bc.round(3).tolist())
        for _ in range(int(rng.integers(3, 12))):   # blobs / logo-ish shapes
            cx, cy, r = rng.uniform(0, W), rng.uniform(vrow(0.9), vrow(bh)), rng.uniform(6, 40)
            cv2.circle(img, (int(cx), int(cy)), int(r), tuple(map(float, rng.uniform(0, 1, 3))), -1)
    elif kind == "patterned":
        c2 = rng.uniform(0, 1, 3); n = int(rng.integers(4, 20)); p = rng.choice(["stripes_h", "stripes_v", "checker", "dots"])
        for i in range(n):
            if p == "stripes_h" and i % 2:
                img[int(i * vrow(0) / n):int((i + 1) * vrow(0) / n)] = c2
            elif p == "stripes_v" and i % 2:
                img[:vrow(0), int(i * W / n):int((i + 1) * W / n)] = c2
            elif p == "checker":
                for j in range(n):
                    if (i + j) % 2:
                        img[int(i * vrow(0) / n):int((i + 1) * vrow(0) / n), int(j * W / n):int((j + 1) * W / n)] = c2
            elif p == "dots":
                for j in range(n):
                    cv2.circle(img, (int((j + 0.5) * W / n), int((i + 0.5) * vrow(0) / n)), max(2, int(W / n / 4)), tuple(map(float, c2)), -1)
        params.update(pattern=str(p), color2=c2.round(3).tolist(), n=n)
    inside = np.array(ap["inside_colors"][int(rng.integers(len(ap["inside_colors"])))]) if kind in ("printed_paper", "plain_paper") else base
    if kind == "real_cup":
        inside = np.array((look or {}).get("inside", [0.93, 0.91, 0.86]))
    img[:vrow(0.965)] = inside; params["inside"] = np.asarray(inside).round(3).tolist()
    img = np.clip(img + rng.normal(0, 0.015, img.shape), 0, 1)   # paper grain / print noise
    cv2.imwrite(str(out_png), (img[..., ::-1] * 255).astype(np.uint8))
    rough, metal = {"printed_paper": (0.85, 0.0), "plain_paper": (0.9, 0.0), "real_cup": (0.85, 0.0), "plastic": (U(rng, [0.15, 0.45]), 0.0),
                    "metal": (U(rng, [0.15, 0.4]), 1.0), "ceramic": (U(rng, [0.05, 0.25]), 0.0), "patterned": (U(rng, [0.3, 0.8]), 0.0)}[kind]
    params.update(roughness=round(rough, 3), metallic=metal)
    return params


# --------------------------------------------------------------------------- PET bottle look (2026-11-13, D033 follow-up)
# The collider is a solid (sim/bottle_mesh.py); the look is the render-only meshes sim/dr_objects.py writes
# (/Mesh = PET below the cap, /Cap) plus a label sleeve made here. Real bottles: label + clear shoulder + opaque cap
# (our 御茶園 590 ml, docs/worklog/2026-11-11_bottle_model.md); fully clear bottles are in the range on purpose
# (EricC430 + Boyu 2026-11-13). Empty only (the real ones are empty: full ones are too heavy to lift). The cap is always
# opaque. 未確認 until rendered on the 4090: whether OmniGlass thin_walled on one closed surface looks like a hollow
# bottle in the Replicator RTX mode -- pet_material "pbr_opacity" is the fallback (see-through, no refraction).
def omniglass(stage, path, color, rough, ior, thin_walled=True):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl"); sh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    sh.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(bool(thin_walled))
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateVolumeOutput("mdl"), mat.CreateDisplacementOutput("mdl")):
        o.ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def label_texture(rng, out_png, plain=None):
    """A random printed label: base colour, 0-2 horizontal bands, logo-ish blobs, text-like bars, print noise.
    plain=[r, g, b] (render tests, override "label_color"): one flat colour, no bands / blobs / bars."""
    W, H = 512, 256
    base = np.array(plain, float) if plain is not None else rng.uniform(0.05, 0.95, 3)
    img = np.zeros((H, W, 3), np.float32); img[:] = base
    if plain is not None:
        cv2.imwrite(str(out_png), (img[..., ::-1] * 255).astype(np.uint8))
        return {"base": base.round(3).tolist(), "bands": 0, "plain": True}
    nb = int(rng.integers(0, 3))
    for _ in range(nb):
        y0, y1 = sorted(rng.integers(0, H, 2)); img[y0:y1 + 1] = rng.uniform(0, 1, 3)
    for _ in range(int(rng.integers(2, 8))):
        cv2.circle(img, (int(rng.uniform(0, W)), int(rng.uniform(0, H))), int(rng.uniform(8, 60)), tuple(map(float, rng.uniform(0, 1, 3))), -1)
    for _ in range(int(rng.integers(3, 15))):
        x, y, w, h = int(rng.uniform(0, W)), int(rng.uniform(0, H)), int(rng.uniform(10, 120)), int(rng.uniform(3, 14))
        img[y:y + h, x:x + w] = 0.05 if rng.random() < 0.6 else 0.95
    img = np.clip(img + rng.normal(0, 0.015, img.shape), 0, 1)
    cv2.imwrite(str(out_png), (img[..., ::-1] * 255).astype(np.uint8))
    return {"base": base.round(3).tolist(), "bands": nb}


def bottle_look(stage, op, rng, p, vdir, force):
    """Materials for the PET part and the cap, and an optional label sleeve under the object prim. `force` = the
    variant's s["bottle"] (override='{"bottle": {"pet_material": "pbr_opacity", "label": false}}' for render tests).
    Returns the parameters for the manifest.

    PET material (2026-11-14, Boyu + EricC430): a fully clear bottle is OmniGlass (refraction; looks like clear PET from
    the front). A labelled bottle is OmniPBR with opacity: in RTX Real-Time 2.0 the inside of a labelled glass bottle seen
    from the wrist camera through the clear shoulder renders black (path tracing lights it; the real bottle is bright inside,
    outputs/bottle_look_test/real_wrist_normalA1.jpg), while pbr_opacity gives a grey inside at the cost of a slightly milky
    PET from the front (outputs/bottle_look_test/diag_pbr_vs_glass_wrist.jpg). Binding happens after the label draw and
    uses no random numbers, so the sampled values are the same as before this rule."""
    from bottle_mesh import label_band
    ba = CFG["objects"]["bottle_appearance"]
    tint = np.array(ba["pet_tints"][int(rng.integers(len(ba["pet_tints"])))]) + rng.normal(0, ba["pet_tint_jitter"], 3)
    tint = np.clip(force.get("pet_tint", tint), 0, 1)
    pr = U(rng, ba["pet_roughness"])
    pet = next(q for q in Usd.PrimRange(op) if q.IsA(UsdGeom.Mesh) and q.GetName() == "Mesh")
    if force.get("pet_fast_refraction_shadow", ba.get("pet_fast_refraction_shadow", False)):
        # without it the PET shadows like an opaque solid (dark foot below the label, black bottle shadow; 2026-11-14)
        pet.CreateAttribute("primvars:enableFastRefractionShadow", Sdf.ValueTypeNames.Bool).Set(True)
    out = {"kind": "bottle", "pet": {"tint": np.round(tint, 3).tolist(), "roughness": round(pr, 3)}}
    cap = next((q for q in Usd.PrimRange(op) if q.IsA(UsdGeom.Mesh) and q.GetName() == "Cap"), None)
    if cap is not None:
        cc = (rng.uniform(0.05, 0.95, 3) if rng.random() < ba["cap_random_prob"]
              else np.array(ba["cap_colors"][int(rng.integers(len(ba["cap_colors"])))]) + rng.normal(0, 0.03, 3))
        cc = np.clip(force.get("cap_color", cc), 0, 1); cr = U(rng, ba["cap_roughness"])
        bind(cap, omnipbr(stage, "/World/Looks/ObjCap", color=cc, rough=cr))
        out["cap"] = {"color": np.round(cc, 3).tolist(), "roughness": round(cr, 3)}
    else:
        print("bottle: no /Cap mesh in the object USD (made before 2026-11-13?): the cap renders with the PET material", flush=True)
    has_label = force.get("label", rng.random() < ba["label_prob"])
    pet_mat = force.get("pet_material", ba["pet_material_labelled"] if has_label else ba["pet_material"])
    if pet_mat == "glass":
        bind(pet, omniglass(stage, "/World/Looks/ObjPET", tint, pr, ba["pet_ior"]))
    else:   # "pbr_opacity": see-through without refraction
        opac = float(force.get("pbr_opacity", ba["pbr_opacity"]))
        m = omnipbr(stage, "/World/Looks/ObjPET", color=tint, rough=pr, spec=0.5)
        sh = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/ObjPET/Shader"))
        sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(opac)
        bind(pet, m); out["pet"]["opacity"] = opac
    out["pet"]["material"] = pet_mat
    if not has_label:
        out["label"] = None   # fully clear bottle
        return out
    zt = p["shoulder_z0"]; za, zb = (f * zt for f in ba["label_zone_frac"])
    h = force.get("label_height_frac", U(rng, ba["label_height_frac"])) * (zb - za)
    # max(): a full-height label makes zb - h a hair below za and uniform() fails (2026-11-13)
    z0 = force["label_z0"] if "label_z0" in force else U(rng, [za, max(za, zb - h)]); z1 = min(z0 + h, zt)
    q, fcq, fiq, uvq = label_band(p, z0, z1)
    lm = UsdGeom.Mesh.Define(stage, op.GetPath().AppendChild("Label"))
    lm.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, x)) for x in q]))
    lm.GetFaceVertexCountsAttr().Set(Vt.IntArray(fcq.tolist())); lm.GetFaceVertexIndicesAttr().Set(Vt.IntArray(fiq.tolist()))
    lm.GetSubdivisionSchemeAttr().Set("none"); lm.GetDoubleSidedAttr().Set(True)
    UsdGeom.PrimvarsAPI(lm).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray([Gf.Vec2f(float(a), float(b)) for a, b in uvq]))
    ltex = vdir / "label_texture.png"; lt_ = label_texture(rng, ltex, force.get("label_color")); lr = U(rng, ba["label_roughness"])
    bind(lm.GetPrim(), omnipbr(stage, "/World/Looks/ObjLabel", texture=ltex, rough=lr))
    out["label"] = dict(lt_, z0_m=round(z0, 4), z1_m=round(z1, 4), roughness=round(lr, 3))
    return out


def sample(rng):
    env, lt, ap, arm = CFG["environment"], CFG["lighting"], CFG["objects"]["appearance"], CFG["arm"]
    s = {"arm_skin": choice_w(rng, arm["skins"]), "object_kind": choice_w(rng, ap["kinds"]), "mode": choice_w(rng, env["modes"])}
    s["hdri"] = env["skies"] + env["hdri"][s["mode"]][int(rng.integers(len(env["hdri"][s["mode"]])))]
    gl = env["ground_materials"][s["mode"]]
    base = np.array(env["ground_plain_colors"][int(rng.integers(len(env["ground_plain_colors"])))])   # earth tones only (2026-11-05)
    s["ground"] = ({"color": np.clip(base + rng.normal(0, env["ground_plain_color_jitter"], 3), 0.05, 0.95).round(3).tolist()}
                   if rng.random() < env["ground_plain_color_prob"][s["mode"]]
                   else {"mdl": env["materials"] + gl[int(rng.integers(len(gl)))]})
    gp = env.get("ground_patterns", {}).get(s["mode"])   # procedural sidewalk / brick / asphalt / tile patterns (2026-11-05)
    if gp and rng.random() < gp["prob"]:
        s["ground"] = {"pattern": choice_w(rng, gp["kinds"])}
    s["dome"] = {"intensity": U(rng, lt["dome_intensity"]), "exposure": U(rng, lt["dome_exposure"]), "temperature": U(rng, lt["color_temperature_K"]),
                 "rotation_deg": U(rng, lt["dome_rotation_deg"])}
    s["lights"] = []
    for _ in range(int(rng.integers(lt["extra_lights"][0], lt["extra_lights"][1] + 1))):
        ang = rng.uniform(0, 2 * math.pi); d = U(rng, lt["sphere_distance_m"])
        tint = np.clip(np.array(kelvin_rgb(U(rng, lt["color_temperature_K"]))) + rng.normal(0, lt["light_color_jitter"], 3), 0.05, 1)
        s["lights"].append({"pos": [0.3 + d * math.cos(ang), d * math.sin(ang), U(rng, lt["sphere_height_m"])], "intensity": U(rng, lt["sphere_intensity"]),
                            "radius": U(rng, lt["sphere_radius_m"]), "color": tint.round(3).tolist()})
    if s["mode"] == "outdoor" and rng.random() < lt["outdoor_sun_prob"]:
        s["sun"] = {"intensity": U(rng, lt["sun_intensity"]), "angle": U(rng, lt["sun_angle_deg"]),
                    "elev_deg": float(rng.uniform(20, 75)), "azim_deg": float(rng.uniform(0, 360))}
    pr = env["props"]; s["props"] = []
    if s["mode"] == "outdoor" and "outdoor" in pr:   # 2026-11-05: campus-style surroundings (vegetation, rocks, planters, bollards, fencing)
        pr = {**pr, **pr["outdoor"]}
    for _ in range(int(rng.integers(pr["count"][0], pr["count"][1] + 1))):
        ax, ay = pr["area_x_m"], pr["area_y_m"]
        for _try in range(50):
            x, y = rng.uniform(*ax), rng.uniform(*ay)
            if math.hypot(x - BASE_XY[0], y - BASE_XY[1]) > pr["keep_out_radius_m"]:
                s["props"].append({"usd": pr["root"] + pr["usd"][int(rng.integers(len(pr["usd"])))], "max_size_m": pr.get("max_size_m", 0.6), "shrink_to_fit": pr.get("shrink_to_fit", False), "xy": [x, y], "yaw_deg": float(rng.uniform(0, 360))}); break
    # 2026-12-03: optional per-axis clip at k sigma (front_left_jitter_clip_sigma); absent = unclipped (old behaviour, same draws)
    jt, jr, jk = CC.get("front_left_jitter_m", 0.0), CC.get("front_left_jitter_rad", 0.0), CC.get("front_left_jitter_clip_sigma")
    t_, r_ = rng.normal(0, jt, 3), rng.normal(0, jr, 3)
    if jk:
        t_, r_ = np.clip(t_, -jk * jt, jk * jt), np.clip(r_, -jk * jr, jk * jr)
    s["front_left_jitter"] = {"t": t_.tolist(), "r": r_.tolist()}
    if CC.get("front_left_pose"):   # 2026-12-07: wide pose randomization replaces the jitter (drawn after it: earlier draws unchanged)
        s["front_left_pose"] = sample_fl_pose(rng, CC["front_left_pose"])
    return s


def _upright(z):
    """camera axes (OpenCV: x right, y down, z forward) for optical axis z with no roll: image down = world down."""
    x = np.cross(np.array([0.0, 0.0, -1.0]), z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


_ARM_FL = {}


def arm_fl_geometry(pc):
    """2026-12-07 (EricC430): the arm for the front-left pose checks, from the links.npz the physics replay used
    (link-frame triangles, dr_collect passes links=<work>/links.npz): points sampled on the link surfaces (area-weighted,
    arm_points_per_link each, fixed seed), placed at every arm_stride-th logged replay pose (for the minimum distance:
    the camera is fixed while the arm moves through the episode) and at the first one (HOME, for occlusion)."""
    if "geo" in _ARM_FL:
        return _ARM_FL["geo"]
    from scipy.spatial import cKDTree
    d = np.load(A["links"]); rng = np.random.default_rng(0); n = int(pc.get("arm_points_per_link", 3000))
    loc = {}
    for k in sorted({f.rsplit("__", 1)[0] for f in d.files}):
        v, f = d[k + "__v"], d[k + "__f"]; tri = v[f]
        ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        i = rng.choice(len(tri), n, p=ar / ar.sum()); r1, r2 = rng.random(n), rng.random(n); sq = np.sqrt(r1)
        pts = (1 - sq)[:, None] * tri[i, 0] + (sq * (1 - r2))[:, None] * tri[i, 1] + (sq * r2)[:, None] * tri[i, 2]
        loc.setdefault(k.split("__")[0], []).append(pts)
    loc = {l: np.concatenate(v) for l, v in loc.items() if l in LINK_NAMES}

    def at(row):
        out = []
        for l, pts in loc.items():
            T = M44(row["link_poses"][LINK_NAMES.index(l)]); out.append(pts @ T[:3, :3].T + T[:3, 3])
        return np.concatenate(out)
    allp = np.concatenate([at(r) for r in ROWS[::int(pc.get("arm_stride", 3))]])
    _ARM_FL["geo"] = {"home": at(ROWS[0]), "tree": cKDTree(allp)}
    return _ARM_FL["geo"]


def _arm_depth(R, c, home, cell=4):
    """min depth of the HOME arm per cell x cell block of the real front-left image (splatted, then a 3x3 min filter)."""
    import cv2 as _cv2
    q = (home - c) @ R; ok = q[:, 2] > 0.02
    ideal = np.c_[I.K[0, 0] * q[ok, 0] / q[ok, 2] + I.K[0, 2], I.K[1, 1] * q[ok, 1] / q[ok, 2] + I.K[1, 2]]
    uv = cd.distort_pixels(np.clip(ideal, -4 * I.width, 5 * I.width), I)
    gw, gh = I.width // cell + 1, I.height // cell + 1; dep = np.full((gh, gw), np.inf, np.float32)
    gi = (uv / cell).astype(int); k = (gi[:, 0] >= 0) & (gi[:, 0] < gw) & (gi[:, 1] >= 0) & (gi[:, 1] < gh)
    np.minimum.at(dep, (gi[k, 1], gi[k, 0]), q[ok, 2][k].astype(np.float32))
    return _cv2.erode(dep, np.ones((3, 3), np.uint8)), cell


def _seg_hits_box(c, p, lo, hi):
    """True where the segments c -> p (rows of p) pass through the axis-aligned box [lo, hi] (slab test)."""
    d = p - c; t0 = np.zeros(len(p)); t1 = np.ones(len(p))
    for k in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (lo[k] - c[k]) / d[:, k]; tb = (hi[k] - c[k]) / d[:, k]
        par = np.abs(d[:, k]) < 1e-12
        out = par & ((c[k] < lo[k]) | (c[k] > hi[k]))
        ta = np.where(par, -np.inf, ta); tb = np.where(par, np.inf, tb)
        t0 = np.maximum(t0, np.minimum(ta, tb)); t1 = np.minimum(t1, np.maximum(ta, tb))
        t0 = np.where(out, 2.0, t0)
    return t0 < t1


def fl_object_visible(R, c, pc, per_point=False):
    """2026-12-07 (EricC430): every listed object placement must have part of the object in the front-left image.
    'Part' = at least min_visible_frac of points sampled on the object (axis + rim, bottom to top) land inside the image
    (real lens, distortion included, margin_px from the border) and are not hidden by the riser under the arm; with
    arm_occludes, the arm at HOME (first replay pose) must not hide all of them (EricC430 2026-12-07: not completely
    hidden by the arm, some part visible). per_point: (fraction, fraction left with the arm) per placement."""
    h, rad = pc["object_height_m"], pc["object_radius_m"]
    zs = np.linspace(0.0, h, 7); a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    off = np.r_[np.zeros((1, 2)), rad * np.c_[np.cos(a), np.sin(a)]]
    m = pc.get("margin_px", 0); need = pc.get("min_visible_frac", 0.0)
    rlo = np.array([BASE_XY[0] - 0.02 - 0.08, BASE_XY[1] - 0.085, 0.0]); rhi = np.array([BASE_XY[0] - 0.02 + 0.08, BASE_XY[1] + 0.085, 0.143])
    fr = []
    arm = arm_fl_geometry(pc) if pc.get("arm_occludes") else None
    if arm is not None:
        adep, cell = _arm_depth(R, c, arm["home"])
    for x, y in pc["object_points_xy_m"]:
        pts = np.array([[x + dx, y + dy, z] for dx, dy in off for z in zs])
        q = (pts - c) @ R
        ok = q[:, 2] > 0.02
        ideal = np.c_[I.K[0, 0] * q[:, 0] / np.where(ok, q[:, 2], 1) + I.K[0, 2], I.K[1, 1] * q[:, 1] / np.where(ok, q[:, 2], 1) + I.K[1, 2]]
        ideal = np.clip(ideal, -4 * I.width, 5 * I.width)
        uv = cd.distort_pixels(ideal, I)
        ok &= (uv[:, 0] >= m) & (uv[:, 0] < I.width - m) & (uv[:, 1] >= m) & (uv[:, 1] < I.height - m)
        ok &= ~_seg_hits_box(c, pts, rlo, rhi)
        f = ok.mean()
        if arm is not None:   # 2026-12-07 EricC430: the HOME arm may hide part of it, not all of it (1 cm depth tolerance)
            gi = np.clip((uv / cell).astype(int), 0, [adep.shape[1] - 1, adep.shape[0] - 1])
            fa = (ok & ~(adep[gi[:, 1], gi[:, 0]] < q[:, 2] - 0.01)).mean()
        else:
            fa = f
        fr.append((f, fa))
        if not per_point and (f <= 0 or f < need or fa <= 0):
            return False
    return fr if per_point else True


def _inside(poly, p):
    d = np.roll(poly, -1, 0) - poly; w = p - poly
    cr = d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]
    return bool((cr >= 0).all() or (cr <= 0).all())


def _min_dist_objects(c, pc):
    """distance (m) from the camera centre to the nearest object surface (upright cylinder) over the placements."""
    pts = np.array(pc["object_points_xy_m"])
    dxy = np.maximum(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - pc["object_radius_m"], 0.0)
    dz = max(0.0, c[2] - pc["object_height_m"], -c[2])
    return float(np.sqrt(dxy ** 2 + dz ** 2).min())


def sample_fl_pose(rng, pc):
    """2026-12-07 (EricC430): the cart mount may sit 15-20 cm off the calibrated pose in any direction and look any
    way that still sees the grasp workspace. Position = calibrated + uniform box (translate_lo/hi_m); optical axis =
    uniform on the cap of half-angle cone_half_angle_deg around the direction to the workspace centre; roll = the
    calibrated camera's roll + uniform +-roll_deg. Rejected (redrawn) when the camera is below min_z_m, inside the arm's
    workspace in plan view (keep_out_hull_xy_m, any height), or when some object placement has no part in the image."""
    T0 = TFL; c0 = T0[:3, 3]; R0 = T0[:3, :3]
    U0 = _upright(R0[:, 2]); roll0 = math.atan2(float(R0[:, 0] @ U0[:, 1]), float(R0[:, 0] @ U0[:, 0]))
    pts = np.array(pc["object_points_xy_m"]); ctr = np.r_[pts.mean(0), pc["object_height_m"] / 2]
    hull = np.array(pc["keep_out_hull_xy_m"]); lo, hi = np.array(pc["translate_lo_m"]), np.array(pc["translate_hi_m"])
    ca = math.cos(math.radians(pc["cone_half_angle_deg"]))
    for k in range(int(pc.get("max_tries", 5000))):
        c = c0 + rng.uniform(lo, hi)
        d0 = ctr - c; d0 /= np.linalg.norm(d0)
        cz = rng.uniform(ca, 1.0); ph = rng.uniform(0, 2 * np.pi); sz = math.sqrt(1 - cz * cz)
        B = _upright(d0)
        z = B[:, 2] * cz + sz * (B[:, 0] * math.cos(ph) + B[:, 1] * math.sin(ph))
        roll = roll0 + math.radians(rng.uniform(-pc["roll_deg"], pc["roll_deg"]))
        U = _upright(z); R = U @ np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
        pitch = math.degrees(math.asin(float(-R[2, 2])))   # optical axis below the horizon (deg); 2026-12-07: limit looking at the ceiling / floor
        if not (pc.get("pitch_down_deg", [-90, 90])[0] <= pitch <= pc.get("pitch_down_deg", [-90, 90])[1]):
            continue
        if c[2] < pc["min_z_m"] or _inside(hull, c[:2]):
            continue
        if pc.get("min_dist_object_m") and _min_dist_objects(c, pc) < pc["min_dist_object_m"]:
            continue
        if pc.get("min_dist_arm_m") and arm_fl_geometry(pc)["tree"].query(c)[0] < pc["min_dist_arm_m"]:
            continue
        if not fl_object_visible(R, c, pc):
            continue
        return {"pos": c.round(5).tolist(), "R": R.round(6).tolist(), "tries": k + 1, "delta_m": (c - c0).round(4).tolist(),
                "tilt_from_calibrated_deg": round(math.degrees(math.acos(float(np.clip(R[:, 2] @ R0[:, 2], -1, 1)))), 2),
                "roll_rel_deg": round(math.degrees(roll - roll0), 2), "pitch_down_deg": round(pitch, 2),
                "min_dist_object_m": round(_min_dist_objects(c, pc), 4),
                **({"min_dist_arm_m": round(float(arm_fl_geometry(pc)["tree"].query(c)[0]), 4)} if pc.get("min_dist_arm_m") else {})}
    raise RuntimeError(f"front_left_pose: nothing accepted in {pc.get('max_tries', 5000)} draws")


# ------------------------------------------------------------------------------------------------- scene
BASE_XY = [float(v) for v in ROWS[0]["link_poses"][LINK_NAMES.index("link0")][:2]]
GROUND_Z = 0.0   # the cup's plane = the old table top


def _yaw_box(stage, path, size, center, yaw_rad, color, rough=0.85, uv_scale=1.0):
    """box of `size` (along, across, height) centred at `center`, turned by yaw about z; plain colour (None: bound later)"""
    prim = box_mesh(stage, path, size, (0.0, 0.0, 0.0), uv_scale=uv_scale)
    T = np.eye(4); c_, s_ = math.cos(yaw_rad), math.sin(yaw_rad); T[:2, :2] = [[c_, -s_], [s_, c_]]; T[:3, 3] = center
    UsdGeom.Xformable(prim).AddTransformOp().Set(gf(T))
    if color is not None:
        bind(prim, omnipbr(stage, f"/World/Looks/{path.rsplit('/', 1)[-1]}", color=color, rough=rough))
    return prim


def build_room(stage, R, uv_scale=1.0):
    """S10 room (override "room", 2026-12-01, EricC430 wanted the table, both walls and the curtain where they are in the
    real 10/16 room; geometry from scripts/s10_room_from_lines.py, all in the table frame, metres). Returns the table-top
    prim, created at /World/Floor so the ground material and the auto-exposure swap below work unchanged.
      back_wall   {"point": [x, y], "normal": [nx, ny] into the room}     side_wall  {"corner": [x, y]} (square to the back wall)
      table       {"back_right": [x, y]} (table corner at the back wall; the table runs from it along the back wall away
                  from the side wall and into the room), "table_size": [along, depth] (default 3 x 3), "floor_z" (table height below 0)
      curtain     {"from_along": a0, "to_along": a1 (metres along the back wall from back_wall.point, positive = away from the
                  side wall), "bottom_z", "top_z", "offset_m" off the wall, "pleat_m", "pleat_depth_m", "color"}
      colors      "wall_color", "side_wall_color", "floor_color"
    """
    nb = np.r_[np.asarray(R["back_wall"]["normal"], float), 0.0]; nb /= np.linalg.norm(nb)
    pb = np.r_[np.asarray(R["back_wall"]["point"], float), 0.0]
    corner = np.r_[np.asarray(R["side_wall"]["corner"], float), 0.0]
    away = np.array([-nb[1], nb[0], 0.0])                     # along the back wall
    if (pb - corner) @ away < 0:   # "away" points from the side wall towards the rest of the back wall
        away = -away
    corner = pb + ((corner - pb) @ away) * away                # snap the corner onto the back-wall line
    yaw = math.atan2(away[1], away[0]); H = float(R.get("wall_height", 2.5)); fz = float(R.get("floor_z", -0.75))
    tc = np.r_[np.asarray(R["table"]["back_right"], float), 0.0]; tc = pb + ((tc - pb) @ away) * away
    ta, td = R.get("table_size", [3.0, 3.0])
    table = _yaw_box(stage, "/World/Floor", (ta, td, 0.03), tc + away * ta / 2 + nb * td / 2 + [0, 0, GROUND_Z - 0.015], yaw, None, uv_scale=uv_scale)
    _yaw_box(stage, "/World/RoomFloor", (6.0, 6.0, 0.02), corner + away * 3.0 + nb * 3.0 + [0, 0, fz - 0.01], yaw, R.get("floor_color", [0.35, 0.33, 0.3]))
    _yaw_box(stage, "/World/BackWall", (6.0, 0.05, H - fz), corner + away * 3.0 - nb * 0.025 + [0, 0, (H + fz) / 2], yaw, R.get("wall_color", [0.33, 0.39, 0.41]), 0.95)
    _yaw_box(stage, "/World/SideWall", (0.05, 4.0, H - fz), corner - away * 0.025 + nb * 2.0 + [0, 0, (H + fz) / 2], yaw, R.get("side_wall_color", R.get("wall_color", [0.33, 0.39, 0.41])), 0.95)
    C = R.get("curtain")
    if C:   # pleated sheet: depth off the wall = offset + pleat_depth * (1 + sin) / 2 along the wall
        a0, a1 = float(C["from_along"]), float(C["to_along"]); z0, z1 = float(C["bottom_z"]), float(C["top_z"])
        nx = max(8, int(abs(a1 - a0) / 0.005)); lam = float(C.get("pleat_m", 0.1)); dep = float(C.get("pleat_depth_m", 0.03)); off = float(C.get("offset_m", 0.03))
        pts, fi, fc = [], [], []
        for i in range(nx + 1):
            a_ = a0 + (a1 - a0) * i / nx; dd = off + dep * (1 + math.sin(2 * math.pi * (a_ - a0) / lam)) / 2
            base = pb + a_ * away + nb * dd
            pts += [base + [0, 0, z0], base + [0, 0, z1]]
        for i in range(nx):
            fc.append(4); fi += [2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1]
        m = UsdGeom.Mesh.Define(stage, "/World/Curtain")
        m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p_)) for p_ in pts])); m.GetFaceVertexCountsAttr().Set(fc); m.GetFaceVertexIndicesAttr().Set(fi)
        m.GetSubdivisionSchemeAttr().Set("none"); m.GetDoubleSidedAttr().Set(True)
        bind(m.GetPrim(), omnipbr(stage, "/World/Looks/Curtain", color=C.get("color", [0.2, 0.27, 0.28]), rough=0.95))
    return table


def build(stage, s, vdir):
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World"); env = CFG["environment"]
    # robot: same asset as the replay, physics off, links posed from the log
    rp = stage.DefinePrim("/World/Robot", "Xform"); rp.GetReferences().AddReference(str(REPLAY_ASSET))
    for _ in range(4):
        inst = [p for p in Usd.PrimRange(rp) if p.IsInstanceable()]
        for p in inst:
            p.SetInstanceable(False)
        if not inst:
            break
    links, meshes = {}, 0
    for p in list(Usd.PrimRange(rp)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
        if p.GetName() == "visuals" and p.GetParent().GetName() in ("end_effector_link", "world"):
            UsdGeom.Imageable(p).MakeInvisible()
        if p.GetName() in LINK_NAMES and p.GetParent() == rp:
            xf = UsdGeom.Xformable(p); xf.ClearXformOpOrder(); links[p.GetName()] = xf.AddTransformOp()
    if s["arm_skin"] == "black":
        blk = UsdShade.Material.Define(stage, "/World/Looks/ArmBlack")
        blk.GetPrim().GetReferences().AddReference(str(P(CFG["arm"]["black_material"])), "/omx_f/Looks/Black_Matte")
        for p in Usd.PrimRange(rp):
            if p.IsA(UsdGeom.Mesh) and "collisions" not in str(p.GetPath()):
                bind(p, blk); meshes += 1
    if A.get("dbg_arm_hide", "0") == "1":   # debug only (2026-11-21): hide every arm mesh (it also stops casting shadows) to see whether the arm / lens barrel is what darkens a close-up surface
        for p in Usd.PrimRange(rp):
            if p.IsA(UsdGeom.Mesh):
                UsdGeom.Imageable(p).MakeInvisible()
    missing = [n for n in LINK_NAMES if n not in links]
    assert not missing, f"links not found under the robot prim: {missing}"
    # wrist camera: child of link5 (rides on the logged link5 pose)
    l5 = rp.GetPath().AppendChild("link5")
    wm = UsdGeom.Xform.Define(stage, l5.AppendChild("CamWristMount")); wm.AddTransformOp().Set(gf(usd_cam(X5C)))
    camw = UsdGeom.Camera.Define(stage, wm.GetPath().AppendChild("CamWrist"))
    if A.get("dbg_lens", "0") == "1":   # debug only: a red ball on the wrist lens and a thin red rod along its optical axis (cv +z = usd -z here)
        dm = omnipbr(stage, "/World/Looks/DbgLens", color=[1.0, 0.0, 0.0], rough=0.5)
        ball = UsdGeom.Sphere.Define(stage, wm.GetPath().AppendChild("DbgBall")); ball.GetRadiusAttr().Set(0.0025); bind(ball.GetPrim(), dm)
        rod = UsdGeom.Cylinder.Define(stage, wm.GetPath().AppendChild("DbgRod")); rod.GetRadiusAttr().Set(0.0007); rod.GetHeightAttr().Set(0.08)
        rod.GetAxisAttr().Set("Z"); rod.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.04)); bind(rod.GetPrim(), dm)
    # object
    op = stage.DefinePrim("/World/Obj", "Xform"); op.GetReferences().AddReference(str(P(A["object"])))
    for p in Usd.PrimRange(op):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    oxf = UsdGeom.Xformable(op); oxf.ClearXformOpOrder(); oop = oxf.AddTransformOp()
    obj_mesh = next(p for p in Usd.PrimRange(op) if p.IsA(UsdGeom.Mesh) and p.GetName() == "Mesh")
    if OBJ.get("shape") != "bottle" and any(p.GetName() == "Cap" for p in Usd.PrimRange(op)):
        # a bottle USD (it has a Cap) but its objects.json entry was not found: do not render it with the cup look
        raise RuntimeError(f"{A['object']} has a Cap mesh but objects.json next to it has no bottle entry '{A.get('object_id')}'")
    if OBJ.get("shape") == "bottle":   # 2026-11-13: PET (clear or tinted) + opaque cap + optional label, not the cup textures
        s["object_kind"] = "bottle"
        s["object_appearance"] = bottle_look(stage, op, np.random.default_rng(s["_seed"] + 1), OBJ, vdir, s.get("bottle", {}))
    else:
        tex = vdir / "object_texture.png"
        s["object_appearance"] = object_texture(np.random.default_rng(s["_seed"] + 1), s["object_kind"], tex, s.get("cup_look"))
        oa = s["object_appearance"]
        bind(obj_mesh, omnipbr(stage, "/World/Looks/Obj", texture=tex, rough=oa["roughness"], metal=oa["metallic"]))
    label(op, "object")
    label(rp, "arm")   # 2026-11-10: arm pixels for the S10 overlay score (save_masks=1)
    # the robot's riser on the ground (no table: the ground is at the old table top)
    cx, cy = env["scene_center_xy_m"]
    riser = box_mesh(stage, "/World/Riser", (0.16, 0.17, 0.144), (BASE_XY[0] - 0.02, BASE_XY[1], 0.072 - 0.001))
    bind(riser, omnipbr(stage, "/World/Looks/Riser", color=s.get("riser_color", [0.25, 0.25, 0.27]), rough=0.6))   # riser_color: override (2026-11-30)
    # override "boxes" (2026-12-09, 12/09 floor scene: the cart body and its white rope seen by the wrist camera at HOME):
    # plain coloured boxes [{"size": [x, y, z], "center": [x, y, z] (metres, relative to the riser's top centre), "color": rgb, "rough"}]
    rtop = np.array([BASE_XY[0] - 0.02, BASE_XY[1], 0.144 - 0.001])
    for i, b in enumerate(s.get("boxes", [])):
        bx = box_mesh(stage, f"/World/Box{i}", tuple(map(float, b["size"])), tuple(rtop + np.asarray(b["center"], float)))
        bind(bx, omnipbr(stage, f"/World/Looks/Box{i}", color=b["color"], rough=float(b.get("rough", 0.8))))
    # the bin, exactly where the physics replay had it (its log), on its stand; outside colour random, inside = a liner
    # colour (the real one has a green bag, seen by the wrist camera at release)
    if LOG.get("bin"):
        from shell_mesh import define_bin
        b = LOG["bin"]; brng = np.random.default_rng(s["_seed"] + 2)
        bi = define_bin(stage, "/World/Bin", b["center_xyz"], b["base_dia"], b["top_dia"], b["height"], b["wall"], b["floor"])
        for q in ("/World/Bin/Mesh", "/World/Bin_Stand"):
            UsdPhysics.CollisionAPI(stage.GetPrimAtPath(q)).CreateCollisionEnabledAttr(False)   # render only
        lc = CFG.get("bin", {}).get("liner_colors", [[0.25, 0.6, 0.35]])
        outer = brng.uniform(0.15, 0.95, 3); liner = np.array(lc[int(brng.integers(len(lc)))]) + brng.normal(0, 0.04, 3)
        if s.get("bin_colors"):   # override (2026-11-30, S10 fixed real-like scene): {"outer": rgb, "liner": rgb}
            outer = np.array(s["bin_colors"]["outer"], float); liner = np.array(s["bin_colors"]["liner"], float)
        btex = vdir / "bin_texture.png"; bimg = np.zeros((64, 64, 3)); bimg[:] = outer; bimg[:int(64 * (1 - 0.965))] = np.clip(liner, 0, 1)
        cv2.imwrite(str(btex), (bimg[..., ::-1] * 255).astype(np.uint8))
        bind(stage.GetPrimAtPath("/World/Bin/Mesh"), omnipbr(stage, "/World/Looks/Bin", texture=btex, rough=float(brng.uniform(0.3, 0.8))))
        bind(stage.GetPrimAtPath("/World/Bin_Stand"), omnipbr(stage, "/World/Looks/BinStand", color=[0.25, 0.25, 0.27], rough=0.6))
        s["bin_appearance"] = {"outer": outer.round(3).tolist(), "liner": np.clip(liner, 0, 1).round(3).tolist()}
    # no walls, no ceiling (EricC 2026-11-05): the ground plane only, under a dome light (sky / studio HDRI)
    g = s["ground"]
    if "pattern" in g:   # a seamless procedural tile (sim/dr_ground.py); UVs in metres x 1/tile_m so the pattern keeps its real size
        g.update(DG.write(np.random.default_rng(s["_seed"] + 3), g["pattern"], vdir / "ground_texture.png"))
    if s.get("room"):   # S10 real-like room (2026-12-01): /World/Floor becomes the real table top, plus walls, curtain, lower floor
        floor = build_room(stage, s["room"], uv_scale=1.0 / g["tile_m"] if "texture" in g else 1.0)
    else:
        floor = box_mesh(stage, "/World/Floor", (30.0, 30.0, 0.02), (cx, cy, GROUND_Z - 0.01), uv_scale=1.0 / g["tile_m"] if "pattern" in g else 1.0)
    bind(floor, omnipbr(stage, "/World/Looks/Ground", texture=P(g["texture"]), rough=g.get("roughness", 0.6), spec=0.3) if "texture" in g   # an image file, repeats every tile_m (2026-12-01, S10 real table wood: scripts/s10_table_texture.py)
         else omnipbr(stage, "/World/Looks/Ground", texture=vdir / "ground_texture.png", rough=g["roughness"], spec=0.3) if "pattern" in g
         else omnipbr(stage, "/World/Looks/Ground", color=g["color"], rough=0.7) if "color" in g else mdl_material(stage, "/World/Looks/Ground", g["mdl"]))
    # lights
    dl = UsdLux.DomeLight.Define(stage, "/World/Dome"); d = s["dome"]
    dl.CreateTextureFileAttr(Sdf.AssetPath(s["hdri"])); dl.CreateTextureFormatAttr("latlong")
    dl.CreateIntensityAttr(d["intensity"]); dl.CreateExposureAttr(d["exposure"])
    dl.CreateEnableColorTemperatureAttr(True); dl.CreateColorTemperatureAttr(d["temperature"])
    dl.AddRotateZOp().Set(d["rotation_deg"])
    for i, L in enumerate(s["lights"]):
        sl = UsdLux.SphereLight.Define(stage, f"/World/Lights/Sphere{i}")
        sl.CreateIntensityAttr(L["intensity"]); sl.CreateRadiusAttr(L["radius"]); sl.CreateColorAttr(Gf.Vec3f(*L["color"]))
        sl.AddTranslateOp().Set(Gf.Vec3d(*L["pos"]))
    if s.get("sun"):
        sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun"); sun.CreateIntensityAttr(s["sun"]["intensity"]); sun.CreateAngleAttr(s["sun"]["angle"])
        sun.AddRotateZOp().Set(s["sun"]["azim_deg"]); sun.AddRotateXOp().Set(90 - s["sun"]["elev_deg"])
    # props on the ground, outside the arm's reach
    for i, pr in enumerate(s["props"]):
        pp = stage.DefinePrim(f"/World/Props/P{i}", "Xform"); pp.GetReferences().AddReference(pr["usd"])
        for q in Usd.PrimRange(pp):
            if q.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr(False)
            if q.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
        # a reference does not convert units or up axis: read them from the asset itself (2026-10-31: SM_Mug_* came in
        # 100x too big and swallowed the camera -> an all-black variant)
        ps = Usd.Stage.Open(pr["usd"]); sc = float(UsdGeom.GetStageMetersPerUnit(ps)); yup = UsdGeom.GetStageUpAxis(ps) == UsdGeom.Tokens.y
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(ps.GetDefaultPrim() or ps.GetPseudoRoot()).ComputeAlignedRange()
        size = np.array(bb.GetSize()) * sc; zmin = float((bb.GetMin()[1] if yup else bb.GetMin()[2]) * sc)
        pr.update(scale=sc, y_up=bool(yup), size_m=size.round(3).tolist())
        if np.isfinite(size).all() and size.max() > pr["max_size_m"] and pr.get("shrink_to_fit"):
            # outdoor vegetation comes at full size (a shrub 3.5 m across): scale it down to the limit, as a smaller plant
            k = pr["max_size_m"] / float(size.max()); sc *= k; zmin *= k; pr["fit_scale"] = round(k, 3)
        elif not np.isfinite(size).all() or size.max() > pr["max_size_m"]:
            pp.SetActive(False); pr["dropped"] = "size"; print("prop dropped (size)", pr, flush=True); continue
        # one matrix op: the referenced asset may author its own xformOps of another precision (a float scale op on a
        # double3 one raised an error, 2026-11-05), which ClearXformOpOrder does not remove
        S = Gf.Matrix4d(1.0); S.SetScale(Gf.Vec3d(sc, sc, sc))
        Rz = Gf.Matrix4d(1.0); Rz.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), pr["yaw_deg"]))
        Rx = Gf.Matrix4d(1.0); Rx.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0 if yup else 0.0))
        Tr = Gf.Matrix4d(1.0); Tr.SetTranslate(Gf.Vec3d(pr["xy"][0], pr["xy"][1], GROUND_Z - zmin))
        xf = UsdGeom.Xformable(pp); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(S * Rx * Rz * Tr)
    # front-left camera (calibrated, optional jitter)
    T = TFL.copy(); j = s["front_left_jitter"]
    if s.get("front_left_pose"):   # 2026-12-07 wide pose randomization (sample_fl_pose); the jitter is then not applied
        T[:3, :3] = np.array(s["front_left_pose"]["R"]); T[:3, 3] = s["front_left_pose"]["pos"]
    else:
        T[:3, 3] += np.array(j["t"]); T[:3, :3] = Rr.from_rotvec(j["r"]).as_matrix() @ T[:3, :3]
    camf = UsdGeom.Camera.Define(stage, "/World/CamFL"); camf.AddTransformOp().Set(gf(usd_cam(T)))
    for c, K, rw, rh, near in ((camf, I.K, RW, RH, 0.01), (camw, Iw.K, RWw, RHw, float(CC.get("wrist_near_m", 0.0002)))):
        c.GetFocalLengthAttr().Set(K[0, 0] * AP / rw); c.GetHorizontalApertureAttr().Set(AP)
        c.GetVerticalApertureAttr().Set(AP * rh / rw * K[0, 0] / K[1, 1]); c.GetClippingRangeAttr().Set(Gf.Vec2f(near, 60.0))
    return links, oop, str(camf.GetPath()), str(camw.GetPath()), meshes


def depth_mm(a_dep, mx, my):
    """Annotator -> uint16 millimetres in the real-lens image. Non-finite (no surface / sky) and out-of-range -> 0."""
    d = np.asarray(a_dep.get_data(), dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    d = np.where(np.isfinite(d) & (d > 0) & (d < 65.0), d, 0.0).astype(np.float32)
    d = cv2.remap(np.ascontiguousarray(d), mx, my, cv2.INTER_NEAREST)   # NEAREST: no blended depth across an edge
    return np.clip(np.rint(d * 1000.0), 0, 65535).astype(np.uint16)


# ------------------------------------------------------------------------------------------------- serve (S10 closed loop)
def serve_loop(links, oop, ann, vdir, s):
    import io, socket, struct

    def rx(conn, n):
        b_ = bytearray()
        while len(b_) < n:
            c_ = conn.recv(n - len(b_))
            if not c_:
                return None
            b_ += c_
        return bytes(b_)

    json.dump({"serve": True, "dr": {"params": {k: val for k, val in s.items() if not k.startswith("_")}, "seed": s["_seed"]},
               "init_log": A["log"], "object_usd": A["object"]}, open(vdir / "manifest.json", "w"))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", SERVE)); srv.listen(1)
    print(f"RENDER READY 127.0.0.1:{SERVE}", flush=True)
    conn, _ = srv.accept(); conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    n_req = 0
    while True:
        h = rx(conn, 4)
        if h is None:
            break
        m = dict(np.load(io.BytesIO(rx(conn, struct.unpack(">I", h)[0])), allow_pickle=False))
        lp = m["link_poses"]
        for n_, op_ in links.items():
            op_.Set(gf(M44(lp[LINK_NAMES.index(n_)])))
        oop.Set(gf(M44(m["cup_pose"])))
        rep.orchestrator.step(rt_subframes=int(RC["first_subframes"] if n_req == 0 else RC["subframes"]), **REP_STEP)
        out = {}
        for nm, (mx, my, key) in (("fl", (MX, MY, "front-left")), ("w", (MXw, MYw, "wrist"))):
            out[key] = cv2.remap(np.ascontiguousarray(np.asarray(ann[nm][0].get_data())[..., :3]), mx, my, cv2.INTER_LINEAR)
            if SAVE_DEPTH:
                out[key + "_depth_mm"] = depth_mm(ann_d[nm], mx, my)
        bio = io.BytesIO(); np.savez(bio, **out); d_ = bio.getvalue()
        conn.sendall(struct.pack(">I", len(d_)) + d_); n_req += 1
    print(f"RENDER client gone after {n_req} frames", flush=True)
    conn.close(); srv.close()


# ------------------------------------------------------------------------------------------------- main loop
OUT = Path(A["out"]); OUT.mkdir(parents=True, exist_ok=True)
ep_name = Path(A["ep"]).name; oid = A["object_id"]
ctx = omni.usd.get_context()
for v in [int(x) for x in A["variants"].split(",")]:
    seed = int(hashlib.sha256(f"{CFG['seed']}|{oid}|{E['dataset']}|{E['episode']}|{v}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    vdir = OUT / f"{oid}_{ep_name}_v{v}"
    if (vdir / "manifest.json").exists() and not SERVE:   # done in an earlier (timed-out and retried) run; serve always rebuilds
        print("VARIANT EXISTS", vdir, flush=True); continue
    (vdir / "front-left").mkdir(parents=True, exist_ok=True); (vdir / "wrist").mkdir(exist_ok=True)
    s = sample(rng); s["_seed"] = seed
    if "override" in A:   # tests: force some sampled values, e.g. override='{"wall": {"color": [0.8, 0.8, 0.8]}}'
        s.update(json.loads(A["override"])); s["override"] = json.loads(A["override"])
    if "override_file" in A:   # a named fixed scene, e.g. sim/dr_scene_s10_real_like.json (keys starting with _ are notes)
        ov = {k_: v_ for k_, v_ in json.load(open(P(A["override_file"]))).items() if not k_.startswith("_")}
        s.update(ov); s["override"] = ov; s["override_file"] = A["override_file"]
    if "overrides" in A:   # catalog runs: a JSON list, one dict per variant index
        ov = json.load(open(A["overrides"]))[v]; s.update(ov); s.setdefault("override", {}).update(ov)
    print("VARIANT START", vdir.name, json.dumps({k: val for k, val in s.items() if not k.startswith("_")}), flush=True)
    ctx.new_stage(); stage = ctx.get_stage()
    links, oop, pfl, pw, nmesh = build(stage, s, vdir)
    print("VARIANT BUILT", vdir.name, flush=True)
    app.update()
    rp_fl = rep.create.render_product(pfl, (RW, RH)); rp_w = rep.create.render_product(pw, (RWw, RHw))
    print("RENDERMODE", carb.settings.get_settings().get("/rtx/rendermode"), carb.settings.get_settings().get("/rtx/pathtracing/totalSpp"), "rt2", carb.settings.get_settings().get("/persistent/rtx/modes/rt2/enabled"), "rtptBounces", carb.settings.get_settings().get("/rtx/rtpt/maxSpecularAndTransmissionBounces"), flush=True)
    ann = {}; ann_d = {}
    for nm, rpd in (("fl", rp_fl), ("w", rp_w)):
        a_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); a_rgb.attach([rpd])
        a_seg = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast", init_params={"colorize": False}); a_seg.attach([rpd])
        ann[nm] = (a_rgb, a_seg)
        if SAVE_DEPTH:
            a_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a_dep.attach([rpd]); ann_d[nm] = a_dep
    # auto exposure: scale every light so that the front-left frame-0 mean grey lands on a sampled target
    tgt = U(rng, RC.get("brightness_target", [85, 175])); gain = 1.0
    if s.get("exposure_target"):   # override (2026-11-30): a fixed front-left frame-0 mean grey; the draw above still happens, so other variants are unchanged
        tgt = float(s["exposure_target"])
    lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI) or p.IsA(UsdLux.BoundableLightBase) or p.IsA(UsdLux.NonboundableLightBase)]
    base_int = {str(p.GetPath()): p.GetAttribute("inputs:intensity").Get() for p in lights}
    for n_, op in links.items():
        op.Set(gf(pose_at(FRAMES[0] - LAG, "link_poses", LINK_NAMES.index(n_))))
    oop.Set(gf(pose_at(FRAMES[0] - LAG, "cup_pose")))
    # 2026-11-05: the exposure is set on a NEUTRAL mid-grey ground, then the real ground goes back on. Measured on the real
    # ground, the auto exposure pulled the whole frame to one mean, so dark asphalt came out light grey-blue.
    floor_prim = stage.GetPrimAtPath("/World/Floor"); real_ground = UsdShade.MaterialBindingAPI(floor_prim).GetDirectBinding().GetMaterial()
    bind(floor_prim, omnipbr(stage, "/World/Looks/NeutralGround", color=[0.35, 0.35, 0.35], rough=0.8))
    for it in range(int(RC.get("brightness_iters", 4))):
        rep.orchestrator.step(rt_subframes=int(RC["first_subframes"]), **REP_STEP)
        g = cv2.cvtColor(cv2.remap(np.asarray(ann["fl"][0].get_data())[..., :3], MX, MY, cv2.INTER_LINEAR), cv2.COLOR_RGB2GRAY)
        m = float(g.mean())
        if m < 1.0 or abs(m - tgt) < 8:
            break
        gain *= float(np.clip((tgt / m) ** 2.2, 0.05, 20.0))   # sRGB: brightness ~ light^(1/2.2)
        for p in lights:
            if base_int[str(p.GetPath())] is not None:
                p.GetAttribute("inputs:intensity").Set(float(base_int[str(p.GetPath())] * gain))
    bind(floor_prim, real_ground); app.update()
    s["exposure"] = {"target_mean": round(tgt, 1), "light_gain": round(gain, 4), "frame0_mean_before_last_step": round(m, 1), "iterations": it + 1}
    frames_out = []; vis = {"fl": [], "w": []}; rejected = None
    zmin = min(POSE[f]["cup_pose"][2] for f in FRAMES if f in POSE)
    if zmin < -0.01:
        rejected = f"object below the ground in the replay (min z {zmin:.3f} m: replay from the old finite physics table, or a physics fault)"
    if SERVE:
        serve_loop(links, oop, ann, vdir, s)
        break
    for idx, f in enumerate([] if rejected else FRAMES):
        t = f - LAG
        for n, op in links.items():
            op.Set(gf(pose_at(t, "link_poses", LINK_NAMES.index(n))))
        oop.Set(gf(pose_at(t, "cup_pose")))
        if A.get("dbg_fl_dist_m"):   # debug only: put the "front-left" camera beside the wrist lens (dist m, sideways + 3 cm up) looking at it
            Tl = pose_at(t, "link_poses", LINK_NAMES.index("link5")) @ X5C
            lens = Tl[:3, 3]; ofw = Tl[:3, 2]; up = np.array([0.0, 0.0, 1.0])
            side = np.cross(ofw, up); side /= np.linalg.norm(side)
            if A.get("dbg_side", "1") == "-1":
                side = -side
            eye = lens + side * float(A["dbg_fl_dist_m"]) + up * 0.03
            zc = (lens - eye) / np.linalg.norm(lens - eye); xc = np.cross(zc, up); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
            Td = np.eye(4); Td[:3, 0], Td[:3, 1], Td[:3, 2], Td[:3, 3] = xc, yc, zc, eye
            UsdGeom.Xformable(stage.GetPrimAtPath(pfl)).GetOrderedXformOps()[0].Set(gf(usd_cam(Td)))
        rep.orchestrator.step(rt_subframes=int(RC["first_subframes"] if idx == 0 else RC["subframes"]), **REP_STEP)
        rec = {"frame_index": f, "action": E["action"][f], "observation_state": E["state"][f]}
        for nm, (mx, my, key) in (("fl", (MX, MY, "front-left")), ("w", (MXw, MYw, "wrist"))):
            a_rgb, a_seg = ann[nm]
            im = np.asarray(a_rgb.get_data())[..., :3]
            im = cv2.remap(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), mx, my, cv2.INTER_LINEAR)
            if idx == 0 and im.mean() < 2.0:   # an all-black frame (2026-10-31: a prop's material blanked the whole image)
                rejected = f"black {key} frame (mean {im.mean():.2f})"
            fn = f"{key}/frame_{f:05d}.jpg"; cv2.imwrite(str(vdir / fn), im, [cv2.IMWRITE_JPEG_QUALITY, int(RC["jpeg_quality"])])
            rec[f"image_{key}"] = fn
            if SAVE_DEPTH:
                (vdir / f"{key}_depth").mkdir(exist_ok=True)
                dfn = f"{key}_depth/frame_{f:05d}.png"
                cv2.imwrite(str(vdir / dfn), depth_mm(ann_d[nm], mx, my)); rec[f"depth_{key}"] = dfn
            if A.get("save_masks", "0") == "1":   # S10: arm=1 / object=2 label image, same lens remap as the rgb (nearest)
                try:
                    sd = a_seg.get_data(); seg = np.asarray(sd["data"]); idmap = sd["info"].get("idToLabels", {})
                    lab = np.zeros(seg.shape[:2], np.uint8)
                    for k_, lb in idmap.items():
                        if "/World/Robot" in str(lb):   # the annotator reports prim paths here, not the semantic class
                            lab[seg == int(k_)] = 1
                        elif "Obj" in str(lb) or "object" in str(lb):
                            lab[seg == int(k_)] = 2
                    (vdir / f"{key}_mask").mkdir(exist_ok=True)
                    cv2.imwrite(str(vdir / f"{key}_mask/frame_{f:05d}.png"), cv2.remap(lab, mx, my, cv2.INTER_NEAREST))
                except Exception as e_:
                    print("mask save failed:", e_, flush=True)
            try:   # object pixels in the real-lens image (QA: is the object where the episode needs it)
                sd = a_seg.get_data(); seg = np.asarray(sd["data"]); idmap = sd["info"].get("idToLabels", {})
                ids = [int(k) for k, lab in idmap.items() if "Obj" in str(lab) or "object" in str(lab)]
                frac = float(np.isin(seg, ids).mean()) if ids else None
            except Exception:
                frac = None
            rec[f"object_px_frac_{key}"] = frac; vis[nm].append(frac)
        frames_out.append(rec)
        if rejected:
            break
        if idx % 100 == 0:
            print(f"variant {v} frame {idx + 1}/{len(FRAMES)}", flush=True)
    for a_rgb, a_seg in ann.values():
        a_rgb.detach(); a_seg.detach()
    for a_dep in ann_d.values():
        a_dep.detach()
    rp_fl.destroy(); rp_w.destroy()
    s_out = {k: val for k, val in s.items() if not k.startswith("_")}
    manifest = {
        "dataset_fps": E["fps"], "stride": int(A.get("stride", RC.get("stride", 1))), "frames": frames_out,
        "source_dataset": E["dataset"], "source_episode_id": E["episode"], "source_placement": E.get("placement"),
        "source_dataset_root": A.get("src_root_host", ""), "source_dataset_root_host": A.get("src_root_host", ""),
        "object_id": oid, "object_usd": A["object"],
        "dr": {"enabled": True, "seed": seed, "preset": "sim/dr_config.json", "variant": v, "params": s_out},
        "grasp": {"mode": "physics", "validated_by": "sim/physics_replay.py (cup lifted >= 5 cm for >= 10 frames on a close)",
                  "physics_log": A["log"]},
        "driven_by": "kinematic re-render of the physics replay's logged link and object poses (world frame)",
        "sign": "n/a (poses come from the replay)",
        "render_lag_frames": LAG,
        "fidelity": {"geometry_aligned": True, "geometry_note": "front-left 2026-10-14 extrinsics + 2026-10-07 lens; wrist CAD lens mount; arm 2026-10-14 link-marker fit",
                     "object_is_source_object": oid == "cup_ref", "visual_domain": "randomized (not the real room)",
                     "physics_validated": True, "arm_skin": s["arm_skin"], "black_meshes": nmesh},
        "qa": {"object_visible_frac_front-left": float(np.mean([x is not None and x > 0 for x in vis["fl"]])),
               "object_visible_frac_wrist": float(np.mean([x is not None and x > 0 for x in vis["w"]]))},
    }
    if rejected:
        manifest["rejected"] = rejected
    json.dump(manifest, open(vdir / "manifest.json", "w"))
    print(f"VARIANT {'REJECTED (' + rejected + ')' if rejected else 'DONE'} {vdir} frames {len(frames_out)} mode {s['mode']} skin {s['arm_skin']} object {s['object_kind']} "
          f"visible fl {manifest['qa']['object_visible_frac_front-left']:.2f} wrist {manifest['qa']['object_visible_frac_wrist']:.2f}", flush=True)
app.close()
