"""Lighting, soft shadows, skybox/haze neutralization, and material appearance for MuJoCo 4.0.1."""

from __future__ import annotations

from typing import Any


class CameraLighting:
    """Apply a camera's lighting to MuJoCo's transient draw list only.

    update_scene rebuilds this list for each view. Do not change the shared
    MjModel, or the same lights and finishes would appear on the wrist camera.
    """

    def __init__(self, model, params: dict):
        import mujoco

        self.geom_type = mujoco.mjtObj.mjOBJ_GEOM
        # Active model lights follow the optional headlight in mjvScene.
        names = ["headlight"] if model.vis.headlight.active else []
        names.extend(model.light(i).name for i in range(model.nlight) if model.light(i).active[0])
        self.lights = [params.get("lights", {}).get(name, {}) for name in names]
        materials = params.get("materials", {})
        geoms = params.get("geoms", {})
        self.finishes = {}
        for i in range(model.ngeom):
            matid = model.geom_matid[i]
            material = model.material(matid).name if matid >= 0 else ""
            finish = geoms.get(model.geom(i).name, materials.get(material))
            if finish:
                self.finishes[i] = finish

    def apply(self, scene):
        for light, values in zip(scene.lights[:scene.nlight], self.lights, strict=True):
            for key in ("dir", "ambient", "diffuse", "specular"):
                if key in values:
                    getattr(light, key)[:] = values[key]
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype != self.geom_type:
                continue
            finish = self.finishes.get(geom.objid)
            if finish:
                if "rgb" in finish:
                    geom.rgba[:3] = finish["rgb"]
                if "specular" in finish:
                    geom.specular = finish["specular"]
                if "shininess" in finish:
                    geom.shininess = finish["shininess"]

DEFAULT_SKYBOX_RGB1 = [0.76, 0.75, 0.73]
DEFAULT_SKYBOX_RGB2 = [0.60, 0.59, 0.57]

# Calibrated 3-light linear ceiling diffuser bar (24 cm span along file/X axis) + bounce fill
# derived from real lab shadow geometry on Episodes 0-5 (a1-metrics #18):
#   light ray dir ~= [+0.0569, -0.6889, -0.7226], board center [0.041, -0.2415, 0.056].
# Multi-tap diffuser bar creates genuine soft penumbras in MuJoCo OpenGL while setting
# bulbradius=0.055 for physically based renderers.
DEFAULT_LIGHTS: list[dict[str, Any]] = [
    {
        "name": "lab_key_soft_1",
        "type": "spot",
        "pos": [-0.162, 0.764, 1.111],
        "dir": [0.138, -0.6836, -0.7167],
        "cutoff": 55.0,
        "exponent": 1.0,
        "castshadow": True,
        "bulbradius": 0.055,
        "diffuse": [0.165, 0.163, 0.160],
        "specular": [0.085, 0.085, 0.084],
        "ambient": [0.015, 0.015, 0.015],
        "attenuation": [1.0, 0.0, 0.0],
    },
    {
        "name": "lab_key_soft_2",
        "type": "spot",
        "pos": [-0.042, 0.774, 1.111],
        "dir": [0.0566, -0.6922, -0.7195],
        "cutoff": 55.0,
        "exponent": 1.0,
        "castshadow": True,
        "bulbradius": 0.055,
        "diffuse": [0.165, 0.163, 0.160],
        "specular": [0.085, 0.085, 0.084],
        "ambient": [0.015, 0.015, 0.015],
        "attenuation": [1.0, 0.0, 0.0],
    },
    {
        "name": "lab_key_soft_3",
        "type": "spot",
        "pos": [0.078, 0.764, 1.111],
        "dir": [-0.0254, -0.6897, -0.7236],
        "cutoff": 55.0,
        "exponent": 1.0,
        "castshadow": True,
        "bulbradius": 0.055,
        "diffuse": [0.165, 0.163, 0.160],
        "specular": [0.085, 0.085, 0.084],
        "ambient": [0.015, 0.015, 0.015],
        "attenuation": [1.0, 0.0, 0.0],
    },
    {
        "name": "lab_fill_bounce",
        "type": "directional",
        "pos": [-0.30, -0.55, 0.90],
        "dir": [0.30, 0.35, -0.89],
        "castshadow": False,
        "bulbradius": 0.15,
        "diffuse": [0.22, 0.22, 0.218],
        "specular": [0.045, 0.045, 0.045],
        "ambient": [0.075, 0.075, 0.074],
    },
]

DEFAULT_MATERIAL_PROPS: dict[str, dict[str, float]] = {
    "chess_dark": {"specular": 0.46, "shininess": 0.24, "reflectance": 0.0},
    "chess_light": {"specular": 0.22, "shininess": 0.25, "reflectance": 0.0},
    "chess_wood": {"specular": 0.30, "shininess": 0.25, "reflectance": 0.0},
    "piece_white": {"specular": 0.34, "shininess": 0.32, "reflectance": 0.0},
    "piece_black": {"specular": 0.36, "shininess": 0.32, "reflectance": 0.0},
    "black_metal": {"specular": 0.28, "shininess": 0.25, "reflectance": 0.0},
    "dark_bracket": {"specular": 0.22, "shininess": 0.20, "reflectance": 0.0},
    "gripper_jaw": {"specular": 0.14, "shininess": 0.12, "reflectance": 0.0},
}

DEFAULT_HEADLIGHT: dict[str, list[float]] = {
    "diffuse": [0.24, 0.24, 0.238],
    "ambient": [0.32, 0.32, 0.318],
    "specular": [0.03, 0.03, 0.03],
}


def _resolve_light_type(mujoco, kind: str):
    mapping = {
        "directional": mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        "spot": mujoco.mjtLightType.mjLIGHT_SPOT,
        "point": mujoco.mjtLightType.mjLIGHT_POINT,
    }
    key = str(kind).strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported light type: {kind!r} (expected one of {sorted(mapping)})")
    return mapping[key]


def _neutralize_skybox_and_haze(spec, mujoco, lighting_cfg: dict[str, Any]) -> None:
    """Remove blue atmospheric haze and neutralize blue skybox/groundplane textures."""
    spec.visual.rgba.haze = [0.0, 0.0, 0.0, 0.0]
    spec.visual.map.haze = 0.0

    sky_rgb1 = [float(v) for v in lighting_cfg.get("skybox_rgb1", DEFAULT_SKYBOX_RGB1)]
    sky_rgb2 = [float(v) for v in lighting_cfg.get("skybox_rgb2", DEFAULT_SKYBOX_RGB2)]
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = sky_rgb1
            tex.rgb2 = sky_rgb2
        elif (tex.name or "") == "groundplane":
            tex.rgb1 = [0.52, 0.48, 0.42]
            tex.rgb2 = [0.46, 0.42, 0.37]


def _configure_visual_quality(spec, lighting_cfg: dict[str, Any]) -> None:
    """Configure shadow map resolution, MSAA offsamples, and shadow frustum."""
    shadowsize = int(lighting_cfg.get("shadowsize", 2048))
    offsamples = int(lighting_cfg.get("offsamples", 4))
    spec.visual.quality.shadowsize = max(512, shadowsize)
    spec.visual.quality.offsamples = max(0, offsamples)
    if "shadowclip" in lighting_cfg:
        spec.visual.map.shadowclip = float(lighting_cfg["shadowclip"])
    if "shadowscale" in lighting_cfg:
        spec.visual.map.shadowscale = float(lighting_cfg["shadowscale"])


def _configure_lights(spec, mujoco, lighting_cfg: dict[str, Any]) -> None:
    """Replace harsh XML directional lights with calibrated MuJoCo 4.0.1 soft lab lighting."""
    for existing in list(spec.lights):
        spec.delete(existing)

    lights_cfg = lighting_cfg.get("lights", DEFAULT_LIGHTS)
    for idx, lcfg in enumerate(lights_cfg):
        ltype = _resolve_light_type(mujoco, lcfg.get("type", "spot"))
        kwargs: dict[str, Any] = {
            "name": str(lcfg.get("name", f"lab_light_{idx}")),
            "type": ltype,
            "pos": [float(v) for v in lcfg.get("pos", [0.0, 0.0, 1.2])],
            "dir": [float(v) for v in lcfg.get("dir", [0.0, 0.0, -1.0])],
            "castshadow": bool(lcfg.get("castshadow", True)),
            "bulbradius": float(lcfg.get("bulbradius", 0.055)),
            "diffuse": [float(v) for v in lcfg.get("diffuse", [0.55, 0.52, 0.48])],
            "specular": [float(v) for v in lcfg.get("specular", [0.22, 0.21, 0.19])],
            "ambient": [float(v) for v in lcfg.get("ambient", [0.0, 0.0, 0.0])],
        }
        if "attenuation" in lcfg:
            kwargs["attenuation"] = [float(v) for v in lcfg["attenuation"]]
        if ltype == mujoco.mjtLightType.mjLIGHT_SPOT:
            kwargs["cutoff"] = float(lcfg.get("cutoff", 55.0))
            kwargs["exponent"] = float(lcfg.get("exponent", 1.0))
        spec.worldbody.add_light(**kwargs)


def apply_lighting(spec, cfg: dict) -> None:
    """Apply skybox/haze neutralization, soft lab lighting, visual quality, headlight, and materials."""
    import mujoco

    lighting_cfg = cfg.get("lighting", {}) if isinstance(cfg.get("lighting"), dict) else {}

    # 1. Eliminate blue skybox gradient and blue atmospheric haze
    _neutralize_skybox_and_haze(spec, mujoco, lighting_cfg)

    # 2. Configure MuJoCo 4.0.1 shadow quality & MSAA
    _configure_visual_quality(spec, lighting_cfg)

    # 3. Apply material base RGBA colors
    for name, rgba in cfg.get("materials", {}).items():
        mat = spec.material(name)
        if mat is not None:
            mat.rgba = [float(v) for v in rgba]

    # 4. Apply material specular/shininess/reflectance properties
    mat_props: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_MATERIAL_PROPS.items()}
    for name, props in lighting_cfg.get("material_props", {}).items():
        if isinstance(props, dict):
            mat_props.setdefault(name, {}).update({k: float(v) for k, v in props.items()})
    for name, props in mat_props.items():
        mat = spec.material(name)
        if mat is None:
            continue
        if "specular" in props:
            mat.specular = float(props["specular"])
        if "shininess" in props:
            mat.shininess = float(props["shininess"])
        if "reflectance" in props:
            mat.reflectance = float(props["reflectance"])

    # 5. Apply explicit geom RGBA overrides
    for name, rgba in cfg.get("geoms", {}).items():
        geom = spec.geom(name)
        if geom is not None:
            geom.rgba = [float(v) for v in rgba]
            geom.material = ""

    # 6. Replace default XML lights with calibrated soft area lab lighting
    _configure_lights(spec, mujoco, lighting_cfg)

    # 7. Headlight (modest fill so soft directional/area shadows remain visible)
    head = cfg.get("headlight")
    if isinstance(head, dict):
        if "diffuse" in head:
            spec.visual.headlight.diffuse = [float(v) for v in head["diffuse"]]
        if "ambient" in head:
            spec.visual.headlight.ambient = [float(v) for v in head["ambient"]]
        spec.visual.headlight.specular = [
            float(v) for v in head.get("specular", DEFAULT_HEADLIGHT["specular"])
        ]
    else:
        spec.visual.headlight.diffuse = list(DEFAULT_HEADLIGHT["diffuse"])
        spec.visual.headlight.ambient = list(DEFAULT_HEADLIGHT["ambient"])
        spec.visual.headlight.specular = list(DEFAULT_HEADLIGHT["specular"])
