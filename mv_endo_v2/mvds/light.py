"""Light variants per camera pose.

Base variants, rendered at every frame of a sequence:
- L0   point light at the camera centre (coaxial), inverse-square falloff: a real endoscope.
- L1   coaxial directional light of constant irradiance: decouples distance from brightness.
- L2r  point light whose direction at the object centre is tilted by `tilt_deg` from the viewing direction; the tilt
       azimuth advances by `tilt_step_deg` every frame.
- L2a-d  the same with fixed tilt azimuths 45/135/225/315 degrees (around the camera frame).
- L3a/b  L0 with a low / high ambient fraction.
- L4    point lights fixed in the world (not coaxial).
- L5    targeted flashes (mvds.target).

Brackets of v2, rendered at the station frames only (every `bracket_every`-th frame).  They share one camera - the
white balance of the L0 camera and, as a rule, its exposure of that frame - so that the frames of a station differ
by the light alone:
- D<b><a-d>  light-direction bracket: a point light whose direction at the object centre is tilted by <b> degrees
       from the viewing direction, at azimuth a 0 / b 90 / c 180 / d 270 degrees around the camera frame, as far from
       the centre as the camera is.  The highlight moves off the patches it covered under the coaxial light.
- Q<b>par / Q<b>perp  polarisation bracket: the lamp of D<b>a (b degrees off the viewing direction, azimuth 0) behind a linear
       polariser that passes one Fresnel component of the specular reflection (mvds.render: `polar`): the one that is
       strong at grazing incidence (par: the highlights are kept and grow) or the one that vanishes at Brewster's angle
       (perp: the highlights shrink).  The unpolarised reference is D<b>a.  This is a polariser over the lamp alone; it
       does nothing for the coaxial light: with the light at the camera, the incidence on the microfacets that mirror it
       into the camera is normal wherever the lobe has energy, and that reflection is unpolarised (mvds.render.analyser_factor
       is 1).  Crossed with an analyser over the camera it would remove the specular of a coaxial light as well (README 3.1).
       The suppression by one polariser alone only becomes substantial when the light is far off-axis - the incidence on
       the mirroring microfacets is half the angle between light and view: with n = 1.4, `perp` leaves 90 % of the specular
       under a light 30 degrees off the view, 58 % at 60 degrees, 13 % at 90 degrees and 5 % at 120 degrees (`par` then
       keeps 1.10, 1.42, 1.87 and 1.95 times).  Polarisation survives the specular reflection and not the diffuse one, so
       the lamp, its ambient and the exposure are those of D<b>a: the diffuse lobe is the same and
       hdr(Q<b>par) + hdr(Q<b>perp) = 2 hdr(D<b>a).
- I<aaa>     light-intensity bracket: the coaxial light at `aaa` / 100 times its intensity, ambient included (I025,
       I050, I200, I400), at the exposure of the L0 frame.  The ratio of specular to diffuse does not depend on the
       intensity: only the clipping and the signal-to-noise ratio change.
- L3a / L3b  as above, as brackets.

Ambient irradiance is scaled with the coaxial light so that the ambient fraction stays constant along the trajectory.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import numpy as np

_FIXED_AZIM = {"L2a": 45.0, "L2b": 135.0, "L2c": 225.0, "L2d": 315.0}
_DIRECTION = re.compile(r"^D(\d{1,3})([a-d])$")
_AZIMUTH = {"a": 0.0, "b": 90.0, "c": 180.0, "d": 270.0}
_INTENSITY = re.compile(r"^I(\d{3})$")
_POLAR = re.compile(r"^Q(\d{1,3})(par|perp)$")
BRACKET_FAMILIES = ("direction", "intensity", "polar", "ambient")


@dataclass
class Light:
    name: str
    kind: str  # 'point' | 'directional'
    position: tuple
    direction: tuple
    intensity: float
    color: tuple
    ambient: tuple
    radius: float  # angular size of the source, in model radii (widens the specular lobe)

    def to_json(self):
        return asdict(self)


def family(name):
    """'base', or the bracket family of a v2 variant: 'direction' | 'intensity' | 'polar' | 'ambient'."""
    if _DIRECTION.match(name):
        return "direction"
    if _INTENSITY.match(name):
        return "intensity"
    if _POLAR.match(name):
        return "polar"
    if name in ("L3a", "L3b"):
        return "ambient"
    return "base"


def polar_state(name):
    """'s' or 'p' for a polarisation bracket (the component of the specular the analyser passes), else None."""
    m = _POLAR.match(name)
    return None if m is None else ("s" if m.group(2) == "par" else "p")


def bracket_angle(name):
    """The nominal off-axis angle of a direction or polarisation bracket, else None."""
    m = _DIRECTION.match(name) or _POLAR.match(name)
    return None if m is None else float(m.group(1))


def offaxis_from_centre(v_cam):
    """A light's angle from the viewing axis as seen from the object centre; `v_cam` points from the centre to the light (camera frame).

    The direction and polarisation brackets are placed by this angle.  On the video path the look-at target drifts, so
    seen from the target (`offaxis_deg` of light_pose.json) the same lamp is up to about 2 degrees off its nominal angle.
    """
    v = np.asarray(v_cam, dtype=np.float64)
    return math.degrees(math.acos(float(np.clip(-v[2] / max(float(np.linalg.norm(v)), 1e-12), -1, 1))))


def exposure_factor(name):
    """How many times the L0 exposure a bracket is taken at: once for every bracket.  (Kept as the one place the rule
    lives.)"""
    return 1.0


def blackbody(kelvin):
    """Linear-sRGB colour of a Planckian radiator (Krystek's uv approximation), normalised to unit luminance."""
    t = float(kelvin)
    u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1 + 8.42420235e-4 * t + 7.08145163e-7 * t * t)
    v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1 - 2.89741816e-5 * t + 1.61456053e-7 * t * t)
    x, y = 3 * u / (2 * u - 8 * v + 4), 2 * v / (2 * u - 8 * v + 4)
    xyz = np.array([x / y, 1.0, (1 - x - y) / y])
    xyz_to_srgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2048, 1.0574]])
    rgb = xyz_to_srgb @ xyz
    return rgb / float(rgb @ np.array([0.2126, 0.7152, 0.0722]))


@dataclass
class LightConfig:
    variants: tuple = ("L0", "L1", "L2r")
    ambient: float = 0.2  # ambient fraction of the irradiance at the object centre
    tilt_deg: float = 30.0
    tilt_step_deg: float = 45.0
    temperature: float = 5500.0
    radius: float = 0.015
    intensity: float = 1.0  # calibrated by generate.py: 99th percentile of the diffuse image of the closest frame = 0.8
    world_lights: int = 2


def plan(cfg: LightConfig, k, pose, dist_range, world_dirs=None):
    """All light variants for frame k -> {variant: [Light, ...]} (world frame).

    `world_dirs` are the (fixed, sequence-wide) directions of the L4 lights as seen from the object centre.
    """
    c2w = pose["c2w"]
    c = c2w[:3, 3]
    x, y, z = c2w[:3, 0], c2w[:3, 1], c2w[:3, 2]
    d = pose["dist"]
    col = blackbody(cfg.temperature)
    a, inten = cfg.ambient, cfg.intensity
    mid = math.sqrt(dist_range[0] * dist_range[1])
    amb_follow = a / (1 - a) * inten / d**2
    amb_mid = a / (1 - a) * inten / mid**2
    out = {}
    for name in cfg.variants:
        tilted = _DIRECTION.match(name) or _POLAR.match(name)
        if name == "L0":
            out[name] = [Light(name, "point", c.tolist(), (0, 0, 0), inten, col.tolist(), (col * amb_follow).tolist(), cfg.radius)]
        elif name == "L1":  # 'direction' points from the surface towards the light: here back along the view axis
            out[name] = [Light(name, "directional", (0, 0, 0), (-z).tolist(), inten / mid**2, col.tolist(), (col * amb_mid).tolist(), 0.0)]
        elif name.startswith("L2") or tilted:  # a point light as far from the centre as the camera, tilted by beta at azimuth phi (camera frame)
            if name.startswith("L2"):
                phi, beta = math.radians(cfg.tilt_step_deg * k if name == "L2r" else _FIXED_AZIM[name]), math.radians(cfg.tilt_deg)
            elif _POLAR.match(name):
                phi, beta = 0.0, math.radians(float(_POLAR.match(name).group(1)))  # the unpolarised bracket's lamp behind a linear polariser
            else:
                m = _DIRECTION.match(name)
                phi, beta = math.radians(_AZIMUTH[m.group(2)]), math.radians(float(m.group(1)))
            dirn = math.cos(beta) * (-z) + math.sin(beta) * (math.cos(phi) * x + math.sin(phi) * y)
            out[name] = [Light(name, "point", (d * dirn).tolist(), (0, 0, 0), inten, col.tolist(), (col * amb_follow).tolist(), cfg.radius)]
        elif _INTENSITY.match(name):
            f = int(name[1:]) / 100.0
            out[name] = [Light(name, "point", c.tolist(), (0, 0, 0), f * inten, col.tolist(), (col * f * amb_follow).tolist(), cfg.radius)]
        elif name in ("L3a", "L3b"):
            amb = {"L3a": 0.05, "L3b": 0.6}[name]
            amb_irr = amb / (1 - amb) * inten / d**2
            out[name] = [Light(name, "point", c.tolist(), (0, 0, 0), inten, col.tolist(), (col * amb_irr).tolist(), cfg.radius)]
        elif name == "L4":
            dirs = np.asarray(world_dirs if world_dirs is not None else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            lights = []
            for i, v in enumerate(dirs):
                amb = col * amb_mid if i == 0 else np.zeros(3)
                lights.append(Light(name, "point", (mid * v).tolist(), (0, 0, 0), inten, col.tolist(), amb.tolist(), cfg.radius))
            out[name] = lights
        elif name == "L5":
            continue  # targeted lights are stateful: planned per frame by mvds.target.TargetedLights
        else:
            raise ValueError(f"unknown light variant {name}")
    return out
