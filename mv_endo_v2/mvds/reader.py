"""Read a generated sequence (formats mvds 0.2.0 of v1 and 0.3.0 of v2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import io, scene as scene_mod


class Sequence:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = io.load_json(self.root / "scene.json")
        poses = io.load_json(self.root / "poses.json")
        self.K = np.array(poses["K"], dtype=np.float64)
        self.poses = poses["frames"]
        self.lights = io.load_json(self.root / "lights.json")
        self.frames = io.load_json(self.root / "frames.json")
        self.variants = list(self.lights["variants"])
        self.res = (self.meta["camera"]["height"], self.meta["camera"]["width"])
        # v2: which frames each variant was rendered at (v1: every frame), the light poses in the camera frame, the
        # camera path
        self.frames_of = {v: list(range(len(self.poses))) for v in self.variants}
        self.frames_of.update({v: x for v, x in self.frames.get("frames_of", {}).items() if v in self.variants})
        self.light_poses = io.load_json(self.root / "light_pose.json") if (self.root / "light_pose.json").exists() else None
        self.path = self.meta["trajectory"].get("path", "orbit")

    def __len__(self):
        return len(self.poses)

    def c2w(self, k):
        return torch.tensor(self.poses[k]["c2w"], dtype=torch.float32)

    def distance(self, k):
        return float(self.poses[k]["dist"])

    def has(self, k, variant):
        """Was this variant rendered at frame k?  (Brackets exist at the station frames only.)"""
        return variant in self.frames["frames"][k]["exposure"]

    def gbuf(self, k):
        return io.load(self.root / f"gbuf/{k:06d}.nds")

    def hdr(self, k, variant):
        return io.load(self.root / f"hdr/{variant}/{k:06d}.nds")["hdr"].astype(np.float32)

    def diffuse(self, k, variant):
        return io.load(self.root / f"diffuse/{variant}/{k:06d}.nds")["diffuse"].astype(np.float32)

    def rgb(self, k, variant):
        return io.load_png(self.root / f"rgb/{variant}/{k:06d}.png").transpose(2, 0, 1).astype(np.float32) / 255.0

    def gt(self, k, variant):
        return io.load_png(self.root / f"gt/{variant}/{k:06d}.png").transpose(2, 0, 1).astype(np.float32) / 255.0

    def mask(self, k, variant):
        return io.load_png(self.root / f"mask/{variant}/{k:06d}.png")[..., 0] > 127

    def saturated(self, k, variant, level=250):
        """Per channel: the stored image has reached `level` (a lost measurement)."""
        return io.load_png(self.root / f"rgb/{variant}/{k:06d}.png") >= level

    def polar(self, k, variant):
        return io.load(self.root / f"polar/{variant}/{k:06d}.nds")["factor"].astype(np.float32)

    def recover(self, k):
        return io.load(self.root / f"recover/{k:06d}.nds")

    def light(self, k, variant):
        return self.lights["frames"][k][variant]

    def targets(self, k):
        """L5: the flattened pixel index each flash of frame k aims at, in the order of the lights after the fill."""
        return self.lights.get("l5_targets", [None] * len(self.poses))[k]

    def exposure(self, k, variant):
        return float(self.frames["frames"][k]["exposure"][variant])

    def gain(self, variant):
        return np.array(self.frames["gain"][variant], dtype=np.float32)

    def mesh(self):
        z = np.load(self.root / "mesh.npz")
        return {name: z[name] for name in z.files}

    def scene(self):
        """Rebuild the renderable scene (geometry + materials) from mesh.npz."""
        z = self.mesh()
        return scene_mod.Scene(
            verts=z["verts"], normals=z["normals"], faces=z["faces"].astype(np.int64), face_id=z["face_id"],
            albedo=z["albedo"], roughness=z["roughness"], specular=z["specular"], metalness=z["metalness"], region=z["region"],
            source="mesh.npz", radius=float(self.meta["scene"].get("radius_mm", 1.0)), meta={},
        )
