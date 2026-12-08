"""Export a lightweight colored point-cloud preview for offline web viewing."""

from pathlib import Path

import numpy as np
from pxr import Usd

root = Path(__file__).parent
stage = Usd.Stage.Open(str(root / "S20_epoch20_gaussians.usdc"))
prim = stage.GetDefaultPrim()
xyz = np.asarray(prim.GetAttribute("positions").Get())
colors = np.asarray(prim.GetAttribute("primvars:displayColor").Get())
opacity = np.asarray(prim.GetAttribute("opacities").Get())
visible = np.flatnonzero((xyz[:, 2] >= -1.) & (xyz[:, 2] <= 3.8) & (opacity >= .35))
indices = visible[np.linspace(0, len(visible) - 1, min(275000, len(visible)), dtype=int)]
points = np.empty(len(indices), dtype=[("xyz", "<f4", 3), ("rgba", "u1", 4)])
points["xyz"] = xyz[indices]
points["rgba"][:, :3] = (255 * np.clip(colors[indices], 0., 1.)).astype(np.uint8)
points["rgba"][:, 3] = 255
points.tofile(root / "s20-browser-preview.bin")
print(f"Exported {len(points):,} points")
