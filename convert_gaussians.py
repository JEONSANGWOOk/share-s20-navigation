"""Convert the original SHARE epoch-20 splats into native OpenUSD."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

root = Path(__file__).parent
isaac = Path("D:/isaac-sim-standalone-6.2.0-windows-x86_64")
converter = next((isaac / "extscache").glob("omni.kit.converter.gsplat-*"))
sys.path[:0] = [str(root / ".vendor"), str(converter / "pip_prebundle")]

from usd_convert_gsplat import read_ply, write_gaussian_splat_usd
from pxr import Usd

project = Path.home() / "Documents/SHARE/share-pointclouds-studio/Project_2026-12-01_13-48-47"
source = next(project.glob("*/3DGS/ply/*_epoch_20.ply"))
splats = read_ply(str(source))
output = root / "S20_epoch20_gaussians.usdc"
with TemporaryDirectory(dir=root) as temporary:
    converted = Path(temporary) / output.name
    write_gaussian_splat_usd(splats, str(converted), source_file=str(source), up_axis="Z")
    stage = Usd.Stage.Open(str(converted))
    count = len(stage.GetDefaultPrim().GetAttribute("positions").Get())
    if count != splats.count:
        raise RuntimeError(f"Conversion wrote {count:,} of {splats.count:,} splats")
    del stage
    converted.replace(output)
print(f"Converted all {count:,} original epoch-20 Gaussian splats", flush=True)
