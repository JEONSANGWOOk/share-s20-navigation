"""Convert the original SHARE epoch-20 splats into native OpenUSD."""
import sys
from pathlib import Path

root = Path(__file__).parent
isaac = Path("D:/isaac-sim-standalone-6.2.0-windows-x86_64")
converter = next((isaac / "extscache").glob("omni.kit.converter.gsplat-*"))
sys.path[:0] = [str(root / ".vendor"), str(converter / "pip_prebundle")]

from usd_convert_gsplat import read_ply, write_gaussian_splat_usd

project = Path.home() / "Documents/SHARE/share-pointclouds-studio/Project_2026-12-01_13-48-47"
source = next(project.glob("*/3DGS/ply/*_epoch_20.ply"))
splats = read_ply(str(source))
write_gaussian_splat_usd(splats, str(root / "S20_epoch20_gaussians.usdc"),
                        source_file=str(source), up_axis="Z")
print("Converted original epoch-20 Gaussian splats", flush=True)
