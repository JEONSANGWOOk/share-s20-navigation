"""Python entry point for robot profiles, diagnostics and operation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def hardware_command(profile, *options):
    portable = ROOT / ".tools" / "pixi" / "pixi.exe"
    pixi = str(portable) if portable.is_file() else shutil.which("pixi")
    if not pixi:
        raise RuntimeError("Pixi를 설치한 뒤 다시 실행하세요.")
    return [pixi, "run", "--manifest-path", str(ROOT / "pixi.toml"), "--locked",
            "python", str(ROOT / "moma_hardware.py"), str(Path(profile).resolve()), *options]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("gui", help="Open the robot profile editor and operations GUI.")
    for mode, help_text in (
        ("topics", "Print the ROS 2 topic graph."),
        ("monitor", "Start RViz2 without publishing motor commands."),
        ("navigate", "Start Nav2 with the configured motor command output."),
    ):
        command = commands.add_parser(mode, help=help_text)
        command.add_argument("profile", type=Path)
    args = parser.parse_args()
    if args.command in (None, "gui"):
        from robot_connection_gui import show_gui

        show_gui()
        return 0
    if not args.profile.is_file():
        parser.error(f"Profile file not found: {args.profile}")
    options = {"topics": ("--probe",), "monitor": (), "navigate": ("--enable-motion",)}
    try:
        return subprocess.call(hardware_command(args.profile, *options[args.command]), cwd=ROOT)
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
