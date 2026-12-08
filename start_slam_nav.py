"""Launch the local ROS 2 stack alongside the Isaac Sim GUI."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from robot_profile import prepare_m20_dynamics, prepare_selected_robot, robot_name

ROOT = Path(__file__).parent


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", nargs="?", choices=("moma", "m20", "select"), default=robot_name())
    args = parser.parse_args()
    if args.robot == "select":
        print("1. MoMa\n2. DEEP Robotics Lynx M20")
        selection = input("Robot [1/2]: ").strip()
        if selection not in {"1", "2"}:
            parser.error("Choose 1 or 2.")
        args.robot = "moma" if selection == "1" else "m20"
    if port_in_use(47831):
        print("The S20 SLAM / Nav2 simulator is already running.")
        return 0
    os.environ["S20_ROBOT"] = args.robot
    try:
        prepare_selected_robot()
        prepare_m20_dynamics()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"M20 asset setup failed: {error}\n")
    print(f"S20 robot: {args.robot.upper()}", flush=True)
    pixi = ROOT / ".tools/pixi/pixi.exe"
    if not pixi.is_file():
        pixi = shutil.which("pixi")
        if pixi is None:
            print("Install Pixi or put pixi.exe in .tools/pixi.")
            return 1
    if not (ROOT / ".pixi/envs/default/python.exe").is_file():
        subprocess.run([str(pixi), "install"], cwd=ROOT, check=True)
    stack = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as web_socket:
            web_socket.settimeout(.25)
            if web_socket.connect_ex(("127.0.0.1", 8765)) != 0:
                subprocess.Popen([sys.executable, str(ROOT / "web_operator.py")],
                                 cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
        if not port_in_use(47832):
            with (ROOT / "nav2.log").open("w") as log:
                stack = subprocess.Popen(
                    [str(pixi), "run", "--no-install", "python", "launch_slam_nav.py"],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        env = dict(os.environ, S20_SLAM_NAV="1")
        result = subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", str(ROOT / "Start-S20-Navigation.bat")],
            cwd=ROOT, env=env,
        )
        return result.returncode
    finally:
        if stack is not None and stack.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(stack.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())
