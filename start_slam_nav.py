"""Launch the local ROS 2 stack alongside the Isaac Sim GUI."""
import os
from pathlib import Path
import shutil
import socket
import subprocess

ROOT = Path(__file__).parent


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


def main():
    if port_in_use(47831):
        print("The S20 SLAM / Nav2 simulator is already running.")
        return 0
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
