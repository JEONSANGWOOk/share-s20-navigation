"""Open the RViz view. The running simulator bridge publishes its selected model."""
import subprocess
from pathlib import Path

from ament_index_python.packages import get_package_prefix
from robot_description import ROOT


def main():
    rviz = Path(get_package_prefix("rviz2")) / "lib" / "rviz2" / "rviz2.exe"
    return subprocess.call([str(rviz), "-d", str(ROOT / "S20-Navigation.rviz")])


if __name__ == "__main__":
    raise SystemExit(main())
