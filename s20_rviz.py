"""Open the project RViz view and publish the default MoMa display model."""
import subprocess
from pathlib import Path

from ament_index_python.packages import get_package_prefix
import rclpy

from robot_description import MOMA_URDF, ROOT, publish_description


def main():
    rclpy.init()
    node = rclpy.create_node("s20_rviz_robot_description")
    try:
        publish_description(node, MOMA_URDF)
        rviz = Path(get_package_prefix("rviz2")) / "lib" / "rviz2" / "rviz2.exe"
        with subprocess.Popen([str(rviz), "-d", str(ROOT / "S20-Navigation.rviz")]) as process:
            try:
                while process.poll() is None and rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=.2)
            finally:
                if process.poll() is None:
                    process.terminate()
            return process.returncode or 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
