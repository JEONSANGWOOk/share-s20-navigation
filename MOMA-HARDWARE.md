# 실제 MoMa ROS 2 연결

MoMa의 실제 LiDAR와 오도메트리를 받아 RViz2에서 보고, 별도로 활성화한 경우 Nav2 속도 명령을 구동 드라이버로 전달합니다. 통신은 ROS 2를 사용합니다. MoMa 베이스의 ROS 2 인터페이스는 로봇 쪽에서 먼저 실행돼 있어야 합니다.

## 1. 실제 센서로 확인

```cmd
cd /d D:\share-s20-navigation
copy moma-hardware.example.json moma-hardware.local.json
notepad moma-hardware.local.json
python robot_operations.py monitor moma-hardware.local.json
```

- `scan_topic`은 실제 `sensor_msgs/msg/LaserScan`, `odom_topic`은 실제 `nav_msgs/msg/Odometry` 토픽입니다. `base_frame`과 `odom_frame`에는 오도메트리·TF에 실제로 들어오는 이름을 지정합니다. 로봇에서 `odom → base_link → LiDAR 프레임`이 제공되어야 하고 양쪽 PC의 시계도 맞아야 합니다.
- `ros_domain_id`와 `rmw_implementation`을 로봇과 맞춥니다. 예시는 도메인 38과 Fast DDS입니다. 도메인 37은 Isaac Sim에 사용됩니다. Zenoh를 선택하면 실제 로봇과 연결된 Zenoh 라우터 설정을 실행 환경에 지정합니다.
- RViz2가 열리면 실제 LiDAR 점과 로봇 위치가 보이는지 확인합니다. 이 실행 방식에서는 구동 토픽에 메시지를 발행하지 않습니다. 로봇 환경의 지도는 실제 스캔으로 SLAM Toolbox가 생성합니다.

## 2. Nav2 명령 전달

`command_topic`에 MoMa 드라이버가 받는 **전용** 토픽을 적고, `command_type`은 실제 타입에 맞춰 `Twist` 또는 `TwistStamped`로 설정합니다. 구동 입력이 `/cmd_vel`이면 드라이버 쪽을 별도 토픽으로 리맵합니다. `length_m`과 `width_m`은 회전 중심이 중앙인 직사각형 차체의 실제 길이와 폭입니다. 차체나 팔이 그 범위 밖으로 돌출되는 구성은 실측 외곽에 맞춘 별도 footprint 확인이 필요합니다.

모니터링 창을 닫고 아래 명령으로 실행한 뒤 RViz2의 **2D Goal Pose**로 단일 목표를 설정할 수 있습니다.

```cmd
python robot_operations.py navigate moma-hardware.local.json
```

예시 속도는 전진 0.10m/s, 회전 0.25rad/s입니다. 센서 또는 명령 수신이 끊기면 어댑터가 정지 명령을 보냅니다. 로봇 드라이버 자체의 명령 타임아웃과 비상정지는 별도로 확인하고, 첫 실기 주행은 통제된 공간에서 진행하세요.

실기 주행에는 현재 현장의 SLAM 좌표를 사용합니다. 시뮬레이션의 문 좌표, 반복 경로, Gaussian 지도를 실기 목표로 보내는 기능은 이 실행 파일에 포함되지 않습니다.
