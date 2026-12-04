# 공통 로봇 연결 및 운영

`python robot_operations.py`를 실행하면 로봇 인터페이스를 설정하는 GUI가 열립니다. ROS 2 센서 드라이버와 구동 드라이버는 대상 로봇에서 미리 실행합니다. PC 쪽 ROS 2와 RViz2는 [Windows 설치 가이드](INSTALL-WINDOWS.md)의 Pixi 환경을 사용합니다.

터미널에서는 `python robot_operations.py topics 프로필.json`, `python robot_operations.py monitor 프로필.json`, `python robot_operations.py navigate 프로필.json`으로 같은 기능을 실행할 수 있습니다. `navigate`는 실제 로봇 드라이버로 구동 명령을 전달하는 모드입니다.

1. 로봇과 같은 **ROS 도메인**과 **미들웨어**를 설정합니다.
2. **ROS 토픽 검색**으로 연결 가능한 토픽의 이름, 타입, 발행자·구독자 수를 확인합니다.
3. 목록에서 토픽을 선택하고 **LiDAR 연결**, **오도메트리 연결**, **구동 연결**을 눌러 프로필에 지정합니다. TF 프레임과 차체 길이·폭, 속도 제한을 입력합니다.
4. **다른 이름으로 저장**으로 로봇별 프로필을 보관합니다. 다음에는 **프로필 열기**로 불러옵니다.
5. **RViz2 모니터링**에서 실기 센서와 지도를 확인합니다. **실기 Nav2 시작**은 구동 토픽을 지정한 경우에 사용합니다. [실기 토픽과 구동 조건](MOMA-HARDWARE.md)

**RViz2 모델 (URDF)**에서 모델 파일을 고를 수 있습니다. 기본 모델은 Isaac Sim의 SEER SBA-400EU와 수납 자세의 FR5 메시를 변환한 [MoMa URDF](moma_description/moma.urdf)입니다. RViz2는 `/s20/robot_description`을 받아 모델을 그리고, 실제 위치와 방향은 ROS TF를 사용합니다. 다른 모델을 쓰려면 해당 URDF와 메시를 선택하고 로봇에서 URDF 링크에 대응하는 TF를 제공하세요.

MoMa URDF를 별도 ROS 워크스페이스에서 쓰려면 `moma_description` 폴더 전체를 워크스페이스의 `src`에 복사해 `colcon build --packages-select s20_moma_description`으로 설치할 수 있습니다. 이 모델은 수납 자세를 표시하며, 팔 관절 주행이나 제어에는 실제 로봇의 관절 URDF가 필요합니다.

## 공통으로 쓰는 인터페이스

| 역할 | 현재 사용 방식 |
| --- | --- |
| 스캔·장애물 | ROS 2 `LaserScan`을 SLAM Toolbox·Nav2·RViz2가 사용합니다. |
| 위치·차체 | ROS 2 `Odometry`와 로봇의 TF를 사용합니다. 차체 크기와 속도 제한은 프로필에서 지정합니다. |
| 구동 | Nav2의 충돌 검사 후 전진·회전 명령을 로봇 드라이버의 `Twist` 또는 `TwistStamped` 입력으로 전달합니다. |
| 관제 | GUI에서 연결을 설정하고 RViz2에서 로봇 위치, 지도, LiDAR, 경로를 봅니다. GUI의 토픽 표에는 연결된 ROS 그래프의 다른 센서와 상태 토픽도 표시됩니다. |

현재 버전은 전진과 제자리 회전을 지원하는 모바일 베이스와 2D LiDAR를 대상으로 합니다. 카메라, 3D LiDAR, IMU, 배터리 및 진단 토픽은 검색할 수 있습니다. 각각을 주행이나 관제 기능에 쓰려면 해당 데이터에 맞는 어댑터가 필요합니다. Ackermann 베이스, 제조사 전용 SDK, 다중 로봇 관제는 별도 연동 대상입니다.
