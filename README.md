# SHARE S20 Navigation

[MoMa·S20·M20 개발 현황과 로드맵](docs/MOMA-S20-M20-DEVELOPMENT-2026-12-12-KO.md)

## M20 라인트레이싱

`Start-S20-SLAM-Nav2.bat m20`으로 시뮬레이션을 시작한 뒤 `Start-S20-Web.bat`으로 관제를 엽니다. 라인트레이싱 모드에서 2D 지도에 테이프를 그리고, 테이프 위에 웨이포인트를 지정한 뒤 주행을 시작합니다. 닫힌 코스는 반복 주행에 사용할 수 있습니다.

테이프 경로는 직선과 접선 원호로 구성됩니다. 제어기는 테이프를 투영한 전·후방 영상에서 밝고 채도가 낮은 픽셀을 찾아 중심선을 검출합니다. 진행 방향으로 약 58cm 앞의 점을 향해 조향하고, 선을 잠시 놓치면 반대쪽 카메라로 저속 보정합니다. 진행 방향의 차체 끝에서 30cm 이내에 장애물이 감지되면 정지합니다.

`Start-S20-RViz2.bat`을 실행하면 오른쪽에 전·후방 RTX 장면 영상이 표시됩니다. 두 영상은 웹 관제에서도 각각 팝업으로 열 수 있습니다. 주행 제어에는 테이프 투영 영상이 사용되며, 실기 M20 카메라 입력과 제어기 연동은 별도 검증이 필요합니다.

SHARE S20 가우시안 스플래팅 장면에서 MoMa와 DEEP Robotics Lynx M20을 주행시키는 Isaac Sim 프로젝트입니다. Windows의 ROS 2 Jazzy, SLAM Toolbox, Nav2와 연결합니다.

[주행 개발 보고서 PowerPoint](docs/S20-Navigation-Development-Report.pptx)에서 SHARE S20 스캔과 가우시안 자산 변환, Isaac Sim과 ROS 2 연동, SLAM·Nav2 주행 흐름, 예제 화면과 시험 결과를 볼 수 있습니다.

[2026년 12월 8일 개발 진행 보고서 PowerPoint](docs/S20-Development-Progress-2026-12-08.pptx)에는 M20과 MoMa의 주행 분리, 물리·자세 제어, 앞뒤 3D LiDAR, 문 통과 알고리즘, 웹 관제, 도킹 SDK와 재현 결과를 정리했습니다.

## 실행

새 PC는 [Windows 설치 가이드](INSTALL-WINDOWS.md)의 설치 파일 목록과 [환경 구성 스크립트](Setup-S20-Windows.ps1)부터 시작하세요.

Windows에 Git LFS, Isaac Sim 6.2.0, Python, Pixi가 필요합니다. Isaac Sim 설치 경로가 다르면 PowerShell에서 `$env:ISAAC_DIR`을 설치 폴더로 지정하세요. 기본값은 `D:\isaac-sim-standalone-6.2.0-windows-x86_64`입니다. Pixi는 PATH에 등록하거나 프로젝트의 `.tools\pixi\pixi.exe`에 둘 수 있습니다.

```powershell
git lfs install
git clone https://github.com/JEONSANGWOOk/share-s20-navigation.git
cd share-s20-navigation
git lfs pull
.\Start-S20-SLAM-Nav2.bat
```

첫 실행 시 Pixi가 잠금 파일에 지정된 ROS 2 패키지를 설치합니다. `Start-S20-Navigation.bat`은 Isaac Sim에서 로컬 경로 계획을 실행하는 시작 파일입니다.

ROS 2 Jazzy, Nav2, SLAM Toolbox, Zenoh, RViz2는 프로젝트의 Pixi 환경에 설치됩니다. 기존 설치를 업데이트하려면 `git pull`과 `git lfs pull`을 실행한 뒤 시뮬레이터와 RViz2를 다시 시작하세요. [최종 주행 알고리즘과 시험 방법](NAVIGATION.md)

MoMa와 DEEP Robotics Lynx M20은 시작할 때 선택할 수 있습니다. 아래 명령에서 `select`는 선택 메뉴를 열고, `moma` 또는 `m20`을 지정하면 해당 모델로 바로 실행합니다. [M20 설치와 미션 사용법](M20.md)

```powershell
.\Start-S20-SLAM-Nav2.bat select
```

## 조작

로봇별 센서와 구동 인터페이스를 GUI에서 설정하려면 [공통 로봇 연결 및 운영](ROBOT-CONNECTION.md)을 참고하세요.

시뮬레이션 실행 후 `Start-S20-RViz2.bat`를 실행하면 주행 지도, LiDAR 반사점, 로봇 위치·방향, Nav2 계획 경로를 RViz2에서 볼 수 있습니다. RViz2는 Pixi 환경에 함께 설치됩니다.

- **2D Pose Estimate**는 시뮬레이터의 시작 위치·방향을 지정하고 SLAM을 다시 시작합니다.
- **2D Goal Pose**는 기존 웨이포인트를 하나의 목표 위치·방향으로 바꾸고 주행을 시작합니다. 지도에서 클릭한 위치에 도착한 뒤 드래그 방향으로 제자리에서 회전합니다.
- **Active drive path**는 Isaac Sim과 같은 주행 경로(`/s20/active_path`)를 표시합니다. 이전 RViz 설정을 열어 둔 경우 [S20-Navigation.rviz](S20-Navigation.rviz)를 다시 여세요.
- **Publish Point**는 클릭 좌표를 `/clicked_point`에 발행합니다.
- **Displays**에서 원본 SLAM 지도, 코스트맵, 차체 외곽, TF, 로컬 경로, 격자를 선택할 수 있습니다. **Views**의 **3D orbit**은 로봇 기준으로 보는 뷰입니다.

- **S20 Navigation**은 **Render Settings** 옆 탭에 있습니다. 2D 맵에서 휠로 확대·축소하고 우클릭이나 휠 클릭으로 드래그합니다.
- 맵을 클릭해 웨이포인트를 추가하면 3D 공간에 같은 번호의 핀이 표시됩니다. **Heading**은 도착 방향을 지정합니다.
- **Door**는 검증된 문의 입구와 출구를 자동으로 지정하고 **Pick door**는 다른 문을 직접 지정합니다.
- **Drive**는 웨이포인트를 순서대로 주행하고 **Repeat test**는 **Round trips**에 설정한 만큼 왕복합니다. **Pause**로 정지하고 다시 **Drive**를 누르면 남은 웨이포인트부터 이어갑니다. **Drive settings**에서 속도와 도착 허용 오차를 조정합니다.
- **Set start**로 로봇을 재배치합니다. **Hold to jog**는 버튼을 누르는 동안 전진·후진·회전합니다.
- **Add obstacle**, **Remove scanned**로 장애물을 편집하고 **Add person**, **Add AGV**로 움직이는 장애물을 추가합니다. 편집은 현재 세션에 적용됩니다. **View options**의 **LiDAR scan**은 장애물에 닿은 점을 표시합니다.

가우시안 장면 USD와 주행 장면 USD는 Git LFS로 관리합니다. 위 Git 명령은 프로젝트 파일과 LFS 자산을 모두 받습니다.
