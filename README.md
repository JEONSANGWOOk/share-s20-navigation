# SHARE S20 Navigation

SHARE S20 가우시안 스플래팅 장면에서 MoMa를 주행시키는 Isaac Sim 프로젝트입니다. Windows의 ROS 2 Jazzy, SLAM Toolbox, Nav2와 연결합니다.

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

## 조작

- **S20 Navigation**은 **Render Settings** 옆 탭에 있습니다. 2D 맵에서 휠로 확대·축소하고 우클릭이나 휠 클릭으로 드래그합니다.
- 맵을 클릭해 웨이포인트를 추가하면 3D 공간에 같은 번호의 핀이 표시됩니다. **Heading**은 도착 방향을 지정합니다.
- **Door**는 검증된 문의 입구와 출구를 자동으로 지정하고 **Pick door**는 다른 문을 직접 지정합니다.
- **Drive**는 한 번 주행하고 **Repeat test**는 **Round trips**에 설정한 만큼 왕복합니다. **Pause**로 정지합니다.
- **Add obstacle**, **Remove scanned**로 장애물을 편집합니다. 편집은 현재 세션에 적용됩니다. **View options**의 **LiDAR scan**은 장애물에 닿은 점을 표시합니다.

가우시안 장면 USD와 주행 장면 USD는 Git LFS로 관리합니다. 위 Git 명령은 프로젝트 파일과 LFS 자산을 모두 받습니다.
