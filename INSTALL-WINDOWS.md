# 다른 PC에서 S20 Navigation 설치

이 저장소는 Windows x64에서 **Isaac Sim 6.2.0**과 **ROS 2 Jazzy**를 사용합니다. ROS 2, Nav2, SLAM Toolbox, Zenoh는 프로젝트 안의 Pixi 환경에 설치됩니다. 준비할 PC의 GPU와 드라이버는 NVIDIA의 요구 사항표를 확인하세요. [Isaac Sim 6.2.0 요구 사항](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)

## 1. 설치 파일 받기

| 항목 | 받을 파일 및 설치 |
| --- | --- |
| Git for Windows x64 + Git LFS | Git Windows x64 Setup을 실행한 후 `git --version`과 `git lfs version`을 확인합니다. LFS가 빠져 있다면 별도로 설치합니다. [Git for Windows](https://git-scm.com/download/win) · [Git LFS](https://git-lfs.com/) |
| Python 3.12 x64 | 이 PC에서 사용한 3.12.10의 **Windows installer (64-bit)**를 설치하는 경우 **Add python.exe to PATH**를 선택합니다. [Python 3.12.10](https://www.python.org/downloads/release/python-31210/) |
| Pixi x64 | 공식 Windows 설치 파일을 사용하거나 PowerShell에서 `winget install --id prefix-dev.pixi -e`를 실행합니다. 이 프로젝트에서 사용한 Pixi는 0.85.0입니다. [Pixi 설치](https://pixi.prefix.dev/latest/installation/) |
| Isaac Sim 6.2.0 Windows Standalone | `isaac-sim-standalone-6.2.0-windows-x86_64.zip`을 내려받아 예를 들어 `C:\isaacsim`에 풉니다. 압축을 푼 폴더에서 `post_install.bat`를 한 번 실행합니다. [다운로드](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html) · [Windows 설치 절차](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html) |
| NVIDIA 드라이버 및 Microsoft C++ 런타임 | GPU와 Isaac Sim 요구 사항에 맞는 NVIDIA 드라이버를 설치합니다. C++ 런타임이 없거나 오래된 버전 경고가 나오면 Microsoft의 `vc_redist.x64.exe`를 설치합니다. [NVIDIA 드라이버](https://www.nvidia.com/Download/index.aspx) · [Microsoft 런타임](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist#latest-supported-redistributable-version) |

Isaac Sim ZIP은 약 10GB입니다. 압축 파일과 설치 폴더를 함께 보관할 여유를 확보하세요. NVIDIA는 빠른 설치 기준으로 여유 공간 50GB를 안내합니다. [NVIDIA Quick Install](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/quick-install.html)

## 2. 프로젝트 받기

새 PowerShell을 열고 실행합니다. 저장소가 비공개이므로 접근 권한이 있는 GitHub 계정으로 인증해야 합니다.

```powershell
git lfs install
git clone https://github.com/JEONSANGWOOk/share-s20-navigation.git
cd share-s20-navigation
```

## 3. 환경 구성 및 시작

`-IsaacDir`에는 `python.bat`가 들어 있는 실제 Isaac Sim 폴더를 지정합니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Setup-S20-Windows.ps1 -IsaacDir 'C:\isaacsim' -Launch
```

스크립트는 장면 파일을 Git LFS로 받고, `pixi.lock`에 고정된 ROS 2 환경을 설치한 뒤 Isaac Sim과 Nav2를 시작합니다. 첫 실행에는 인터넷과 설치 시간이 필요합니다. 준비 상태만 확인하려면 `-Launch` 대신 `-CheckOnly`를 사용하세요.

설치를 마친 뒤에는 같은 PowerShell에서 아래 두 줄로 다시 실행할 수 있습니다.

```powershell
$env:ISAAC_DIR = 'C:\isaacsim'
.\Start-S20-SLAM-Nav2.bat
```

Isaac Sim의 **Render Settings** 옆 **S20 Navigation** 탭에서 2D 지도가 올라오면 **Door**와 **Drive**로 주행을 확인할 수 있습니다. ROS 2와 Nav2 시작 기록은 프로젝트의 `nav2.log`에 남습니다.

## 오류 확인

- 맵 USD가 수백 바이트라면 Git LFS 포인터만 받은 상태입니다. 저장소에서 `git lfs pull`을 실행하세요.
- `python` 또는 `pixi`가 인식되지 않으면 PATH를 확인하고 새 PowerShell을 여세요.
- Isaac Sim 설치 경로를 찾지 못하면 `-IsaacDir`에 `python.bat`가 들어 있는 폴더를 지정하세요.
- Nav2가 시작되지 않으면 같은 PC에서 실행 중인 다른 S20 Navigation 창을 닫고 `nav2.log`의 오류를 확인하세요.
