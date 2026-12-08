"""Windows profile editor and ROS 2 connection console for robot operators."""
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from robot_operations import ROOT, hardware_command

EXAMPLE = ROOT / "moma-hardware.example.json"
FIELDS = (
    ("ros_domain_id", "ROS 도메인"),
    ("rmw_implementation", "ROS 미들웨어"),
    ("scan_topic", "LiDAR 토픽"),
    ("odom_topic", "오도메트리 토픽"),
    ("base_frame", "차체 TF 프레임"),
    ("odom_frame", "오도메트리 TF 프레임"),
    ("command_topic", "구동 입력 토픽"),
    ("command_type", "구동 메시지 타입"),
    ("urdf_file", "RViz2 모델 (URDF)"),
    ("length_m", "차체 길이 (m)"),
    ("width_m", "차체 폭 (m)"),
    ("max_linear_mps", "최대 전진 (m/s)"),
    ("max_angular_radps", "최대 회전 (rad/s)"),
)
TYPES = {
    "scan_topic": "sensor_msgs/msg/LaserScan",
    "odom_topic": "nav_msgs/msg/Odometry",
    "command_topic": ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped"),
}


class ConnectionWindow:
    def __init__(self, root):
        self.root = root
        self.defaults = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.variables = {key: tk.StringVar(value=value) for key, value in self.defaults.items()}
        self.profile = None
        self.events = queue.Queue()
        self.process = None
        self.closing = False
        self.probing = False
        self.topics = {}
        self.status = tk.StringVar(value="로봇의 ROS 도메인과 미들웨어를 맞춘 뒤 토픽을 검색하세요.")
        self.profile_name = tk.StringVar(value="MoMa 예시 프로필")
        self.setup_widgets()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.process_events)

    def setup_widgets(self):
        self.root.title("로봇 연결 및 운영")
        self.root.geometry("1130x700")
        self.root.minsize(870, 570)
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Malgun Gothic", 19, "bold"))
        style.configure("Subtitle.TLabel", font=("Malgun Gothic", 10))
        body = ttk.Frame(self.root, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="로봇 연결 및 운영", style="Title.TLabel").pack(anchor="w")
        ttk.Label(body, textvariable=self.profile_name, style="Subtitle.TLabel").pack(anchor="w", pady=(2, 10))
        toolbar = ttk.Frame(body)
        toolbar.pack(fill="x", pady=(0, 8))
        for label, command in (("프로필 열기", self.open_profile), ("다른 이름으로 저장", self.save_profile),
                               ("MoMa 예시", lambda: self.load_profile(EXAMPLE)),
                               ("M20 예시", lambda: self.load_profile(ROOT / "m20-hardware.example.json")),
                               ("ROS 토픽 검색", self.discover)):
            ttk.Button(toolbar, text=label, command=command).pack(side="left", padx=(0, 6))

        columns = ttk.PanedWindow(body, orient="horizontal")
        columns.pack(fill="both", expand=True)
        form = ttk.Labelframe(columns, text="로봇 인터페이스", padding=10)
        graph = ttk.Labelframe(columns, text="발견된 ROS 토픽", padding=10)
        columns.add(form, weight=1)
        columns.add(graph, weight=3)
        form.columnconfigure(1, weight=1)
        choices = {"rmw_implementation": ("rmw_fastrtps_cpp", "rmw_cyclonedds_cpp", "rmw_zenoh_cpp"),
                   "command_type": ("Twist", "TwistStamped")}
        for row, (key, label) in enumerate(FIELDS):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
            if key in choices:
                widget = ttk.Combobox(form, textvariable=self.variables[key], values=choices[key], state="readonly")
            else:
                widget = ttk.Entry(form, textvariable=self.variables[key])
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            if key == "urdf_file":
                ttk.Button(form, text="찾기", command=self.choose_urdf).grid(row=row, column=2, padx=(5, 0))
        self.table = ttk.Treeview(graph, columns=("topic", "type", "pub", "sub"), show="headings", selectmode="browse")
        scrollbar = ttk.Scrollbar(graph, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        for column, heading, width in (("topic", "토픽", 200), ("type", "메시지 타입", 220),
                                       ("pub", "발행", 48), ("sub", "구독", 48)):
            self.table.heading(column, text=heading)
            self.table.column(column, width=width, stretch=column in {"topic", "type"})
        graph.columnconfigure(0, weight=1)
        graph.rowconfigure(0, weight=1)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        mapping = ttk.Frame(graph)
        mapping.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        for key, text in (("scan_topic", "LiDAR 연결"), ("odom_topic", "오도메트리 연결"), ("command_topic", "구동 연결")):
            ttk.Button(mapping, text=text, command=lambda role=key: self.assign_topic(role)).pack(side="left", padx=(0, 6))

        run = ttk.Frame(body)
        run.pack(fill="x", pady=(10, 4))
        ttk.Button(run, text="RViz2 모니터링", command=lambda: self.launch(False)).pack(side="left", padx=(0, 6))
        ttk.Button(run, text="실기 Nav2 시작", command=lambda: self.launch(True)).pack(side="left", padx=(0, 6))
        ttk.Button(run, text="운영 종료", command=self.stop).pack(side="left")
        ttk.Label(body, textvariable=self.status, wraplength=985).pack(fill="x", pady=(2, 6))
        self.log = tk.Text(body, height=5, state="disabled", wrap="word")
        self.log.pack(fill="x")

    def config(self):
        result = {}
        for key, default in self.defaults.items():
            value = self.variables[key].get().strip()
            result[key] = type(default)(value)
        return result

    def choose_urdf(self):
        filename = filedialog.askopenfilename(filetypes=[("URDF", "*.urdf")])
        if filename:
            self.variables["urdf_file"].set(filename)

    def open_profile(self):
        filename = filedialog.askopenfilename(filetypes=[("로봇 프로필", "*.json")])
        if filename:
            self.load_profile(Path(filename))

    def load_profile(self, path):
        try:
            values = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(values, dict) or values.keys() - self.defaults.keys():
                raise ValueError("지원하지 않는 프로필 항목이 있습니다.")
            if values.get("urdf_file"):
                urdf = path.parent / values["urdf_file"]
                if urdf.is_file():
                    values["urdf_file"] = str(urdf.resolve())
            for key, value in (self.defaults | values).items():
                self.variables[key].set(value)
            self.profile = path
            self.profile_name.set(path.name)
        except (OSError, ValueError) as error:
            messagebox.showerror("프로필 열기", str(error))

    def save_profile(self):
        filename = filedialog.asksaveasfilename(defaultextension=".json", initialfile="moma-hardware.local.json",
                                                filetypes=[("로봇 프로필", "*.json")])
        if filename:
            try:
                self.profile = Path(filename)
                self.profile.write_text(json.dumps(self.config(), indent=2) + "\n", encoding="utf-8")
                self.profile_name.set(self.profile.name)
                self.status.set(f"프로필 저장 완료 · {self.profile}")
            except (OSError, ValueError) as error:
                messagebox.showerror("프로필 저장", str(error))

    def discover(self):
        if self.probing:
            return
        try:
            config = self.config()
        except ValueError as error:
            self.status.set(str(error))
            return
        self.probing = True
        self.status.set("ROS 토픽을 검색하고 있습니다.")
        threading.Thread(target=self.discovery_worker, args=(config,), daemon=True).start()

    def discovery_worker(self, config):
        try:
            with tempfile.TemporaryDirectory(prefix="s20-probe-") as directory:
                profile = Path(directory) / "robot.json"
                profile.write_text(json.dumps(config), encoding="utf-8")
                result = subprocess.run(hardware_command(profile, "--probe"), cwd=ROOT,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                                        check=True, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
                self.events.put(("topics", json.loads(result.stdout.splitlines()[-1])))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", None) or str(error)
            self.events.put(("probe_error", detail.strip()))

    def display_topics(self, topics):
        self.table.delete(*self.table.get_children())
        self.topics = {topic["topic"]: topic for topic in topics}
        for topic in topics:
            self.table.insert("", "end", iid=topic["topic"], values=(
                topic["topic"], ", ".join(topic["types"]), topic["publishers"], topic["subscribers"]))
        linked = []
        for key, label in (("scan_topic", "LiDAR"), ("odom_topic", "오도메트리")):
            topic = self.topics.get(self.variables[key].get())
            linked.append(f"{label} {'수신 가능' if topic and topic['publishers'] and TYPES[key] in topic['types'] else '미발견'}")
        self.status.set(f"{len(topics)}개 토픽 · " + " · ".join(linked))

    def assign_topic(self, role):
        selected = self.table.selection()
        if not selected:
            self.status.set("연결할 토픽을 선택하세요.")
            return
        topic = self.topics[selected[0]]
        allowed = TYPES[role] if role == "command_topic" else (TYPES[role],)
        matching = next((kind for kind in allowed if kind in topic["types"]), None)
        if matching is None:
            self.status.set("선택한 토픽의 ROS 메시지 타입이 이 연결 항목과 다릅니다.")
            return
        self.variables[role].set(topic["topic"])
        if role == "command_topic":
            self.variables["command_type"].set(matching.rsplit("/", 1)[-1])
        self.status.set(f"연결 항목에 {topic['topic']}을 지정했습니다.")

    def launch(self, motion):
        if self.process is not None:
            self.status.set("현재 운영을 종료한 뒤 새 프로필을 실행하세요.")
            return
        try:
            config = self.config()
            if motion and not config["command_topic"]:
                raise ValueError("실기 구동을 시작하려면 드라이버의 구동 입력 토픽을 지정하세요.")
            self.run_directory = tempfile.TemporaryDirectory(prefix="s20-hardware-")
            profile = Path(self.run_directory.name) / "robot.json"
            profile.write_text(json.dumps(config), encoding="utf-8")
            flags = ("--enable-motion",) if motion else ()
            self.process = subprocess.Popen(hardware_command(profile, *flags), cwd=ROOT, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            self.status.set("실기 Nav2를 시작했습니다." if motion else "구동 출력 없이 RViz2 모니터링을 시작했습니다.")
            threading.Thread(target=self.read_process, args=(self.process,), daemon=True).start()
        except (OSError, ValueError, RuntimeError) as error:
            self.status.set(str(error))

    def read_process(self, process):
        with process.stdout:
            for line in process.stdout:
                self.events.put(("log", line))
        self.events.put(("exit", process.wait()))

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
            self.status.set("운영 종료를 요청했습니다.")

    def close(self):
        if self.process is not None:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def process_events(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == "topics":
                self.probing = False
                self.display_topics(value)
            elif kind == "probe_error":
                self.probing = False
                self.status.set(f"토픽 검색 실패 · {value}")
            elif kind == "exit":
                self.process = None
                self.run_directory.cleanup()
                self.status.set(f"운영 종료 · 종료 코드 {value}")
                if self.closing:
                    self.root.destroy()
                    return
            else:
                self.log.configure(state="normal")
                self.log.insert("end", value)
                self.log.see("end")
                self.log.configure(state="disabled")
        self.root.after(100, self.process_events)


def show_gui():
    root = tk.Tk()
    window = ConnectionWindow(root)
    if os.environ.get("S20_TEST_CONNECTION_GUI") == "1":
        window.display_topics([{"topic": "/test/scan", "types": [TYPES["scan_topic"]],
                                "publishers": 1, "subscribers": 0}])
        window.table.selection_set("/test/scan")
        window.assign_topic("scan_topic")
        assert window.config()["scan_topic"] == "/test/scan"
        print("GUI profile fields and discovered topic assignment verified.", flush=True)
        root.after(100, root.destroy)
    root.mainloop()


if __name__ == "__main__":
    show_gui()
