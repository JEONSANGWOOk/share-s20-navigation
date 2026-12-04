from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": False})
try:
    import omni.timeline
    import omni.usd
    from isaacsim.core.rendering_manager import ViewportManager
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Usd, UsdGeom

    scene = Path(__file__).with_name("S20_navigation_follow.usdc")
    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Cannot open stage: {scene}")
    app.update()
    viewport = get_active_viewport()
    if viewport:
        stage = context.get_stage()
        scan = stage.GetPrimAtPath("/World/Scan")
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
        ).ComputeWorldBound(scan).ComputeAlignedRange()
        center = bounds.GetMidpoint()
        span = max(bounds.GetSize()[0], bounds.GetSize()[1])
        camera = "/OmniverseKit_Persp"
        viewport.camera_path = camera
        ViewportManager.set_camera_view(
            camera=camera,
            eye=[center[0] + .53 * span, center[1] - .7 * span, center[2] + 1.3 * span],
            target=list(center),
        )
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(True)
    print("S20 stage loaded and ready", flush=True)
    timeline.play()
    while app.is_running():
        app.update()
finally:
    app.close()
