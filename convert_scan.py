import asyncio
from pathlib import Path
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
try:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension("omni.kit.asset_converter")
    from omni.kit import asset_converter
    from omni.kit.async_engine import run_coroutine

    project = Path.home() / "Documents/SHARE/share-pointclouds-studio/Project_2026-12-01_13-48-47"
    src = next(project.glob("*_colorized_mesh01/glb/Model.glb"))
    dst = Path(__file__).parent / "scan.usd"
    context = asset_converter.AssetConverterContext()
    context.use_meter_as_world_unit = True
    context.ignore_materials = False
    task = asset_converter.get_instance().create_converter_task(str(src), str(dst), None, context)
    future = run_coroutine(task.wait_until_finished())
    while not future.done():
        app.update()
    if not future.result():
        raise RuntimeError(f"Conversion failed: {task.get_error_message()}")
    print(f"CONVERTED {dst}", flush=True)
finally:
    app.close()
