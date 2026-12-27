"""Deploy the offline VISTA-Doc Gradio dashboard as a permanent HTTPS link on Modal.

CPU-only, no GPU, no HF_TOKEN, scales to zero when idle.
Uses the exact same `app.py` editorial design, locked light theme, and 924 cached responses.

Deploy:
  modal deploy scripts/deploy_dashboard.py
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("vistadoc-dashboard")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "python-stdnum==2.2",
        "pyjwt==2.15.1",
        "cryptography==51.0.1",
        "zxing-cpp==3.2.2",
        "pillow==13.0.0",
        "qrcode[pil]==8.3.1",
        "num2words==0.5.14",
        "pymupdf==2.3",
        "gradio==6.34.0",
        "plotly==7.3.0",
        "fastapi",
    )
    .add_local_file(ROOT / "app.py", remote_path="/app/app.py")
    .add_local_file(ROOT / "ui_data.py", remote_path="/app/ui_data.py")
    .add_local_file(ROOT / "README.md", remote_path="/app/README.md")
    .add_local_dir(ROOT / "vista", remote_path="/app/vista")
    .add_local_dir(ROOT / "eval", remote_path="/app/eval")
    .add_local_dir(ROOT / "data", remote_path="/app/data")
    .add_local_dir(ROOT / "docs", remote_path="/app/docs")
    .add_local_dir(ROOT / "results", remote_path="/app/results")
    .add_local_dir(ROOT / "outputs" / "cache", remote_path="/app/outputs/cache")
)


@app.function(
    image=image,
    cpu=1.0,
    memory=1024,
    scaledown_window=120,
    max_containers=2,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def serve():
    import os
    import sys

    from fastapi import FastAPI
    import gradio as gr

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    import app as dashboard

    demo = dashboard.build_app()
    web = FastAPI(title="VISTA-Doc")
    return gr.mount_gradio_app(
        web,
        demo,
        path="/",
        theme=dashboard._build_light_theme(),
        css=dashboard.CSS,
        head=dashboard.FORCE_LIGHT_HEAD,
        allowed_paths=["/app/data"],
    )
