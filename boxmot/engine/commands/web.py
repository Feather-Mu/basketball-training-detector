"""Launch the local model/video workbench."""

from pathlib import Path

import click


@click.command(help="Open a local workbench for models, videos, pose and CoMotion.")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=7860, show_default=True)
@click.option("--workspace", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=Path.cwd, help="Directory containing models/ and videos/.")
def web(host: str, port: int, workspace: Path) -> None:
    """Start the HTTP server in the selected Python environment."""
    try:
        import uvicorn

        from boxmot.engine.web.app import create_app
    except ImportError as exc:
        raise click.ClickException(
            "Web dependencies are missing. Install with `uv pip install fastapi uvicorn` "
            "or select the service extra with your existing torch profile."
        ) from exc
    click.echo(f"BoxMOT Workbench: http://{host}:{port}")
    uvicorn.run(create_app(workspace), host=host, port=port)
