"""``roadvision-serve``: run the inference API with uvicorn.

Everything is configured with ``ROADVISION_SERVE_*`` environment variables (see
``roadvision.serve.settings``), e.g. in PowerShell::

    $env:ROADVISION_SERVE_MODEL = "models/onnx/colab_E2_yolo11n_dev50_640_continue/model.onnx"
    $env:ROADVISION_SERVE_CORS_ORIGINS = "http://localhost:5173"
    roadvision-serve

``roadvision-serve --check`` loads the model, prints what would be served and exits
(0 when a model is usable, 2 otherwise) without starting the server.
"""

from __future__ import annotations

import argparse
import json
import sys

from pydantic import ValidationError

from roadvision.serve.settings import ServeSettings
from roadvision.utils.log import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="roadvision-serve", description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="load the model and exit")
    args = parser.parse_args(argv)
    try:
        settings = ServeSettings()
    except ValidationError as exc:
        print(f"invalid ROADVISION_SERVE_* setting:\n{exc}", file=sys.stderr)
        return 2
    setup_logging(settings.log_level, settings.log_format)

    from roadvision.serve.app import _model_summary, create_app, load_model

    if args.check:
        state = load_model(settings)
        if not state.ready:
            print(f"not ready: {state.error}", file=sys.stderr)
            return 2
        print(json.dumps(_model_summary(state), indent=2))
        return 0

    import uvicorn

    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        proxy_headers=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
