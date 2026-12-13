"""Web app: the dashboard page and the live service behind it."""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from driftwatch import config
from driftwatch.baseline import load
from driftwatch.engine import Engine
from driftwatch.live import Live

PAGE = config.ROOT / "driftwatch" / "static" / "index.html"
EVERY = 0.5  # seconds between events


class Faults(BaseModel):
    faults: list[Literal["misroute", "corrupt", "top_drop"]]


def create_app(live: Live) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        live.start()
        yield
        live.stop()

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/snapshot")
    def snapshot():
        return live.snapshot()

    @app.get("/events")
    def events():
        async def stream():
            while True:
                # In a thread: the lock is held while the detectors score a record.
                data = await asyncio.to_thread(live.snapshot)
                yield f"data: {json.dumps(data)}\n\n"
                await asyncio.sleep(EVERY)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/faults")
    def set_faults(body: Faults):
        live.set_faults(set(body.faults))
        return live.snapshot()

    @app.post("/reset")
    def reset():
        live.reset()
        return live.snapshot()

    return app


app = create_app(Live(Engine, load(config.ROOT / "baseline.json")))
