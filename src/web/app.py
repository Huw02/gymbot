from __future__ import annotations
import asyncio
import io
import json
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.analysis.exercise_config import available_exercises, load_exercise
from src.web.processor import FrameProcessor

_STATIC = Path(__file__).parent / "static"
_AUDIO  = Path("audio")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-download MediaPipe model so first connection isn't slow
    from src.pose.extractor import _ensure_model
    from src.analysis.exercise_config import load_settings
    settings = load_settings()
    complexity = settings.get("pose", {}).get("model_complexity", 1)
    await asyncio.get_event_loop().run_in_executor(
        None, _ensure_model, complexity, Path("models")
    )
    yield


app = FastAPI(title="GymBot", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


# ── Pages ──────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(_STATIC / "index.html")


@app.get("/studio")
async def studio():
    return FileResponse(_STATIC / "studio.html")


# ── REST ───────────────────────────────────────────────────────────────

@app.get("/api/exercises")
async def get_exercises():
    return {"exercises": available_exercises()}


@app.get("/api/exercise/{name}/rules")
async def get_rules(name: str):
    try:
        cfg = load_exercise(name)
    except FileNotFoundError:
        return JSONResponse({"error": "not found"}, status_code=404)
    rules = [
        {"name": k, "feedback": v.get("feedback", ""), "severity": v.get("severity", "info")}
        for k, v in cfg.get("form_rules", {}).items()
    ]
    return {"exercise": name, "rules": rules}


@app.get("/api/audio/{exercise}")
async def list_audio(exercise: str):
    clips: list[str] = []
    exercise_path = _AUDIO / exercise
    if exercise_path.is_dir():
        for ext in (".webm", ".wav", ".mp3", ".ogg"):
            for f in exercise_path.glob(f"*{ext}"):
                clips.append(f.stem)
    return {"exercise": exercise, "clips": clips}


@app.get("/api/audio/{exercise}/{rule_name}")
async def get_audio(exercise: str, rule_name: str):
    for ext in (".webm", ".wav", ".mp3", ".ogg"):
        path = _AUDIO / exercise / f"{rule_name}{ext}"
        if path.exists():
            return FileResponse(str(path))
    return JSONResponse({"error": "not found"}, status_code=404)


@app.post("/api/audio/{exercise}/{rule_name}")
async def upload_audio(exercise: str, rule_name: str, request: Request):
    data = await request.body()
    dest = _AUDIO / exercise
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{rule_name}.webm").write_bytes(data)
    return {"status": "saved"}


@app.delete("/api/audio/{exercise}/{rule_name}")
async def delete_audio(exercise: str, rule_name: str):
    for ext in (".webm", ".wav", ".mp3", ".ogg"):
        path = _AUDIO / exercise / f"{rule_name}{ext}"
        if path.exists():
            path.unlink()
            return {"status": "deleted"}
    return JSONResponse({"error": "not found"}, status_code=404)


@app.get("/api/audio/export")
async def export_audio():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for audio_file in sorted(_AUDIO.rglob("*")):
            if audio_file.is_file():
                zf.write(audio_file, audio_file.relative_to(_AUDIO.parent))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=voice_pack.zip"},
    )


# ── WebSocket ──────────────────────────────────────────────────────────

@app.websocket("/ws/{exercise}")
async def websocket_endpoint(websocket: WebSocket, exercise: str):
    await websocket.accept()

    loop = asyncio.get_event_loop()
    processor = FrameProcessor(exercise)

    try:
        while True:
            msg = await websocket.receive()
            if "text" in msg:
                cmd = json.loads(msg["text"])
                if cmd.get("action") == "toggle_skeleton":
                    processor.toggle_skeleton()
            elif "bytes" in msg:
                result = await loop.run_in_executor(None, processor.process, msg["bytes"])
                await websocket.send_text(json.dumps(result))
    except WebSocketDisconnect:
        pass
    finally:
        processor.close()
