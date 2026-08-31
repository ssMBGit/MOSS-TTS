from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import soundfile as sf
from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from moss_tts_delay.llama_cpp import LlamaCppPipeline, PipelineConfig
from moss_tts_delay.llama_cpp._constants import SAMPLE_RATE


APP_NAME = "Voice Cloner"
APP_ROOT = Path(__file__).resolve().parent
MOSS_ROOT = APP_ROOT.parent
CONFIG_PATH = MOSS_ROOT / "configs" / "llama_cpp" / "cpu-only.yaml"
OUTPUT_DIR = APP_ROOT / "outputs"
REFERENCE_DIR = APP_ROOT / "references"
STATE_DIR = APP_ROOT / "state"
REFERENCES_FILE = STATE_DIR / "references.json"
JOBS_FILE = STATE_DIR / "jobs.json"
USERS_FILE = STATE_DIR / "users.json"
SESSIONS_FILE = STATE_DIR / "sessions.json"
ADMIN_PASSWORD_FILE = STATE_DIR / "admin-password.txt"
MAX_CHARS_PER_CHUNK = int(os.getenv("MAX_CHARS_PER_CHUNK", "500"))
DEFAULT_MAX_NEW_TOKENS = 512
MAX_NEW_TOKENS = 1024
PAUSE_TAG_RE = re.compile(r"\[\s*pause\s+([0-9]+(?:\.[0-9]+)?)\s*s?\s*\]", re.IGNORECASE)
MAX_PAUSE_SECONDS = 30.0
EXACT_PAUSE_MODE = os.getenv("EXACT_PAUSE_MODE", "").lower() in {"1", "true", "yes", "on"}
MAX_PAUSE_SEGMENT_TOKENS = int(os.getenv("MAX_PAUSE_SEGMENT_TOKENS", "48"))

for directory in (OUTPUT_DIR, REFERENCE_DIR, STATE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=APP_NAME, description="Queued MOSS TTS generation with accounts and stored references.")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

pipeline: LlamaCppPipeline | None = None
pipeline_lock = asyncio.Lock()
state_lock = asyncio.Lock()
job_queue: asyncio.Queue[str] = asyncio.Queue()
references: dict[str, dict[str, Any]] = {}
jobs: dict[str, dict[str, Any]] = {}
users: dict[str, dict[str, Any]] = {}
sessions: dict[str, dict[str, Any]] = {}

GUIDELINES = [
    "Put the exact words to speak in Speech text.",
    "Long text is split automatically into chunks before being queued.",
    "Use the Direction field for style, for example: calm, dramatic, whispered, urgent.",
    "Use punctuation and paragraph breaks to guide pacing.",
    "Store reusable reference audio with a clear name, then select it by name or use its ID from the API.",
    "Short, clean reference clips usually clone better than noisy or heavily processed audio.",
    "Jobs are processed one at a time in one shared server queue.",
    "Completed jobs expose a WAV preview and download URL.",
]


class JobRequest(BaseModel):
    text: str = Field(..., min_length=1)
    reference_id: str | None = None
    reference_name: str | None = None
    instruction: str | None = None
    language: str | None = "en"
    quality: str | None = None
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=128, le=MAX_NEW_TOKENS)


class UserCreateRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=8, max_length=256)
    is_admin: bool = False


class UserUpdateRequest(BaseModel):
    password: str | None = Field(default=None, min_length=8, max_length=256)
    is_admin: bool | None = None


def now() -> float:
    return time.time()


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    tmp.replace(path)


def save_references() -> None:
    write_json(REFERENCES_FILE, references)


def save_jobs() -> None:
    write_json(JOBS_FILE, jobs)


def save_users() -> None:
    write_json(USERS_FILE, users)


def save_sessions() -> None:
    write_json(SESSIONS_FILE, sessions)


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 200_000)
    return salt, base64.b64encode(digest).decode("ascii")


def verify_password(password: str, user: dict[str, Any]) -> bool:
    _, digest = hash_password(password, user["salt"])
    return hmac.compare_digest(digest, user["password_hash"])


def clean_username(username: str) -> str:
    value = username.strip().lower()
    if not value or not all(ch.isalnum() or ch in "._-" for ch in value):
        raise HTTPException(status_code=400, detail="Username may contain letters, numbers, dot, dash, or underscore.")
    return value


def create_user(username: str, password: str, is_admin: bool = False) -> dict[str, Any]:
    username = clean_username(username)
    if username in users:
        raise HTTPException(status_code=409, detail="User already exists.")
    salt, digest = hash_password(password)
    user = {
        "username": username,
        "salt": salt,
        "password_hash": digest,
        "is_admin": bool(is_admin),
        "created_at": now(),
    }
    users[username] = user
    save_users()
    return public_user(user)


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {"username": user["username"], "is_admin": bool(user.get("is_admin")), "created_at": user.get("created_at")}


def make_session(username: str) -> str:
    token = secrets.token_urlsafe(32)
    sessions[token] = {"username": username, "created_at": now()}
    save_sessions()
    return token


def prune_sessions() -> None:
    changed = False
    for token, session in list(sessions.items()):
        username = session.get("username") if isinstance(session, dict) else None
        if username not in users:
            sessions.pop(token, None)
            changed = True
    if changed:
        save_sessions()


def current_user(mbvc_session: Annotated[str | None, Cookie()] = None) -> dict[str, Any]:
    if not mbvc_session or mbvc_session not in sessions:
        raise HTTPException(status_code=401, detail="Login required.")
    username = sessions[mbvc_session]["username"]
    user = users.get(username)
    if not user:
        raise HTTPException(status_code=401, detail="Login required.")
    return user


def optional_user(mbvc_session: Annotated[str | None, Cookie()] = None) -> dict[str, Any] | None:
    if not mbvc_session:
        return None
    session = sessions.get(mbvc_session)
    username = session.get("username") if session else None
    return users.get(username) if username else None


def require_admin(user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    if not user.get("is_admin"):
        raise HTTPException(status_code=403, detail="Admin required.")
    return user


def can_access(item: dict[str, Any], user: dict[str, Any]) -> bool:
    return bool(user.get("is_admin")) or item.get("owner") == user["username"]


def visible_items(items: dict[str, dict[str, Any]], user: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in items.values() if can_access(item, user)]


def split_text(text: str, paragraphs_per_chunk: int = 99, max_chars_per_chunk: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    paragraphs = [part.strip() for part in text.replace("\r\n", "\n").split("\n\n") if part.strip()]
    if not paragraphs:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_len = 0

    for paragraph in paragraphs:
        if len(paragraph) > max_chars_per_chunk:
            flush()
            pieces = paragraph.replace(". ", ".\n").replace("? ", "?\n").replace("! ", "!\n").splitlines()
            buf: list[str] = []
            buf_len = 0
            for sentence in [item.strip() for item in pieces if item.strip()]:
                if buf and buf_len + len(sentence) + 1 > max_chars_per_chunk:
                    chunks.append(" ".join(buf).strip())
                    buf = []
                    buf_len = 0
                buf.append(sentence)
                buf_len += len(sentence) + 1
            if buf:
                chunks.append(" ".join(buf).strip())
            continue
        projected = current_len + len(paragraph) + (2 if current else 0)
        if current and (len(current) >= paragraphs_per_chunk or projected > max_chars_per_chunk):
            flush()
        current.append(paragraph)
        current_len += len(paragraph) + (2 if current_len else 0)
    flush()
    return chunks


def parse_speech_segments(text: str) -> list[tuple[str, str | float]]:
    segments: list[tuple[str, str | float]] = []
    cursor = 0
    for match in PAUSE_TAG_RE.finditer(text):
        before = text[cursor:match.start()].strip()
        if before:
            segments.append(("text", before))
        seconds = min(float(match.group(1)), MAX_PAUSE_SECONDS)
        if seconds > 0:
            segments.append(("pause", seconds))
        cursor = match.end()
    after = text[cursor:].strip()
    if after:
        segments.append(("text", after))
    return segments


def strip_pause_tags(text: str) -> str:
    return PAUSE_TAG_RE.sub(" ", text).strip()


def normalize_speech_text(text: str) -> str:
    text = strip_pause_tags(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def silence_for_pause(seconds: float, template: np.ndarray | None) -> np.ndarray:
    samples = max(0, int(round(seconds * SAMPLE_RATE)))
    if template is None:
        return np.zeros(samples, dtype=np.float32)
    return np.zeros((samples, *template.shape[1:]), dtype=template.dtype)


def waveform_channels(waveform: np.ndarray) -> int:
    if waveform.ndim == 1:
        return 1
    return int(waveform.shape[1])


def write_silence(handle: sf.SoundFile, seconds: float, channels: int) -> None:
    samples = max(0, int(round(seconds * SAMPLE_RATE)))
    if samples <= 0:
        return
    if channels == 1:
        handle.write(np.zeros(samples, dtype=np.float32))
    else:
        handle.write(np.zeros((samples, channels), dtype=np.float32))


def parsed_text_token_count(model: LlamaCppPipeline, text: str) -> int:
    for owner_name in ("tokenizer", "_tokenizer", "llama", "_llama", "model", "_model"):
        owner = getattr(model, owner_name, None)
        if owner is None:
            continue
        for method_name in ("encode", "tokenize"):
            method = getattr(owner, method_name, None)
            if method is None:
                continue
            try:
                tokens = method(text)
            except TypeError:
                try:
                    tokens = method(text.encode("utf-8"))
                except Exception:
                    continue
            except Exception:
                continue
            try:
                return len(tokens)
            except TypeError:
                continue
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def max_new_tokens_for_segment(
    model: LlamaCppPipeline,
    text: str,
    job_max_new_tokens: int,
    has_pause_tags: bool,
) -> int:
    if not has_pause_tags:
        return job_max_new_tokens
    text_tokens = parsed_text_token_count(model, text)
    estimated = text_tokens * 2 + 16
    capped = max(24, min(job_max_new_tokens, MAX_PAUSE_SEGMENT_TOKENS, estimated))
    print(
        f"pause segment: text_tokens={text_tokens} max_new_tokens={capped} text={text[:80]!r}",
        flush=True,
    )
    return capped


def write_waveform_for_job(
    model: LlamaCppPipeline,
    job: dict[str, Any],
    ref_path: Path | None,
    output_path: Path,
) -> None:
    has_pause_tags = bool(PAUSE_TAG_RE.search(job["text"]))
    job_max_new_tokens = int(job.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
    if not EXACT_PAUSE_MODE:
        text = strip_pause_tags(job["text"])
        if not text:
            raise RuntimeError("Speech text is empty after removing pause tags.")
        temp_path = output_path.with_name(f".{output_path.name}.tmp")
        temp_path.unlink(missing_ok=True)
        try:
            waveform = np.asarray(
                model.generate(
                    text,
                    str(ref_path) if ref_path else None,
                    job.get("instruction") or None,
                    None,
                    job.get("quality") or None,
                    job.get("language") or None,
                    job_max_new_tokens,
                )
            )
            if not waveform.size:
                raise RuntimeError("Generated audio was empty.")
            sf.write(temp_path, waveform, SAMPLE_RATE, format="WAV")
            temp_path.replace(output_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        return

    segments = parse_speech_segments(job["text"])
    if not segments:
        raise RuntimeError("Speech text is empty after removing pause tags.")

    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    temp_path.unlink(missing_ok=True)
    handle: sf.SoundFile | None = None
    channels: int | None = None
    pending_pause = 0.0
    wrote_audio = False

    try:
        for kind, value in segments:
            if kind == "pause":
                pending_pause += float(value)
                continue
            waveform = np.asarray(
                model.generate(
                    str(value),
                    str(ref_path) if ref_path else None,
                    job.get("instruction") or None,
                    None,
                    job.get("quality") or None,
                    job.get("language") or None,
                    max_new_tokens_for_segment(model, str(value), job_max_new_tokens, has_pause_tags),
                )
            )
            if not waveform.size:
                continue
            if handle is None:
                channels = waveform_channels(waveform)
                handle = sf.SoundFile(
                    temp_path,
                    mode="w",
                    samplerate=SAMPLE_RATE,
                    channels=channels,
                    format="WAV",
                )
            if pending_pause:
                write_silence(handle, pending_pause, channels or 1)
                pending_pause = 0.0
            handle.write(waveform)
            wrote_audio = True
            del waveform

        if handle is not None and pending_pause:
            write_silence(handle, pending_pause, channels or 1)

        if not wrote_audio:
            raise RuntimeError("Speech text is empty after removing pause tags.")
    except Exception:
        if handle is not None:
            handle.close()
        temp_path.unlink(missing_ok=True)
        raise
    else:
        if handle is not None:
            handle.close()
        temp_path.replace(output_path)

    temp_path.unlink(missing_ok=True)


def get_pipeline() -> LlamaCppPipeline:
    global pipeline
    if pipeline is None:
        if not CONFIG_PATH.exists():
            raise RuntimeError(f"Missing config: {CONFIG_PATH}")
        pipeline = LlamaCppPipeline(PipelineConfig.from_yaml(CONFIG_PATH))
    return pipeline


def resolve_reference(reference_id: str | None, reference_name: str | None, user: dict[str, Any]) -> dict[str, Any] | None:
    if reference_id:
        ref = references.get(reference_id)
        if not ref or not can_access(ref, user):
            raise HTTPException(status_code=404, detail=f"Unknown reference_id: {reference_id}")
        return ref
    if reference_name:
        matches = [
            ref for ref in visible_items(references, user)
            if ref["name"].lower() == reference_name.lower()
        ]
        if not matches:
            raise HTTPException(status_code=404, detail=f"Unknown reference_name: {reference_name}")
        if len(matches) > 1:
            raise HTTPException(status_code=409, detail="Reference name is not unique; use reference_id.")
        return matches[0]
    return None


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    item = dict(job)
    output_file = item.get("output_file")
    if output_file:
        item["url"] = f"/outputs/{output_file}"
        item["download_url"] = f"/api/jobs/{item['id']}/audio"
    batch_output_file = item.get("batch_output_file")
    if batch_output_file and item.get("batch_id"):
        item["batch_url"] = f"/outputs/{batch_output_file}"
        item["batch_download_url"] = f"/api/batches/{item['batch_id']}/audio"
    return item


def slugify(value: str, fallback: str = "voice") -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "-", value.strip().lower()).strip("-")
    return (value or fallback)[:64].strip("-") or fallback


def output_filename_for_job(job: dict[str, Any]) -> str:
    ref = slugify(job.get("reference_name") or "no-reference", "voice")
    text = slugify(job.get("text") or "speech", "speech")
    chunk = ""
    if int(job.get("chunk_count") or 1) > 1:
        chunk = f"-chunk-{int(job.get('chunk_index') or 1):02d}-of-{int(job.get('chunk_count') or 1):02d}"
    return f"{ref}{chunk}-{text}-{job['id'][:8]}.wav"


def output_filename_for_batch(batch_jobs: list[dict[str, Any]]) -> str:
    first = sorted(batch_jobs, key=lambda item: int(item.get("chunk_index") or 0))[0]
    ref = slugify(first.get("reference_name") or "no-reference", "voice")
    text = slugify(first.get("text") or "speech", "speech")
    return f"{ref}-combined-{text}-{str(first.get('batch_id'))[:8]}.wav"


def stitch_completed_batch(batch_id: str | None) -> str | None:
    if not batch_id:
        return None
    batch_jobs = [
        job for job in jobs.values()
        if job.get("batch_id") == batch_id and int(job.get("chunk_count") or 1) > 1
    ]
    if not batch_jobs:
        return None
    expected = int(batch_jobs[0].get("chunk_count") or len(batch_jobs))
    if len(batch_jobs) != expected:
        return None
    if any(job.get("status") != "completed" or not job.get("output_file") for job in batch_jobs):
        return None

    batch_jobs.sort(key=lambda item: int(item.get("chunk_index") or 0))
    output_name = output_filename_for_batch(batch_jobs)
    output_path = OUTPUT_DIR / output_name
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    temp_path.unlink(missing_ok=True)

    out_handle: sf.SoundFile | None = None
    try:
        for job in batch_jobs:
            chunk_path = OUTPUT_DIR / job["output_file"]
            if not chunk_path.exists():
                return None
            with sf.SoundFile(chunk_path) as in_handle:
                if out_handle is None:
                    out_handle = sf.SoundFile(
                        temp_path,
                        mode="w",
                        samplerate=in_handle.samplerate,
                        channels=in_handle.channels,
                        format="WAV",
                    )
                elif in_handle.samplerate != out_handle.samplerate or in_handle.channels != out_handle.channels:
                    raise RuntimeError("Cannot stitch chunks with different audio formats.")
                while True:
                    block = in_handle.read(65536, dtype="float32")
                    if len(block) == 0:
                        break
                    out_handle.write(block)
        if out_handle is None:
            return None
    except Exception:
        if out_handle is not None:
            out_handle.close()
        temp_path.unlink(missing_ok=True)
        raise
    else:
        out_handle.close()
        temp_path.replace(output_path)

    completed_at = now()
    for job in batch_jobs:
        job["batch_output_file"] = output_name
        job["batch_completed_at"] = completed_at
    return output_name


async def enqueue_job(job_id: str) -> None:
    await job_queue.put(job_id)


async def create_jobs_from_text(payload: JobRequest, user: dict[str, Any]) -> list[dict[str, Any]]:
    text = normalize_speech_text(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="Speech text is required.")
    ref = resolve_reference(payload.reference_id, payload.reference_name, user)
    chunks = split_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Speech text is required.")
    created: list[dict[str, Any]] = []
    batch_id = uuid.uuid4().hex if len(chunks) > 1 else None
    async with state_lock:
        for index, chunk in enumerate(chunks, start=1):
            job_id = uuid.uuid4().hex
            instruction = payload.instruction.strip() if payload.instruction else None
            job = {
                "id": job_id,
                "owner": user["username"],
                "status": "queued",
                "text": chunk,
                "instruction": instruction,
                "language": payload.language.strip() if payload.language else None,
                "quality": payload.quality.strip() if payload.quality else None,
                "max_new_tokens": max(128, min(int(payload.max_new_tokens), MAX_NEW_TOKENS)),
                "reference_id": ref["id"] if ref else None,
                "reference_name": ref["name"] if ref else None,
                "batch_id": batch_id,
                "chunk_index": index,
                "chunk_count": len(chunks),
                "created_at": now(),
                "started_at": None,
                "completed_at": None,
                "output_file": None,
                "error": None,
            }
            jobs[job_id] = job
            created.append(public_job(job))
        save_jobs()
        for job in created:
            await enqueue_job(job["id"])
    return created


async def job_worker() -> None:
    while True:
        job_id = await job_queue.get()
        try:
            async with state_lock:
                job = jobs.get(job_id)
                if not job or job.get("status") != "queued":
                    continue
                job["status"] = "running"
                job["started_at"] = now()
                save_jobs()
            ref_path = None
            if job.get("reference_id"):
                ref = references.get(job["reference_id"])
                if not ref:
                    raise RuntimeError(f"Reference no longer exists: {job['reference_id']}")
                ref_path = REFERENCE_DIR / ref["filename"]
            output_path = OUTPUT_DIR / output_filename_for_job(job)
            async with pipeline_lock:
                model = await asyncio.to_thread(get_pipeline)
                await asyncio.to_thread(write_waveform_for_job, model, job, ref_path, output_path)
            async with state_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "completed"
                    jobs[job_id]["completed_at"] = now()
                    jobs[job_id]["output_file"] = output_path.name
                    jobs[job_id]["error"] = None
                    stitch_completed_batch(jobs[job_id].get("batch_id"))
                    save_jobs()
        except Exception as exc:
            async with state_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "failed"
                    jobs[job_id]["completed_at"] = now()
                    jobs[job_id]["error"] = str(exc)
                    save_jobs()
        finally:
            job_queue.task_done()


def migrate_state() -> None:
    if not users:
        password = secrets.token_urlsafe(18)
        salt, digest = hash_password(password)
        users["admin"] = {
            "username": "admin",
            "salt": salt,
            "password_hash": digest,
            "is_admin": True,
            "created_at": now(),
        }
        save_users()
        ADMIN_PASSWORD_FILE.write_text(f"admin\n{password}\n", encoding="utf-8")
        ADMIN_PASSWORD_FILE.chmod(0o600)
    changed_refs = False
    for ref in references.values():
        if "owner" not in ref:
            ref["owner"] = "admin"
            changed_refs = True
    if changed_refs:
        save_references()
    changed_jobs = False
    for job in jobs.values():
        if "owner" not in job:
            job["owner"] = "admin"
            if job.get("status") in {"queued", "running"}:
                job["status"] = "failed"
                job["completed_at"] = now()
                job["error"] = "Legacy job stopped during app upgrade; queue it again to use automatic splitting."
            changed_jobs = True
    if changed_jobs:
        save_jobs()


def replace_oversized_pending_jobs() -> None:
    changed = False
    for job in list(jobs.values()):
        if job.get("status") not in {"queued", "running"}:
            continue
        text = (job.get("text") or "").strip()
        if not text:
            continue
        if int(job.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS) > DEFAULT_MAX_NEW_TOKENS:
            job["max_new_tokens"] = DEFAULT_MAX_NEW_TOKENS
            changed = True
        chunks = split_text(text)
        if len(chunks) <= 1:
            continue
        original_id = job["id"]
        batch_id = job.get("batch_id") or uuid.uuid4().hex
        base_instruction = job.get("instruction")
        created_at = now()
        job["status"] = "failed"
        job["completed_at"] = created_at
        job["error"] = "Replaced by shorter chunk jobs after queue upgrade."
        changed = True
        for index, chunk in enumerate(chunks, start=1):
            job_id = uuid.uuid4().hex
            jobs[job_id] = {
                **job,
                "id": job_id,
                "status": "queued",
                "text": chunk,
                "instruction": base_instruction,
                "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                "batch_id": batch_id,
                "chunk_index": index,
                "chunk_count": len(chunks),
                "created_at": created_at + (index / 1000),
                "started_at": None,
                "completed_at": None,
                "output_file": None,
                "error": None,
                "replaced_job_id": original_id,
            }
    if changed:
        save_jobs()


def stitch_ready_batches() -> bool:
    changed = False
    for batch_id in sorted({job.get("batch_id") for job in jobs.values() if job.get("batch_id")}):
        if stitch_completed_batch(str(batch_id)):
            changed = True
    return changed


@app.on_event("startup")
async def startup() -> None:
    references.update(read_json(REFERENCES_FILE, {}))
    jobs.update(read_json(JOBS_FILE, {}))
    users.update(read_json(USERS_FILE, {}))
    sessions.update(read_json(SESSIONS_FILE, {}))
    migrate_state()
    prune_sessions()
    replace_oversized_pending_jobs()
    stitch_ready_batches()
    for job_id, job in sorted(jobs.items(), key=lambda item: item[1].get("created_at", 0)):
        if job.get("status") == "running":
            job["status"] = "failed"
            job["completed_at"] = now()
            job["error"] = (
                "Generation was interrupted when the Voice Cloner stopped. "
                "Copy the input into a new job to retry it."
            )
        if job.get("status") == "queued":
            await job_queue.put(job_id)
    save_jobs()
    asyncio.create_task(job_worker())


@app.on_event("shutdown")
def shutdown() -> None:
    global pipeline
    if pipeline is not None:
        pipeline.close()
        pipeline = None


def login_page(error: str = "") -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/><title>{APP_NAME}</title>
<style>body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#f5f7fa;color:#171a1f;font-family:Inter,ui-sans-serif,system-ui}}form{{width:min(420px,calc(100vw - 32px));background:white;border:1px solid #d8dee8;border-radius:8px;padding:22px}}h1{{margin:0 0 16px;font-size:24px}}label{{display:block;color:#5f6b7a;font-size:13px;margin:12px 0 6px}}input{{width:100%;box-sizing:border-box;border:1px solid #d8dee8;border-radius:6px;padding:10px;font:inherit}}button{{margin-top:16px;width:100%;border:0;background:#126b63;color:white;border-radius:6px;padding:11px;font:inherit;font-weight:650}}.err{{color:#a43d3d;font-size:14px;white-space:pre-wrap}}</style></head>
<body><form method="post" action="/login"><h1>{APP_NAME}</h1><div class="err">{error}</div><label>Username</label><input name="username" autocomplete="username" required/><label>Password</label><input name="password" type="password" autocomplete="current-password" required/><button type="submit">Sign In</button></form></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index(user: Annotated[dict[str, Any] | None, Depends(optional_user)]) -> str:
    if not user:
        return login_page()
    guidelines_items = "".join(f"<li>{item}</li>" for item in GUIDELINES)
    admin_panel = ""
    admin_nav = ""
    if user.get("is_admin"):
        admin_nav = '<div class="nav-section">Administration</div><button class="nav-item" data-screen-target="users" type="button"><svg class="nav-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg><span>Users</span></button>'
        admin_panel = """
<div class="screen" id="screen-users" hidden>
  <div class="page-head">
    <div>
      <div class="eyebrow">Administration</div>
      <h2>Users</h2>
    </div>
  </div>
  <section class="panel">
    <form id="userForm">
      <div class="form-grid">
        <div><label for="newUsername">Username</label><input id="newUsername" name="username" type="text" required /></div>
        <div><label for="newPassword">Password</label><input id="newPassword" name="password" type="text" required minlength="8" /></div>
      </div>
      <label class="checkline"><input id="newIsAdmin" name="is_admin" type="checkbox" /> Admin user</label>
      <div class="actions"><button type="submit">Create User</button></div>
    </form>
  </section>
  <section class="panel">
    <div class="table-head">
      <span>User</span><span>Role</span><span>Created</span><span>Actions</span>
    </div>
    <div id="users"></div>
  </section>
</div>"""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/><title>{APP_NAME}</title>
<style>
:root{{--bg:#f6f8fb;--sidebar:#111827;--sidebar-soft:#1f2937;--panel:#fff;--text:#17202e;--muted:#667085;--line:#d9e0ea;--soft:#eef2f7;--accent:#0f766e;--accent-strong:#115e59;--danger:#b42318;--ok:#067647;--warn:#b54708;--focus:rgba(15,118,110,.16)}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;background:var(--bg);color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:14px}}.app-shell{{display:grid;grid-template-columns:244px minmax(0,1fr);min-height:100vh}}.sidebar{{background:var(--sidebar);color:#e5e7eb;padding:22px 16px;display:flex;flex-direction:column;gap:18px}}.brand{{display:flex;align-items:center;gap:10px;padding:0 4px 12px;border-bottom:1px solid rgba(255,255,255,.1)}}.brand-mark{{width:34px;height:34px;border-radius:8px;background:#14b8a6;color:#082f2a;display:grid;place-items:center;font-weight:800}}.brand-title{{font-weight:760;font-size:16px}}.nav{{display:grid;gap:6px}}.nav-section{{margin:14px 8px 3px;padding-top:12px;border-top:1px solid rgba(255,255,255,.1);color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:800}}.nav-item{{width:100%;appearance:none;border:0;border-radius:7px;padding:10px 11px;background:transparent;color:#cbd5e1;text-align:left;font:inherit;font-weight:650;cursor:pointer;display:flex;align-items:center;gap:10px}}.nav-item:hover,.nav-item.active{{background:var(--sidebar-soft);color:#fff}}.nav-icon{{width:17px;height:17px;flex:0 0 17px;stroke:currentColor;stroke-width:2;fill:none;stroke-linecap:round;stroke-linejoin:round}}.nav-sub{{margin-left:14px;padding-left:11px;border-left:1px solid rgba(255,255,255,.14)}}.nav-sub .nav-item{{padding:8px 10px;font-size:13px;color:#aebaca}}.nav-sub .nav-icon{{width:15px;height:15px;flex-basis:15px}}.sidebar-foot{{margin-top:auto;border-top:1px solid rgba(255,255,255,.1);padding-top:14px}}.user-chip{{font-size:12px;color:#cbd5e1;line-height:1.45;margin-bottom:10px}}.signout{{display:inline-flex;text-decoration:none;color:#fff;background:#374151;border-radius:7px;padding:9px 11px;font-weight:650}}main{{min-width:0;padding:28px;width:min(1280px,100%);margin:0 auto}}.topbar{{position:relative;display:flex;justify-content:space-between;gap:16px;align-items:center;margin-bottom:18px;min-height:50px}}.status{{position:absolute;left:50%;top:8px;transform:translateX(-50%);border:1px solid var(--line);background:var(--panel);padding:6px 13px;border-radius:999px;font-size:13px;color:var(--muted);font-weight:700;box-shadow:0 1px 2px rgba(16,24,40,.04);white-space:nowrap}}.page-head{{display:flex;justify-content:space-between;gap:16px;align-items:flex-end;margin-bottom:16px}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:760;margin-bottom:5px}}h1,h2,h3{{margin:0}}h1{{font-size:26px;line-height:1.2}}h2{{font-size:24px;line-height:1.2}}h3{{font-size:16px}}.sub,.meta{{color:var(--muted)}}.sub{{font-size:14px}}.meta{{font-size:12px;margin-top:4px;overflow-wrap:anywhere}}.screen[hidden]{{display:none}}.panel{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px;margin-bottom:16px;box-shadow:0 1px 2px rgba(16,24,40,.04)}}.work-grid{{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;align-items:start}}.form-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}}.field-row{{margin-bottom:14px}}label{{display:block;font-size:13px;color:var(--muted);font-weight:650;margin-bottom:7px}}.label-row{{display:flex;align-items:center;gap:7px;margin-bottom:7px}}.label-row label{{margin-bottom:0}}textarea,input[type="text"],input[type="password"],select{{width:100%;border:1px solid var(--line);border-radius:7px;color:var(--text);background:#fff;font:inherit;padding:10px 11px;outline:none}}textarea:focus,input:focus,select:focus{{border-color:var(--accent);box-shadow:0 0 0 3px var(--focus)}}textarea{{min-height:300px;resize:vertical;line-height:1.5}}button,.download{{appearance:none;border:0;background:var(--accent);color:white;border-radius:7px;padding:10px 14px;font:inherit;font-weight:700;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;min-height:40px}}button:hover,.download:hover{{background:var(--accent-strong)}}button.secondary{{background:var(--soft);color:var(--text)}}button.secondary:hover{{background:#e1e7f0}}button.ghost{{background:transparent;color:var(--text);border:1px solid var(--line)}}button.danger{{background:var(--danger)}}button:disabled{{opacity:.55;cursor:not-allowed}}.info-btn{{width:20px;height:20px;min-height:20px;padding:0;border-radius:50%;font-size:12px;line-height:1;background:var(--soft);color:var(--muted);font-weight:800}}.info-btn:hover{{background:#e1e7f0;color:var(--text)}}.actions{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:14px}}.preset-row{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}}.preset{{min-height:32px;padding:7px 10px;background:var(--soft);color:var(--text);font-size:13px}}.help-card{{border:1px solid var(--line);background:#fbfcfe;border-radius:8px;padding:14px}}.help-card ul{{padding-left:18px;margin:10px 0 0;color:var(--muted);line-height:1.45}}.selected-voice{{display:grid;gap:8px}}.stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:16px}}.stat{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}}.stat strong{{display:block;font-size:24px;line-height:1.1}}.stat span{{display:block;color:var(--muted);font-size:12px;margin-top:4px}}.toolbar{{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px}}.pill{{display:inline-flex;border-radius:999px;padding:4px 8px;font-size:12px;border:1px solid var(--line);color:var(--muted);background:#fff;font-weight:700}}.pill.completed{{color:var(--ok);border-color:#a6d8bf;background:#ecfdf3}}.pill.failed{{color:var(--danger);border-color:#f3b3ac;background:#fff1f0}}.pill.running{{color:var(--warn);border-color:#f4c790;background:#fffaeb}}.pill.queued{{color:#475467;background:#f9fafb}}.job,.voice-card,.user-row{{border:1px solid var(--line);border-radius:8px;background:#fff;padding:14px;margin-bottom:10px}}.job-head,.voice-head{{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}}.user-row{{display:grid;grid-template-columns:minmax(0,1fr) 120px 180px 120px;gap:12px;align-items:center}}.job-title,.voice-title{{font-weight:760;overflow-wrap:anywhere}}.job-text{{margin:10px 0 0;padding:10px 12px;border:1px solid var(--line);border-radius:6px;background:#fbfcfe;color:var(--text);font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:180px;overflow:auto}}details summary{{cursor:pointer;color:var(--muted);font-weight:700;margin-top:10px}}audio{{display:block;width:100%;margin:10px 0}}.voice-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}.filebox{{border:1px dashed #b8c2cf;border-radius:8px;padding:14px;background:#fbfcfe}}.checkline{{display:flex;align-items:center;gap:8px;margin-top:12px}}.table-head{{display:grid;grid-template-columns:minmax(0,1fr) 120px 180px 120px;gap:12px;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em;font-weight:800;border-bottom:1px solid var(--line);padding:0 14px 10px;margin-bottom:10px}}.error{{color:var(--danger);font-size:14px;white-space:pre-wrap}}dialog{{border:1px solid var(--line);border-radius:8px;padding:0;width:min(620px,calc(100vw - 28px))}}dialog::backdrop{{background:rgba(17,24,39,.45)}}.modal-body{{padding:18px}}.modal-body li{{margin:8px 0}}@media(max-width:920px){{.app-shell{{grid-template-columns:1fr}}.sidebar{{position:static}}.work-grid,.form-grid,.voice-grid,.stats,.user-row,.table-head{{grid-template-columns:1fr}}.topbar,.page-head,.job-head,.voice-head{{display:block}}.status{{position:static;display:inline-flex;transform:none;margin-top:12px}}main{{padding:18px}}}}
</style></head>
<body><div class="app-shell">
<aside class="sidebar">
  <div class="brand"><div class="brand-mark">VC</div><div><div class="brand-title">{APP_NAME}</div></div></div>
  <nav class="nav">
    <div class="nav-section" style="margin-top:0;padding-top:0;border-top:0">Workspace</div>
    <button class="nav-item active" data-screen-target="generate" type="button"><svg class="nav-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v18"/><path d="M5 8h14"/><path d="M7 16h10"/></svg><span>Generate</span></button>
    <div class="nav-sub"><button class="nav-item" data-screen-target="jobs" type="button"><svg class="nav-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 6h13"/><path d="M8 12h13"/><path d="M8 18h13"/><path d="M3 6h.01"/><path d="M3 12h.01"/><path d="M3 18h.01"/></svg><span>Jobs</span></button></div>
    <button class="nav-item" data-screen-target="voices" type="button"><svg class="nav-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><path d="M12 19v3"/></svg><span>Voices</span></button>
    {admin_nav}
  </nav>
  <div class="sidebar-foot">
    <div class="user-chip">Signed in as<br><strong>{user['username']}{' - admin' if user.get('is_admin') else ''}</strong></div>
    <a class="signout" href="/logout">Sign Out</a>
  </div>
</aside>
<main>
<div class="topbar"><div><h1>{APP_NAME}</h1><div class="sub">Clone, queue, preview, and download voice renders.</div></div><div class="status" id="status">Ready</div></div>
<div class="screen" id="screen-generate">
  <div class="page-head"><div><div class="eyebrow">Create</div><h2>Generate Audio</h2></div></div>
  <div class="work-grid">
    <form id="jobForm">
      <section class="panel">
        <div class="field-row"><div class="label-row"><label for="text">Speech text or video transcript</label><button class="info-btn" id="helpBtn" type="button" title="Guidelines">i</button></div><textarea id="text" name="text" required placeholder="Paste text or a full transcript. Long input is split automatically. Use punctuation and paragraph breaks for pacing."></textarea></div>
        <div class="form-grid">
          <div><label for="reference_id">Voice</label><select id="reference_id" name="reference_id"><option value="">No voice selected</option></select></div>
          <div><label for="quality">Render quality</label><select id="quality" name="quality"><option value="">Default</option><option value="high">High</option><option value="medium">Medium</option></select></div>
        </div>
        <div class="field-row" style="margin-top:14px">
          <label for="instruction">Performance direction</label>
          <div class="preset-row">
            <button class="preset" data-preset="Dramatic and emotional, with rising intensity and clear emphasis on key words." type="button">Dramatic</button>
            <button class="preset" data-preset="Natural and conversational, relaxed but clear." type="button">Conversational</button>
            <button class="preset" data-preset="Soft-spoken and intimate, with gentle pacing and quiet emphasis." type="button">Soft-spoken</button>
            <button class="preset" data-preset="Urgent and intense, with quick energy and strong emphasis." type="button">Urgent</button>
            <button class="preset" data-preset="Cinematic narrator style, dramatic pacing, and confident delivery." type="button">Trailer voice</button>
          </div>
          <input id="instruction" name="instruction" type="text" placeholder="Dramatic and emotional, with rising intensity."/>
        </div>
        <details><summary>Advanced settings</summary><div class="field-row" style="margin-top:12px"><label for="language">Language</label><select id="language" name="language"><option value="en" selected>English</option><option value="">Auto</option><option value="zh">Chinese</option><option value="es">Spanish</option><option value="fr">French</option><option value="de">German</option><option value="ja">Japanese</option><option value="ko">Korean</option></select></div></details>
        <div class="actions"><button id="submit" type="submit">Queue Generation</button><span class="sub">Long input is split into smaller shared-queue jobs automatically.</span></div>
      </section>
    </form>
    <aside class="panel">
      <h3>Selected Voice</h3>
      <div class="selected-voice" id="selectedVoice"><div class="sub">Choose a saved voice before queueing a clone.</div></div>
      <div class="help-card" style="margin-top:16px">
        <h3>Direction Tips</h3>
        <ul>
          <li>Use exact speech in the transcript field.</li>
          <li>Use direction for performance style.</li>
          <li>Use punctuation and paragraph breaks for pacing.</li>
        </ul>
      </div>
    </aside>
  </div>
</div>
<div class="screen" id="screen-voices" hidden>
  <div class="page-head"><div><div class="eyebrow">Library</div><h2>Voices</h2></div></div>
  <section class="panel"><form id="refForm"><div class="form-grid"><div><label for="refName">Voice name</label><input id="refName" name="name" type="text" required placeholder="Maura clean sample"/></div><div class="filebox"><label for="refAudio">Reference audio</label><input id="refAudio" name="audio" type="file" required accept="audio/*"/></div></div><div class="actions"><button type="submit">Save Voice</button></div></form></section>
  <div class="voice-grid" id="refs"></div>
</div>
<div class="screen" id="screen-jobs" hidden>
  <div class="page-head"><div><div class="eyebrow">Queue</div><h2>Jobs</h2></div></div>
  <div class="stats"><div class="stat"><strong id="statQueued">0</strong><span>Queued</span></div><div class="stat"><strong id="statRunning">0</strong><span>Running</span></div><div class="stat"><strong id="statCompleted">0</strong><span>Completed</span></div><div class="stat"><strong id="statFailed">0</strong><span>Failed</span></div></div>
  <section class="panel"><div class="toolbar"><div class="sub" id="jobPageInfo">Loading...</div><div class="actions" style="margin-top:0"><button class="secondary" id="prevJobs" type="button">Previous</button><button class="secondary" id="nextJobs" type="button">Next</button><button class="secondary" id="refreshBtn" type="button">Refresh</button></div></div><div id="jobs"></div></section>
</div>
{admin_panel}
<p class="error" id="error"></p></main></div>
<dialog id="helpDialog"><div class="modal-body"><div class="actions" style="justify-content:space-between;margin-bottom:10px"><h2 style="margin:0">Guidelines</h2><button class="secondary" id="closeHelp" type="button">Close</button></div><ul>{guidelines_items}</ul><div class="meta" style="margin-top:14px">API docs: <code>/docs</code>. Create voices with <code>POST /api/references</code> and jobs with <code>POST /api/jobs</code>.</div></div></dialog>
<dialog id="editUserDialog"><form class="modal-body" id="editUserForm"><div class="actions" style="justify-content:space-between;margin:0 0 10px"><h2 style="margin:0">Edit User</h2><button class="secondary" id="closeEditUser" type="button">Close</button></div><input id="editUsername" name="username" type="hidden"/><div class="field-row"><label>Username</label><div class="job-title" id="editUsernameLabel"></div></div><label class="checkline"><input id="editIsAdmin" name="is_admin" type="checkbox" /> Admin user</label><div class="field-row" style="margin-top:14px"><label for="editPassword">New password</label><input id="editPassword" name="password" type="password" minlength="8" placeholder="Leave blank to keep current password"/></div><div class="actions"><button type="submit">Save Changes</button></div></form></dialog>
<script>
const statusEl=document.getElementById("status"),errorEl=document.getElementById("error"),refsEl=document.getElementById("refs"),jobsEl=document.getElementById("jobs"),refSelect=document.getElementById("reference_id"),helpDialog=document.getElementById("helpDialog"),jobPageInfo=document.getElementById("jobPageInfo"),prevJobsBtn=document.getElementById("prevJobs"),nextJobsBtn=document.getElementById("nextJobs"),textInput=document.getElementById("text"),screenBtns=[...document.querySelectorAll("[data-screen-target]")],screens=[...document.querySelectorAll(".screen")],selectedVoiceEl=document.getElementById("selectedVoice"),statQueued=document.getElementById("statQueued"),statRunning=document.getElementById("statRunning"),statCompleted=document.getElementById("statCompleted"),statFailed=document.getElementById("statFailed"),editUserDialog=document.getElementById("editUserDialog"),editUserForm=document.getElementById("editUserForm");
let jobOffset=0;const jobLimit=10;
function showScreen(name){{for(const screen of screens)screen.hidden=screen.id!==`screen-${{name}}`;for(const btn of screenBtns)btn.classList.toggle("active",btn.dataset.screenTarget===name);window.scrollTo({{top:0,behavior:"smooth"}})}}
function setStatus(t){{statusEl.textContent=t}}function showError(e){{errorEl.textContent=e?String(e):""}}function fmtDate(ts){{return ts?new Date(ts*1000).toLocaleString():""}}function esc(v){{return String(v??"").replace(/[&<>"']/g,ch=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[ch]))}}async function api(path,options={{}}){{const r=await fetch(path,options);const p=await r.json().catch(()=>({{}}));if(!r.ok)throw new Error(p.detail||"Request failed");return p}}
function updateSelectedVoice(){{const opt=refSelect.selectedOptions[0];selectedVoiceEl.innerHTML=opt&&opt.value?`<div class="voice-title">${{esc(opt.dataset.name)}}</div><div class="meta">Owner: ${{esc(opt.dataset.owner)}} | ID: ${{esc(opt.value)}}</div><audio controls src="/api/references/${{opt.value}}/audio"></audio><button class="secondary" type="button" data-screen-target-inline="voices">Manage voices</button>`:'<div class="sub">Choose a saved voice before queueing a clone.</div><button class="secondary" type="button" data-screen-target-inline="voices">Manage voices</button>'}}
async function loadRefs(){{const items=await api("/api/references");refsEl.innerHTML=items.length?"":'<section class="panel"><div class="sub">No saved voices yet.</div></section>';refSelect.innerHTML='<option value="">No voice selected</option>';for(const ref of items){{const opt=document.createElement("option");opt.value=ref.id;opt.textContent=`${{ref.name}} (${{ref.owner}})`;opt.dataset.name=ref.name;opt.dataset.owner=ref.owner;refSelect.appendChild(opt);const row=document.createElement("div");row.className="voice-card";row.innerHTML=`<div class="voice-head"><div><div class="voice-title">${{esc(ref.name)}}</div><div class="meta">Owner: ${{esc(ref.owner)}} | ID: ${{esc(ref.id)}}</div><div class="meta">Created: ${{fmtDate(ref.created_at)}}</div></div><div class="actions" style="margin-top:0"><button class="secondary" data-use-ref="${{esc(ref.id)}}" type="button">Use Voice</button><button class="danger" data-delete-ref="${{esc(ref.id)}}" type="button">Delete</button></div></div><audio controls src="/api/references/${{ref.id}}/audio"></audio>`;refsEl.appendChild(row)}}updateSelectedVoice()}}
async function loadJobs(){{const openJobIds=new Set([...jobsEl.querySelectorAll(".job details[open]")].map(el=>el.closest(".job")?.dataset.jobId).filter(Boolean));const page=await api(`/api/jobs?limit=${{jobLimit}}&offset=${{jobOffset}}`);if(page.items.length===0&&page.total>0&&jobOffset>0){{jobOffset=Math.max(0,jobOffset-jobLimit);return loadJobs()}}const counts=page.status_counts||{{}};statQueued.textContent=counts.queued||0;statRunning.textContent=counts.running||0;statCompleted.textContent=counts.completed||0;statFailed.textContent=counts.failed||0;const items=page.items;const start=page.total?jobOffset+1:0;const end=Math.min(jobOffset+items.length,page.total);jobPageInfo.textContent=`Showing ${{start}}-${{end}} of ${{page.total}}`;prevJobsBtn.disabled=!page.has_prev;nextJobsBtn.disabled=!page.has_next;jobsEl.innerHTML=items.length?"":'<div class="sub">No jobs queued yet.</div>';for(const job of items){{const row=document.createElement("div");row.className="job";row.dataset.jobId=job.id;row.dataset.text=job.text||"";const title=esc(job.text.length>110?job.text.slice(0,110)+"...":job.text);const fullText=esc(job.text||"");const chunk=job.chunk_count>1?`Chunk ${{job.chunk_index}}/${{job.chunk_count}}`:"Single clip";const runningFor=job.status==="running"&&job.started_at?` | Running ${{Math.max(0,Math.floor(Date.now()/1000-job.started_at))}}s`:"";const chunkAudio=job.status==="completed"?`<audio controls src="${{job.url}}?t=${{Date.now()}}"></audio><a class="download" href="${{job.download_url}}" download>Download WAV</a>`:"";const batchAudio=job.batch_download_url?`<a class="download secondary" href="${{job.batch_download_url}}" download>Download Combined WAV</a>`:"";const audio=chunkAudio||batchAudio?`<div class="actions">${{chunkAudio}}${{batchAudio}}</div>`:"";const err=job.error?`<div class="error">${{esc(job.error)}}</div>`:"";const settings=`Direction: ${{esc(job.instruction||"Default")}} | Quality: ${{esc(job.quality||"Default")}} | Language: ${{esc(job.language||"Auto")}}`;row.innerHTML=`<div class="job-head"><div><div class="job-title">${{title}}</div><div class="meta">${{chunk}} | Voice: ${{esc(job.reference_name||"None")}} | Owner: ${{esc(job.owner)}}</div><div class="meta">${{settings}}</div><div class="meta">Created: ${{fmtDate(job.created_at)}}${{job.started_at?" | Started: "+fmtDate(job.started_at):""}}${{runningFor}}${{job.completed_at?" | Done: "+fmtDate(job.completed_at):""}}</div></div><div class="actions" style="margin-top:0"><span class="pill ${{esc(job.status)}}">${{esc(job.status)}}</span><button class="secondary" data-copy-job="${{esc(job.id)}}" type="button">Copy to input</button><button class="danger" data-delete-job="${{esc(job.id)}}" type="button">Delete</button></div></div><details ${{openJobIds.has(job.id)?"open":""}}><summary>View input text</summary><pre class="job-text">${{fullText}}</pre></details>${{audio}}${{err}}`;jobsEl.appendChild(row)}}}}
document.getElementById("refForm").addEventListener("submit",async e=>{{e.preventDefault();showError("");setStatus("Saving voice...");try{{await api("/api/references",{{method:"POST",body:new FormData(e.target)}});e.target.reset();await loadRefs();setStatus("Voice saved")}}catch(err){{showError(err.message);setStatus("Failed")}}}});
document.getElementById("jobForm").addEventListener("submit",async e=>{{e.preventDefault();showError("");setStatus("Queueing...");const body=Object.fromEntries(new FormData(e.target).entries());body.max_new_tokens=512;for(const k of Object.keys(body))if(body[k]==="")body[k]=null;try{{const result=await api("/api/jobs",{{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(body)}});e.target.reset();document.getElementById("language").value="en";jobOffset=0;await loadJobs();setStatus(`Queued ${{result.jobs.length}} job${{result.jobs.length===1?"":"s"}}`)}}catch(err){{showError(err.message);setStatus("Failed")}}}});
refsEl.addEventListener("click",async e=>{{const useId=e.target.dataset.useRef;if(useId){{refSelect.value=useId;updateSelectedVoice();showScreen("generate");setStatus("Voice selected");return}}const id=e.target.dataset.deleteRef;if(!id)return;if(!confirm("Delete this voice?"))return;await api(`/api/references/${{id}}`,{{method:"DELETE"}});await loadRefs()}});
jobsEl.addEventListener("click",async e=>{{const copyId=e.target.dataset.copyJob;if(copyId){{const row=e.target.closest(".job");textInput.value=row?.dataset.text||"";showScreen("generate");textInput.focus();textInput.scrollIntoView({{behavior:"smooth",block:"center"}});setStatus("Copied job text to input");return}}const id=e.target.dataset.deleteJob;if(!id)return;if(!confirm("Delete this job?"))return;await api(`/api/jobs/${{id}}`,{{method:"DELETE"}});await loadJobs()}});
document.addEventListener("click",e=>{{const target=e.target.dataset.screenTargetInline;if(target)showScreen(target)}});
refSelect.addEventListener("change",updateSelectedVoice);for(const btn of document.querySelectorAll(".preset"))btn.addEventListener("click",()=>{{document.getElementById("instruction").value=btn.dataset.preset;setStatus("Direction preset applied")}});document.getElementById("refreshBtn").addEventListener("click",loadJobs);prevJobsBtn.addEventListener("click",()=>{{jobOffset=Math.max(0,jobOffset-jobLimit);loadJobs()}});nextJobsBtn.addEventListener("click",()=>{{jobOffset+=jobLimit;loadJobs()}});for(const btn of screenBtns)btn.addEventListener("click",()=>showScreen(btn.dataset.screenTarget));document.getElementById("helpBtn").addEventListener("click",()=>helpDialog.showModal());document.getElementById("closeHelp").addEventListener("click",()=>helpDialog.close());
async function loadUsers(){{const el=document.getElementById("users");if(!el)return;const items=await api("/api/users");el.innerHTML="";for(const u of items){{const row=document.createElement("div");row.className="user-row";row.innerHTML=`<div><div class="job-title">${{esc(u.username)}}</div></div><div><span class="pill">${{u.is_admin?"admin":"user"}}</span></div><div class="meta">${{fmtDate(u.created_at)}}</div><div><button class="secondary" data-edit-user="${{esc(u.username)}}" data-edit-admin="${{u.is_admin?"1":"0"}}" type="button">Edit</button></div>`;el.appendChild(row)}}}}
const usersEl=document.getElementById("users");if(usersEl)usersEl.addEventListener("click",e=>{{const username=e.target.dataset.editUser;if(!username)return;document.getElementById("editUsername").value=username;document.getElementById("editUsernameLabel").textContent=username;document.getElementById("editIsAdmin").checked=e.target.dataset.editAdmin==="1";document.getElementById("editPassword").value="";editUserDialog.showModal()}});
const userForm=document.getElementById("userForm");if(userForm)userForm.addEventListener("submit",async e=>{{e.preventDefault();const fd=new FormData(e.target);const body={{username:fd.get("username"),password:fd.get("password"),is_admin:document.getElementById("newIsAdmin").checked}};try{{await api("/api/users",{{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(body)}});e.target.reset();await loadUsers();setStatus("User created")}}catch(err){{showError(err.message);setStatus("Failed")}}}});
if(editUserForm)editUserForm.addEventListener("submit",async e=>{{e.preventDefault();const username=document.getElementById("editUsername").value;const password=document.getElementById("editPassword").value;const body={{is_admin:document.getElementById("editIsAdmin").checked}};if(password)body.password=password;try{{await api(`/api/users/${{encodeURIComponent(username)}}`,{{method:"PATCH",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(body)}});editUserDialog.close();await loadUsers();setStatus("User updated")}}catch(err){{showError(err.message);setStatus("Failed")}}}});
const closeEditUser=document.getElementById("closeEditUser");if(closeEditUser)closeEditUser.addEventListener("click",()=>editUserDialog.close());
async function refreshAll(){{try{{await Promise.all([loadRefs(),loadJobs(),loadUsers()]);setStatus("Ready")}}catch(err){{showError(err.message);setStatus("Failed")}}}}refreshAll();setInterval(loadJobs,5000);
</script></body></html>"""


@app.post("/login")
async def login(username: Annotated[str, Form()], password: Annotated[str, Form()]) -> Response:
    user = users.get(username.strip().lower())
    if not user or not verify_password(password, user):
        return HTMLResponse(login_page("Invalid username or password."), status_code=401)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie("mbvc_session", make_session(user["username"]), httponly=True, samesite="lax")
    return response


@app.get("/logout")
def logout(mbvc_session: Annotated[str | None, Cookie()] = None) -> Response:
    if mbvc_session:
        sessions.pop(mbvc_session, None)
        save_sessions()
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie("mbvc_session")
    return response


@app.get("/api/guidelines")
def api_guidelines(user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    return {"guidelines": GUIDELINES}


@app.get("/api/users")
def list_users(user: Annotated[dict[str, Any], Depends(require_admin)]) -> list[dict[str, Any]]:
    return [public_user(item) for item in sorted(users.values(), key=lambda item: item["username"])]


@app.post("/api/users")
def api_create_user(payload: UserCreateRequest, user: Annotated[dict[str, Any], Depends(require_admin)]) -> dict[str, Any]:
    return create_user(payload.username, payload.password, payload.is_admin)


@app.patch("/api/users/{username}")
def api_update_user(
    username: str,
    payload: UserUpdateRequest,
    user: Annotated[dict[str, Any], Depends(require_admin)],
) -> dict[str, Any]:
    username = clean_username(username)
    target = users.get(username)
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")
    if payload.is_admin is not None:
        if username == user["username"] and not payload.is_admin:
            raise HTTPException(status_code=400, detail="You cannot remove admin from your own active account.")
        target["is_admin"] = bool(payload.is_admin)
    if payload.password:
        salt, digest = hash_password(payload.password)
        target["salt"] = salt
        target["password_hash"] = digest
    save_users()
    return public_user(target)


@app.post("/api/references")
async def create_reference(
    user: Annotated[dict[str, Any], Depends(current_user)],
    name: Annotated[str, Form()],
    audio: Annotated[UploadFile, File()],
) -> JSONResponse:
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Reference name is required.")
    ref_id = uuid.uuid4().hex
    suffix = Path(audio.filename or "").suffix or ".wav"
    filename = f"{ref_id}{suffix}"
    path = REFERENCE_DIR / filename
    try:
        with path.open("wb") as handle:
            shutil.copyfileobj(audio.file, handle)
    finally:
        await audio.close()
    ref = {
        "id": ref_id,
        "owner": user["username"],
        "name": clean_name,
        "filename": filename,
        "original_filename": audio.filename,
        "created_at": now(),
    }
    async with state_lock:
        references[ref_id] = ref
        save_references()
    return JSONResponse(ref)


@app.get("/api/references")
def list_references(user: Annotated[dict[str, Any], Depends(current_user)]) -> list[dict[str, Any]]:
    return sorted(visible_items(references, user), key=lambda item: item.get("created_at", 0), reverse=True)


@app.get("/api/references/{reference_id}/audio")
def reference_audio(reference_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> FileResponse:
    ref = references.get(reference_id)
    if not ref or not can_access(ref, user):
        raise HTTPException(status_code=404, detail="Reference not found.")
    path = REFERENCE_DIR / ref["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Reference audio missing.")
    return FileResponse(path)


@app.delete("/api/references/{reference_id}")
async def delete_reference(reference_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, str]:
    ref = references.get(reference_id)
    if not ref or not can_access(ref, user):
        raise HTTPException(status_code=404, detail="Reference not found.")
    async with state_lock:
        references.pop(reference_id, None)
        save_references()
    path = REFERENCE_DIR / ref["filename"]
    if path.exists():
        path.unlink()
    return {"status": "deleted"}


@app.post("/api/jobs")
async def api_create_job(payload: JobRequest, user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    created = await create_jobs_from_text(payload, user)
    return {"jobs": created}


@app.get("/api/jobs")
def list_jobs(
    user: Annotated[dict[str, Any], Depends(current_user)],
    limit: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    items = sorted(visible_items(jobs, user), key=lambda item: item.get("created_at", 0), reverse=True)
    page = items[offset:offset + limit]
    status_counts: dict[str, int] = {}
    for item in items:
        status = str(item.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "items": [public_job(item) for item in page],
        "total": len(items),
        "limit": limit,
        "offset": offset,
        "has_prev": offset > 0,
        "has_next": offset + limit < len(items),
        "status_counts": status_counts,
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    job = jobs.get(job_id)
    if not job or not can_access(job, user):
        raise HTTPException(status_code=404, detail="Job not found.")
    return public_job(job)


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, str]:
    job = jobs.get(job_id)
    if not job or not can_access(job, user):
        raise HTTPException(status_code=404, detail="Job not found.")
    batch_output_file = job.get("batch_output_file")
    async with state_lock:
        jobs.pop(job_id, None)
        save_jobs()
    if job.get("output_file"):
        path = OUTPUT_DIR / job["output_file"]
        if path.exists():
            path.unlink()
    if batch_output_file and not any(item.get("batch_output_file") == batch_output_file for item in jobs.values()):
        (OUTPUT_DIR / batch_output_file).unlink(missing_ok=True)
    return {"status": "deleted"}


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> FileResponse:
    job = jobs.get(job_id)
    if not job or not can_access(job, user):
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "completed" or not job.get("output_file"):
        raise HTTPException(status_code=409, detail="Job is not completed.")
    path = OUTPUT_DIR / job["output_file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output audio missing.")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@app.get("/api/batches/{batch_id}/audio")
def batch_audio(batch_id: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> FileResponse:
    batch_jobs = [job for job in jobs.values() if job.get("batch_id") == batch_id and can_access(job, user)]
    if not batch_jobs:
        raise HTTPException(status_code=404, detail="Batch not found.")
    output_file = next((job.get("batch_output_file") for job in batch_jobs if job.get("batch_output_file")), None)
    if not output_file:
        raise HTTPException(status_code=409, detail="Batch is not stitched yet.")
    path = OUTPUT_DIR / output_file
    if not path.exists():
        raise HTTPException(status_code=404, detail="Batch audio missing.")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": APP_NAME,
        "model": "moss-tts-v1.5-8b-gguf",
        "queue_size": job_queue.qsize(),
        "references": len(references),
        "jobs": len(jobs),
        "users": len(users),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "17494"))
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=port)
