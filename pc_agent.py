"""
Analog Horror Studio - Local PC Agent (pc_agent.py)
Listens on http://localhost:5000, opens Chrome Profile 2 via browser-use,
generates scene images from the target Image URL, synthesizes narration via
edge-tts, edits a Ken Burns + text overlay video via moviepy, and uploads
the finished video to YouTube Studio.

Build as standalone Windows .EXE with:
  build_exe.bat
"""

from __future__ import annotations

import asyncio
import base64
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Configuration & Thread-Safe Logging
# ---------------------------------------------------------------------------

DEFAULT_IMAGE_URL = "https://labs.google/fx/ru/tools/whisk"
DEFAULT_VOICE = "en-US-ChristopherNeural"
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 24
HOST = "0.0.0.0"
PORT = 5000

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

_log_lock = threading.Lock()
_logs: deque[dict[str, str]] = deque(maxlen=500)
_state_lock = threading.Lock()
_stop_event = threading.Event()
_agent_state: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "topic": "",
    "current_scene": 0,
    "total_scenes": 0,
    "output_video": None,
    "started_at": None,
    "finished_at": None,
    "error": None,
}


def log(message: str, level: str = "INFO") -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = {"time": timestamp, "level": level, "message": message}
    with _log_lock:
        _logs.append(entry)
    print(f"[{timestamp}] [{level}] {message}", flush=True)


def set_state(**kwargs: Any) -> None:
    with _state_lock:
        _agent_state.update(kwargs)


def sanitize_filename(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return cleaned.strip("_")[:60] or "analog_horror"


def detect_chrome_user_data_dir() -> str:
    """Locate the OS-specific Chrome User Data directory for Profile 2."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            return os.path.join(local_app_data, "Google", "Chrome", "User Data")
    elif sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Google/Chrome")
    return os.path.expanduser("~/.config/google-chrome")


def detect_chrome_executable() -> str | None:
    candidates: list[str] = []
    if sys.platform == "win32":
        candidates = [
            os.path.join(os.environ.get("PROGRAMFILES", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google", "Chrome", "Application", "chrome.exe"),
        ]
    elif sys.platform == "darwin":
        candidates = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    else:
        candidates = ["/usr/bin/google-chrome", "/usr/bin/chromium-browser", "/usr/bin/chromium"]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Step 1: Edge TTS Narration Synthesis
# ---------------------------------------------------------------------------

async def _synthesize_scene_audio(text: str, output_path: Path, voice: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(
        text=text.strip() or "...",
        voice=voice,
        rate="-12%",
        pitch="-6Hz",
    )
    await communicate.save(str(output_path))


def generate_narration_files(scenes: list[dict[str, Any]], audio_dir: Path, voice: str) -> list[Path]:
    audio_paths: list[Path] = []
    total = len(scenes)
    for idx, scene in enumerate(scenes, start=1):
        if _stop_event.is_set():
            raise InterruptedError("Run stopped by user.")
        scene_id = scene.get("id", idx)
        narration = str(scene.get("narration", "")).strip()
        out_path = audio_dir / f"scene_{int(scene_id):03d}.mp3"
        set_state(current_scene=idx, total_scenes=total, status=f"tts ({idx}/{total})")
        log(f"Synthesizing TTS audio for scene {scene_id} ({len(narration)} chars)...")
        asyncio.run(_synthesize_scene_audio(narration, out_path, voice))
        audio_paths.append(out_path)
    log(f"Completed narration synthesis for {len(audio_paths)} scenes.", "SUCCESS")
    return audio_paths


# ---------------------------------------------------------------------------
# Step 2: Browser-Use Image Generation (Chrome Profile 2)
# ---------------------------------------------------------------------------

def _build_llm_for_browser_use(api_key: str) -> Any:
    """Create a Gemini LLM client compatible with installed browser-use versions."""
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key
    try:
        from browser_use import ChatGoogle

        return ChatGoogle(model="gemini-2.5-flash", api_key=api_key)
    except Exception:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)


def _create_fallback_frame(image_path: Path, screen_text: str, scene_id: Any) -> None:
    """Generate a stark dark analog-horror fallback card if image generation fails."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (12, 13, 15))
    draw = ImageDraw.Draw(img)

    # Subtle VHS scanline bands
    for y in range(0, VIDEO_HEIGHT, 4):
        shade = 10 if (y // 4) % 2 == 0 else 16
        draw.line([(0, y), (VIDEO_WIDTH, y)], fill=(shade, shade + 1, shade + 2), width=1)

    try:
        font = ImageFont.truetype("consola.ttf", 44)
    except Exception:
        font = ImageFont.load_default()

    label = f"ARCHIVE FRAME #{scene_id}"
    draw.text((120, 120), label, fill=(140, 140, 148), font=font)
    if screen_text:
        draw.text((120, VIDEO_HEIGHT // 2 - 40), screen_text[:80], fill=(225, 225, 230), font=font)

    img.save(str(image_path), "PNG")


def _extract_scene_image_via_gemini(api_key: str, prompt: str, out_path: Path) -> bool:
    """Optional secondary helper using google-genai SDK if browser download is unavailable."""
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=f"{prompt}, analog VHS horror photography, dark desaturated film grain, 16:9",
            config={"number_of_images": 1, "aspect_ratio": "16:9"},
        )
        generated = response.generated_images[0]
        raw_bytes = generated.image.image_bytes
        if isinstance(raw_bytes, str):
            raw_bytes = base64.b64decode(raw_bytes)
        out_path.write_bytes(raw_bytes)
        return True
    except Exception as exc:
        log(f"Direct Gemini image fallback unavailable: {exc}", "WARN")
        return False


async def _generate_images_with_browser_use(
    scenes: list[dict[str, Any]],
    image_url: str,
    images_dir: Path,
    api_key: str,
) -> list[Path]:
    from browser_use import Agent, Browser, BrowserProfile

    user_data_dir = detect_chrome_user_data_dir()
    chrome_exe = detect_chrome_executable()

    log(f"Launching Chrome Profile 2 from: {user_data_dir}")
    if chrome_exe:
        log(f"Using Chrome executable: {chrome_exe}")

    browser_profile = BrowserProfile(
        user_data_dir=user_data_dir,
        profile_directory="Profile 2",
        executable_path=chrome_exe,
        headless=False,
        downloads_path=str(images_dir),
    )
    browser = Browser(browser_profile=browser_profile)
    llm = _build_llm_for_browser_use(api_key)

    image_paths: list[Path] = []
    total = len(scenes)

    for idx, scene in enumerate(scenes, start=1):
        if _stop_event.is_set():
            raise InterruptedError("Run stopped by user.")

        scene_id = scene.get("id", idx)
        prompt = str(scene.get("image_prompt", "")).strip()
        screen_text = str(scene.get("screen_text", "")).strip()
        out_path = images_dir / f"scene_{int(scene_id):03d}.png"
        image_paths.append(out_path)

        set_state(current_scene=idx, total_scenes=total, status=f"image ({idx}/{total})")
        log(f"Generating scene {scene_id}/{total} via {image_url}")

        task = (
            f"Navigate to {image_url}. "
            f"Wait until the image prompt input field is visible. "
            f"Clear any previous text and enter this exact prompt: {prompt!r}. "
            f"Trigger image generation and wait for the generated image to finish rendering. "
            f"Download the generated image (or save the image file) into {images_dir} "
            f"and stop once saved."
        )

        before_files = {p.resolve() for p in images_dir.glob("*") if p.is_file()}
        try:
            agent = Agent(task=task, llm=llm, browser=browser)
            await agent.run(max_steps=20)
        except Exception as exc:
            log(f"browser-use error on scene {scene_id}: {exc}", "WARN")

        after_files = [
            p for p in images_dir.glob("*")
            if p.is_file() and p.resolve() not in before_files and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        if after_files:
            newest = max(after_files, key=lambda p: p.stat().st_mtime)
            newest.replace(out_path)
            log(f"Saved scene {scene_id} image from browser download -> {out_path.name}", "SUCCESS")
        elif api_key and _extract_scene_image_via_gemini(api_key, prompt, out_path):
            log(f"Saved scene {scene_id} image via google-genai fallback -> {out_path.name}", "SUCCESS")
        else:
            log(f"Creating atmospheric placeholder frame for scene {scene_id}.", "WARN")
            _create_fallback_frame(out_path, screen_text, scene_id)

    try:
        await browser.close()
    except Exception:
        pass

    return image_paths


# ---------------------------------------------------------------------------
# Step 3: MoviePy Video Assembly (Ken Burns Zoom + Text Overlay + VHS Grade)
# ---------------------------------------------------------------------------

def _render_text_overlay_image(text: str, size: tuple[int, int]):
    """Render a crisp 16:9 RGBA analog-horror subtitle overlay using Pillow."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    width, height = size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle bottom gradient scrim for legible text over any frame brightness
    for y in range(int(height * 0.68), height):
        ratio = (y - height * 0.68) / (height * 0.32)
        alpha = int(175 * (ratio ** 1.4))
        draw.line([(0, y), (width, y)], fill=(0, 0, 0, alpha))

    # Faint VHS scanlines across entire frame
    for y in range(0, height, 4):
        draw.line([(0, y), (width, y)], fill=(0, 0, 0, 26), width=1)

    if text.strip():
        font_size = 54
        font = None
        for font_name in ("consolab.ttf", "consola.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf", "arialbd.ttf"):
            try:
                font = ImageFont.truetype(font_name, font_size)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        # Simple word wrap
        words = text.strip().split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= width - 220 or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)

        line_height = font_size + 16
        start_y = height - 110 - (len(lines) * line_height)
        for idx, line in enumerate(lines):
            bbox = draw.textbbox((0, 0), line, font=font)
            line_w = bbox[2] - bbox[0]
            x = (width - line_w) // 2
            y = start_y + idx * line_height
            # Soft shadow
            draw.text((x + 3, y + 3), line, font=font, fill=(0, 0, 0, 210))
            draw.text((x, y), line, font=font, fill=(242, 240, 234, 245))

    return np.array(overlay)


def _apply_ken_burns(image_path: Path, duration: float, screen_text: str):
    """Build a MoviePy clip with smooth Ken Burns zoom (1.0x -> 1.12x) and text overlay."""
    import numpy as np
    from PIL import Image

    try:
        # MoviePy 2.x imports
        from moviepy import CompositeVideoClip, ImageClip, VideoClip
        v2 = True
    except ImportError:
        # MoviePy 1.x fallback
        from moviepy.editor import CompositeVideoClip, ImageClip, VideoClip
        v2 = False

    base_img = Image.open(image_path).convert("RGB")
    # Center-crop/cover to 16:9 canvas with 12% zoom headroom
    target_w = int(VIDEO_WIDTH * 1.14)
    target_h = int(VIDEO_HEIGHT * 1.14)
    src_ratio = base_img.width / max(base_img.height, 1)
    dst_ratio = target_w / target_h
    if src_ratio > dst_ratio:
        new_h = target_h
        new_w = int(new_h * src_ratio)
    else:
        new_w = target_w
        new_h = int(new_w / src_ratio)
    resized = base_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    prepared = resized.crop((left, top, left + target_w, top + target_h))

    def make_frame(t: float) -> np.ndarray:
        progress = min(max(t / max(duration, 0.01), 0.0), 1.0)
        zoom = 1.0 + 0.12 * progress
        crop_w = int(target_w / zoom)
        crop_h = int(target_h / zoom)
        x0 = (target_w - crop_w) // 2
        y0 = (target_h - crop_h) // 2
        frame = prepared.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize(
            (VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.BILINEAR
        )
        return np.array(frame)

    if v2:
        bg_clip = VideoClip(make_frame, duration=duration)
        overlay_arr = _render_text_overlay_image(screen_text, (VIDEO_WIDTH, VIDEO_HEIGHT))
        text_clip = ImageClip(overlay_arr, transparent=True).with_duration(duration)
        return CompositeVideoClip([bg_clip, text_clip], size=(VIDEO_WIDTH, VIDEO_HEIGHT))
    else:
        bg_clip = VideoClip(make_frame, duration=duration)
        overlay_arr = _render_text_overlay_image(screen_text, (VIDEO_WIDTH, VIDEO_HEIGHT))
        text_clip = ImageClip(overlay_arr).set_duration(duration)
        return CompositeVideoClip([bg_clip, text_clip], size=(VIDEO_WIDTH, VIDEO_HEIGHT))


def assemble_video(
    scenes: list[dict[str, Any]],
    image_paths: list[Path],
    audio_paths: list[Path],
    output_path: Path,
) -> Path:
    try:
        from moviepy import AudioFileClip, concatenate_videoclips
        v2 = True
    except ImportError:
        from moviepy.editor import AudioFileClip, concatenate_videoclips
        v2 = False

    clips = []
    audio_clips = []
    total = len(scenes)
    try:
        for idx, (scene, img_path, aud_path) in enumerate(zip(scenes, image_paths, audio_paths), start=1):
            if _stop_event.is_set():
                raise InterruptedError("Run stopped by user.")
            scene_id = scene.get("id", idx)
            screen_text = str(scene.get("screen_text", "")).strip()
            set_state(current_scene=idx, total_scenes=total, status=f"editing ({idx}/{total})")
            log(f"Building Ken Burns clip for scene {scene_id}/{total}...")

            audio_clip = AudioFileClip(str(aud_path))
            audio_clips.append(audio_clip)
            duration = max(float(audio_clip.duration) + 0.35, 3.0)

            scene_clip = _apply_ken_burns(img_path, duration, screen_text)
            if v2:
                scene_clip = scene_clip.with_audio(audio_clip)
            else:
                scene_clip = scene_clip.set_audio(audio_clip)
            clips.append(scene_clip)

        set_state(status="rendering final mp4")
        log(f"Concatenating {len(clips)} scenes into {output_path.name}...")
        final_clip = concatenate_videoclips(clips, method="compose")
        final_clip.write_videofile(
            str(output_path),
            fps=VIDEO_FPS,
            codec="libx264",
            audio_codec="aac",
            preset="medium",
            threads=4,
            logger=None,
        )
        final_clip.close()
    finally:
        for clip in clips:
            try:
                clip.close()
            except Exception:
                pass
        for audio in audio_clips:
            try:
                audio.close()
            except Exception:
                pass

    log(f"Video render finished -> {output_path}", "SUCCESS")
    return output_path


# ---------------------------------------------------------------------------
# Step 4: YouTube Studio Upload via Browser-Use (Chrome Profile 2)
# ---------------------------------------------------------------------------

async def _upload_to_youtube_studio(
    video_path: Path,
    topic: str,
    scenes: list[dict[str, Any]],
    api_key: str,
    privacy_status: str = "Unlisted",
) -> None:
    from browser_use import Agent, Browser, BrowserProfile

    user_data_dir = detect_chrome_user_data_dir()
    chrome_exe = detect_chrome_executable()

    title = f"{topic[:82]} | 7 Rules Found Footage"
    summary_lines = [str(s.get("screen_text", "")).strip() for s in scenes[:7] if s.get("screen_text")]
    description = (
        f"Archival broadcast record: {topic}.\n\n"
        "Recovered rules:\n"
        + "\n".join(f"- {line}" for line in summary_lines)
        + "\n\n#analoghorror #foundfootage #7rules"
    )

    browser_profile = BrowserProfile(
        user_data_dir=user_data_dir,
        profile_directory="Profile 2",
        executable_path=chrome_exe,
        headless=False,
    )
    browser = Browser(browser_profile=browser_profile)
    llm = _build_llm_for_browser_use(api_key)

    task = (
        f"Open https://studio.youtube.com using the logged-in profile. "
        f"Click the 'Create' button and select 'Upload videos'. "
        f"Upload the local video file at: {video_path.resolve()}. "
        f"Set the title to: {title!r}. "
        f"Set the description to: {description!r}. "
        f"Select 'No, it is not made for kids'. "
        f"Advance to the Visibility step, choose {privacy_status!r}, and click Save/Publish. "
        f"Stop once the upload confirmation dialog appears."
    )

    set_state(status="uploading to YouTube Studio")
    log(f"Starting YouTube Studio upload ({privacy_status}): {title}")
    try:
        agent = Agent(task=task, llm=llm, browser=browser)
        await agent.run(max_steps=30)
        log("YouTube Studio upload task completed.", "SUCCESS")
    finally:
        try:
            await browser.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Background Worker Orchestrator
# ---------------------------------------------------------------------------

def _run_pipeline(payload: dict[str, Any]) -> None:
    try:
        _stop_event.clear()
        scenes: list[dict[str, Any]] = payload["script"]
        topic = str(payload.get("topic") or "Analog Horror Broadcast").strip()
        image_url = str(payload.get("imageUrl") or DEFAULT_IMAGE_URL).strip()
        api_key = str(payload.get("apiKey") or os.environ.get("GEMINI_API_KEY", "")).strip()
        voice = str(payload.get("voice") or DEFAULT_VOICE).strip()
        upload_youtube = bool(payload.get("uploadYoutube", True))
        privacy_status = str(payload.get("privacyStatus") or "Unlisted").strip()

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        work_dir = Path("output") / f"{sanitize_filename(topic)}_{run_id}"
        images_dir = work_dir / "images"
        audio_dir = work_dir / "audio"
        images_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)

        (work_dir / "script.json").write_text(json.dumps(scenes, indent=2), encoding="utf-8")

        set_state(
            running=True,
            status="initializing",
            topic=topic,
            current_scene=0,
            total_scenes=len(scenes),
            output_video=None,
            started_at=datetime.now().isoformat(),
            finished_at=None,
            error=None,
        )

        log(f"Started Analog Horror Studio job: '{topic}' ({len(scenes)} scenes)")
        log(f"Workspace directory: {work_dir.resolve()}")
        log(f"Image generator URL: {image_url}")

        # 1. Edge TTS audio generation
        audio_paths = generate_narration_files(scenes, audio_dir, voice)

        # 2. Browser-use Chrome Profile 2 image generation
        if not api_key:
            log("No Gemini API key provided; skipping browser-use LLM and using fallback frames.", "WARN")
            image_paths = []
            for idx, scene in enumerate(scenes, start=1):
                sid = scene.get("id", idx)
                p = images_dir / f"scene_{int(sid):03d}.png"
                _create_fallback_frame(p, str(scene.get("screen_text", "")), sid)
                image_paths.append(p)
        else:
            image_paths = asyncio.run(_generate_images_with_browser_use(scenes, image_url, images_dir, api_key))

        # 3. MoviePy Ken Burns + text overlay video edit
        final_video = work_dir / "final_video.mp4"
        assemble_video(scenes, image_paths, audio_paths, final_video)
        set_state(output_video=str(final_video.resolve()))

        # 4. Upload to YouTube Studio
        if upload_youtube and api_key and not _stop_event.is_set():
            asyncio.run(_upload_to_youtube_studio(final_video, topic, scenes, api_key, privacy_status))
        elif upload_youtube and not api_key:
            log("Skipping YouTube Studio upload because no Gemini API key was supplied for browser-use.", "WARN")

        set_state(running=False, status="completed", finished_at=datetime.now().isoformat())
        log(f"Pipeline completed successfully. Final MP4: {final_video.resolve()}", "SUCCESS")

    except InterruptedError as exc:
        set_state(running=False, status="stopped", finished_at=datetime.now().isoformat(), error=str(exc))
        log(str(exc), "WARN")
    except Exception as exc:
        set_state(running=False, status="error", finished_at=datetime.now().isoformat(), error=str(exc))
        log(f"Pipeline failed: {exc}", "ERROR")


# ---------------------------------------------------------------------------
# Flask API Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    with _state_lock:
        snapshot = dict(_agent_state)
    return jsonify({"ok": True, "service": "Analog Horror Studio PC Agent", **snapshot})


@app.route("/logs", methods=["GET"])
def get_logs():
    with _log_lock:
        entries = list(_logs)
    with _state_lock:
        state = dict(_agent_state)
    return jsonify({
        "logs": entries,
        "running": state["running"],
        "status": state["status"],
        "topic": state["topic"],
        "progress": {
            "current": state["current_scene"],
            "total": state["total_scenes"],
        },
        "output_video": state["output_video"],
        "error": state["error"],
    })


@app.route("/run", methods=["POST"])
def run_job():
    with _state_lock:
        if _agent_state["running"]:
            return jsonify({"error": "A rendering job is already running."}), 409

    payload = request.get_json(silent=True) or {}
    script = payload.get("script")
    if not isinstance(script, list) or len(script) == 0:
        return jsonify({"error": "Invalid payload: 'script' must be a non-empty JSON array."}), 400

    worker = threading.Thread(target=_run_pipeline, args=(payload,), daemon=True)
    worker.start()
    return jsonify({"accepted": True, "scenes": len(script), "message": "PC agent job started."}), 202


@app.route("/stop", methods=["POST"])
def stop_job():
    _stop_event.set()
    log("Stop requested by web studio.", "WARN")
    return jsonify({"stopping": True})


@app.route("/logs/clear", methods=["POST"])
def clear_logs():
    with _log_lock:
        _logs.clear()
    return jsonify({"cleared": True})


if __name__ == "__main__":
    multiprocessing.freeze_support()
    log("Analog Horror Studio PC Agent listening on http://localhost:5000")
    log(f"Detected Chrome User Data Dir: {detect_chrome_user_data_dir()} (Profile 2)")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
