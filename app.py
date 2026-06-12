from dotenv import load_dotenv
load_dotenv(override=True)

import os
import hashlib
import asyncio
import socket
import shutil
import json

import cv2

if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    print("Warning: GEMINI_API_KEY not set. Visual summarization via Gemini will be disabled.")
import tempfile
import math
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import yt_dlp

from PIL import Image
from moviepy.editor import VideoFileClip

from lvlm import lvlm_inference_module

from langchain_core.runnables import RunnableLambda

from utils import (
    encode_image,
    getSubs,
    extract_and_save_frames_and_metadata,
    load_json_file
)


# =========================================================
# VIDEO QA STATE
# =========================================================

@dataclass
class VideoQA:
    rag_chain: any
    temp_video_path: Optional[str] = None
    current_timestamp: Optional[float] = None


@dataclass
class ProcessingState:
    stage: str = "Waiting for a video"
    frame_count: int = 0
    transcript_status: str = "Not started"
    embedding_status: str = "Not started"
    ready: bool = False
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    source_type: str = ""
    source_label: str = ""
    transcript_text: str = ""
    metadata_path: str = ""
    video_path: str = ""


@dataclass
class PreprocessResult:
    rag_chain: Any
    frame_count: int
    transcript_text: str
    transcript_status: str
    embedding_status: str
    metadata_path: str


# =========================================================
# CREATE RAG CHAIN
# =========================================================

def get_default_rag_chain(vid_metadata: Optional[List[dict]] = None):

    def _make_placeholder_metadata():

        placeholder_file = tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False
        )

        placeholder_path = placeholder_file.name

        placeholder_file.close()

        Image.new(
            "RGB",
            (640, 360),
            color=(96, 96, 96)
        ).save(placeholder_path)

        return {
            "transcript": "No indexed video data is available yet.",
            "extracted_frame_path": placeholder_path,
            "video_path": "",
            "mid_time_ms": 0.0,
        }

    metadata_source = vid_metadata or load_json_file(os.path.join("Data", "metadatas.json"))

    if not metadata_source:
        metadata_source = [_make_placeholder_metadata()]

    def run_query(user_query: str):

        selected_metadata = metadata_source[:4]

        frame_paths = [
            metadata.get("extracted_frame_path")
            for metadata in selected_metadata
            if metadata.get("extracted_frame_path") and os.path.exists(metadata.get("extracted_frame_path"))
        ]

        if not frame_paths:
            selected_metadata = [_make_placeholder_metadata()]
            frame_paths = [selected_metadata[0]["extracted_frame_path"]]

        contact_sheet = build_contact_sheet(frame_paths)

        prompt_input = {
            "prompt": (
                "You are analyzing a short video using a few representative key frames. "
                "Describe the visible action clearly and answer the user's question using only what you can see. "
                f"User question: {user_query}"
            ),
            "image": contact_sheet,
            "images": frame_paths,
            "frame_paths": frame_paths,
            "metadata": selected_metadata[0],
        }

        answer = lvlm_inference_module(prompt_input)

        return {
            "final_text_output": answer,
            "input_to_lvlm": prompt_input,
        }

    return RunnableLambda(run_query)


# =========================================================
# VIDEO PREPROCESSING
# =========================================================

def process_uploaded_video(video_path):

    return run_preprocessing_pipeline(video_path).rag_chain


def transcribe_video(video_path: str, transcript_path: str):

    print("Loading Whisper model...")

    try:
        import whisper as whisper_module
    except Exception:
        raise RuntimeError(
            "Whisper is not available. Install 'torch' and 'whisper' in the venv to enable transcription.\n"
            "For a CPU-only build on Windows, run:\n"
            "  pip install --index-url https://download.pytorch.org/whl/cpu torch\n"
            "  pip install openai-whisper\n"
        )

    whisper_model = whisper_module.load_model("tiny.en")

    print("Generating transcript...")

    result = whisper_model.transcribe(
        video_path,
        fp16=False,
        language="en",
        task="transcribe",
        temperature=0.0,
        best_of=1,
        beam_size=1,
        condition_on_previous_text=False,
    )

    vtt_content = getSubs(
        result["segments"],
        "vtt"
    )

    with open(transcript_path, "w") as f:
        f.write(vtt_content)

    print("Transcript generated!")

    return result


def create_processing_clip(video_path: str, max_duration_seconds: int = 10):

    if not video_path or not os.path.exists(video_path):
        return video_path, None

    try:

        with VideoFileClip(video_path) as video:

            if video.duration <= max_duration_seconds:
                return video_path, None

            temp_file = tempfile.NamedTemporaryFile(
                suffix=".mp4",
                delete=False
            )

            temp_path = temp_file.name
            temp_file.close()

            preview_clip = video.subclip(0, max_duration_seconds)

            preview_clip.write_videofile(
                temp_path,
                codec="libx264",
                audio_codec="aac",
                logger=None,
            )

        return temp_path, temp_path

    except Exception as exc:

        print(f"Warning: could not create capped processing clip: {exc}")

        return video_path, None


def extract_key_frames_and_metadata(
    video_path: str,
    extracted_frames_path: str,
    vid_dir: str,
    max_frames: int = 4,
):

    print("Extracting key frames...")

    os.makedirs(extracted_frames_path, exist_ok=True)

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise ValueError("Could not open video for frame extraction.")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

    if frame_count <= 0:
        frame_count = max_frames

    sample_count = max(1, min(max_frames, frame_count))
    step = max(1, frame_count // sample_count)

    vid_metadata = []

    try:
        for idx in range(sample_count):
            frame_index = min(idx * step, max(frame_count - 1, 0))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()

            if not success:
                continue

            image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)

            img_fname = f"frame_{idx}.jpg"
            img_fpath = os.path.join(extracted_frames_path, img_fname)
            cv2.imwrite(img_fpath, image)

            mid_time_ms = (frame_index / fps * 1000.0) if fps else float(idx * 1000)

            vid_metadata.append({
                "extracted_frame_path": img_fpath,
                "transcript": f"Representative frame {idx + 1}",
                "video_segment_id": idx,
                "video_path": video_path,
                "mid_time_ms": mid_time_ms,
            })

    finally:
        capture.release()

    metadata_path = os.path.join(vid_dir, "metadatas.json")

    if not vid_metadata:
        placeholder_path = os.path.join(vid_dir, "placeholder.jpg")

        if not os.path.exists(placeholder_path):
            Image.new(
                "RGB",
                (640, 360),
                color=(80, 80, 80)
            ).save(placeholder_path)

        vid_metadata = [{
            "extracted_frame_path": placeholder_path,
            "transcript": "Fallback placeholder frame",
            "video_segment_id": 0,
            "video_path": video_path,
            "mid_time_ms": 0.0,
        }]

    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        json.dump(vid_metadata, metadata_file)

    return vid_metadata, metadata_path


def extract_frames_and_metadata(
    video_path: str,
    transcript_path: str,
    extracted_frames_path: str,
    vid_dir: str,
    transcript_text: str,
):

    print("Extracting frames and metadata...")

    extract_and_save_frames_and_metadata(
        video_path,
        transcript_path,
        extracted_frames_path,
        vid_dir
    )

    print("Metadata extraction completed!")

    metadata_path = os.path.join(
        vid_dir,
        "metadatas.json"
    )

    vid_metadata = load_json_file(metadata_path)
    used_fallback = False
    if len(vid_metadata) == 0:

        print("No metadata extracted. Creating fallback chunk...")

        placeholder_path = os.path.join(
            vid_dir,
            "placeholder.jpg"
        )

        if not os.path.exists(placeholder_path):

            Image.new(
                "RGB",
                (640, 360),
                color=(80, 80, 80)
            ).save(placeholder_path)

        vid_metadata = [{
            "transcript": transcript_text,
            "extracted_frame_path": placeholder_path,
            "video_path": video_path,
            "mid_time_ms": 0.0
        }]

        used_fallback = True

    return vid_metadata, metadata_path, used_fallback


def create_vector_database(vid_metadata: List[dict]):
    print("Skipping vector database creation in fast Gemini mode.")


def run_preprocessing_pipeline(video_path: str) -> PreprocessResult:

    print("Starting video preprocessing...")

    vid_dir = "Data"

    os.makedirs(vid_dir, exist_ok=True)

    extracted_frames_path = os.path.join(
        vid_dir,
        "extracted_frame"
    )

    Path(extracted_frames_path).mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        vid_metadata, metadata_path = extract_key_frames_and_metadata(
            video_path=video_path,
            extracted_frames_path=extracted_frames_path,
            vid_dir=vid_dir,
            max_frames=4,
        )

        return PreprocessResult(
            rag_chain=get_default_rag_chain(vid_metadata),
            frame_count=len(vid_metadata),
            transcript_text="",
            transcript_status="Skipped",
            embedding_status="Skipped",
            metadata_path=metadata_path,
        )

    except Exception:
        raise


# =========================================================
# CREATE VIDEO CLIP
# =========================================================

def create_video_clip(video_path: str, start_time: float):

    try:

        if not video_path or not os.path.exists(video_path):
            return None

        temp_file = tempfile.NamedTemporaryFile(
            suffix='.mp4',
            delete=False
        )

        temp_path = temp_file.name

        temp_file.close()

        with VideoFileClip(video_path) as video:

            start_time = min(
                (float(start_time) / 1000.0) - 4.0,
                video.duration - 1
            )

            new_clip = video.subclip(start_time)

            new_clip.write_videofile(
                temp_path,
                codec='libx264',
                audio_codec='aac'
            )

        return temp_path

    except Exception as e:

        print(f"Error creating video clip: {e}")

        return None


def build_contact_sheet(image_paths, max_images=4, thumb_size=(320, 180)):

    usable_paths = [
        path for path in image_paths
        if path and os.path.exists(path)
    ][:max_images]

    if not usable_paths:
        return Image.new("RGB", thumb_size, color=(80, 80, 80))

    images = [
        Image.open(path).convert("RGB")
        for path in usable_paths
    ]

    try:
        columns = min(2, len(images))
        rows = math.ceil(len(images) / columns)
        sheet = Image.new(
            "RGB",
            (thumb_size[0] * columns, thumb_size[1] * rows),
            color=(24, 24, 24)
        )

        for index, image in enumerate(images):
            thumbnail = image.copy()
            thumbnail.thumbnail(thumb_size)

            row = index // columns
            column = index % columns
            offset_x = column * thumb_size[0] + (thumb_size[0] - thumbnail.width) // 2
            offset_y = row * thumb_size[1] + (thumb_size[1] - thumbnail.height) // 2
            sheet.paste(thumbnail, (offset_x, offset_y))

        return sheet

    finally:
        for image in images:
            image.close()


def get_launch_port(default_port: int = 7861, max_port: int = 7880) -> int:

    env_port = os.getenv("GRADIO_SERVER_PORT")

    if env_port:
        try:
            return int(env_port)
        except ValueError:
            print(f"Warning: invalid GRADIO_SERVER_PORT value {env_port!r}; falling back to auto selection.")

    for port in range(default_port, max_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port

    return default_port


def download_youtube_video(url: str) -> str:

    if not url or not url.strip():
        raise ValueError("A YouTube URL is required")

    os.makedirs("Data", exist_ok=True)

    output_path = os.path.join("Data", "youtube_video.mp4")

    ydl_opts = {
        "format": "mp4",
        "outtmpl": output_path,
        "quiet": False,
        "noplaylist": True,
        "merge_output_format": "mp4",
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return output_path


def normalize_uploaded_video(uploaded_video):

    if uploaded_video is None:
        return None

    source_path = None

    if isinstance(uploaded_video, str):
        source_path = uploaded_video

    elif hasattr(uploaded_video, "name"):
        source_path = uploaded_video.name

    elif isinstance(uploaded_video, dict):
        source_path = uploaded_video.get("name") or uploaded_video.get("path")

    else:
        source_path = str(uploaded_video)

    if not source_path or not os.path.exists(source_path):
        return None

    return make_browser_safe_video_copy(source_path)


def make_browser_safe_video_copy(source_path):

    source_abs = os.path.abspath(source_path)
    source_stat = os.stat(source_abs)
    source_key = hashlib.md5(
        f"{source_abs}:{source_stat.st_size}:{source_stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:12]

    safe_dir = os.path.join(tempfile.gettempdir(), "video_analyzer_uploads")
    os.makedirs(safe_dir, exist_ok=True)

    safe_path = os.path.join(
        safe_dir,
        f"{Path(source_abs).stem}_{source_key}_safe{Path(source_abs).suffix}"
    )

    if os.path.exists(safe_path):
        return safe_path

    try:
        shutil.copy2(source_abs, safe_path)
        return safe_path

    except Exception as exc:
        print(f"Warning: could not create browser-safe video copy: {exc}")
        return source_abs


def resolve_video_source(uploaded_video, youtube_url):

    video_path = normalize_uploaded_video(uploaded_video)
    youtube_url = (youtube_url or "").strip()

    if youtube_url:

        print("Downloading YouTube video...")

        return download_youtube_video(youtube_url)

    return video_path


def build_processing_status_markdown(status: ProcessingState) -> str:

    error_block = ""
    warnings_block = ""

    if status.warnings:
        warnings_block = (
            "\n\n---\n\n"
            "**Warnings**\n"
            + "\n".join(f"- {warning}" for warning in status.warnings)
        )

    if status.error:
        error_block = (
            "\n\n---\n\n"
            f"**Error**  \n"
            f"{status.error}"
        )

    ready_line = "Ready for questions!" if status.ready else "Processing not finished."

    return (
        "### Current Processing Stage\n"
        f"- **Stage:** {status.stage}\n"
        f"- **Source:** {status.source_label or 'Not selected'}\n"
        f"- **Frames extracted:** {status.frame_count}\n"
        f"- **Transcript:** {status.transcript_status}\n"
        f"- **Embeddings:** {status.embedding_status}\n"
        f"- **Status:** {ready_line}"
        f"{warnings_block}"
        f"{error_block}"
    )


def make_locked_controls():
    return (
        gr.update(interactive=False, placeholder="Process a video first to ask questions."),
        gr.update(interactive=False),
    )


def make_unlocked_controls():
    return (
        gr.update(interactive=True, placeholder="Ask anything about the video..."),
        gr.update(interactive=True),
    )


def preview_source_upload(uploaded_video):

    if uploaded_video is None:
        return None

    return normalize_uploaded_video(uploaded_video)


def clear_status():

    return ProcessingState()


# =========================================================
# CLEANUP
# =========================================================

def cleanup_temp_file(video_qa: VideoQA):

    if (
        video_qa.temp_video_path and
        os.path.exists(video_qa.temp_video_path)
    ):

        try:
            os.unlink(video_qa.temp_video_path)

        except Exception as e:
            print(f"Cleanup error: {e}")


# =========================================================
# PROCESS QUERY
# =========================================================

def process_query(video_qa: VideoQA, query: str, chat_history=None):

    cleanup_temp_file(video_qa)

    if chat_history is None:
        chat_history = []

    rag_response = video_qa.rag_chain.invoke(query)

    metadata = rag_response['input_to_lvlm']['metadata']

    raw_output = rag_response.get(
        'final_text_output',
        ''
    )

    if (
        "<|start_header_id|>assistant<|end_header_id|>"
        in raw_output
    ):

        answer = raw_output.split(
            "<|start_header_id|>assistant<|end_header_id|>"
        )[1].strip()

    elif "<|begin_of_text|>" in raw_output:

        answer = raw_output.split(
            "<|begin_of_text|>"
        )[1].strip()

    else:

        answer = raw_output.strip()

    if not answer:
        answer = "No meaningful response generated."

    timestamp = metadata.get('mid_time_ms', 0.0)

    video_path = metadata.get('video_path', '')

    video_qa.temp_video_path = create_video_clip(
        video_path,
        timestamp
    )

    video_qa.current_timestamp = timestamp

    response = (
        f"**Answer:** {answer}\n\n"
        f"**Timestamp:** `{timestamp / 1000.0:.1f}s`"
    )

    chat_history = list(chat_history)

    chat_history.extend([
        {"role": "user", "content": query},
        {"role": "assistant", "content": response},
    ])

    return (
        chat_history,
        video_qa,
        video_qa.temp_video_path
    )


# =========================================================
# CREATE UI
# =========================================================

def create_demo():

    def init_state():
        return VideoQA(rag_chain=get_default_rag_chain())

    def init_processing_state():
        return ProcessingState()

    def build_initial_controls():
        return (
            gr.update(interactive=False, placeholder="Process a video first to ask questions."),
            gr.update(interactive=False),
        )

    def build_ready_controls():
        return (
            gr.update(interactive=True, placeholder="Ask anything about the video..."),
            gr.update(interactive=True),
        )

    theme = gr.themes.Soft()

    css = """
    #app-shell {
        max-width: 1440px;
        margin: 0 auto;
    }
    .app-title {
        text-align: left;
        padding: 0.25rem 0 0.75rem 0;
    }
    .app-title h1 {
        font-size: clamp(2rem, 3vw, 3.4rem);
        font-weight: 800;
        letter-spacing: -0.04em;
        margin-bottom: 0.25rem;
    }
    .app-subtitle {
        color: rgba(226, 232, 240, 0.78);
        font-size: 1.02rem;
        margin: 0;
    }
    .workflow-strip {
        border-radius: 20px;
        padding: 0.9rem 1rem;
        background: linear-gradient(135deg, rgba(15,23,42,0.88), rgba(30,41,59,0.8));
        border: 1px solid rgba(148,163,184,0.16);
        color: #e2e8f0;
        margin: 0.75rem 0 1rem 0;
    }
    #control-card, #chat-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 24px;
        padding: 1.1rem;
        box-shadow: 0 24px 60px rgba(2, 6, 23, 0.38);
        backdrop-filter: blur(18px);
    }
    #status-card {
        background: rgba(15, 23, 42, 0.66);
        border-radius: 20px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        padding: 0.75rem 0.9rem;
    }
    #video-preview {
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.18);
    }
    #chatbot {
        min-height: 520px;
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }
    #error-banner {
        border-radius: 16px;
        background: rgba(127, 29, 29, 0.25);
        border: 1px solid rgba(248, 113, 113, 0.35);
        color: #fecaca;
        padding: 0.75rem 0.9rem;
    }
    .gr-button {
        border-radius: 14px !important;
    }
    """

    def reset_ui_state():
        ui_state = init_processing_state()
        return (
            None,
            ui_state,
            [],
            build_processing_status_markdown(ui_state),
            gr.update(value="", visible=False),
            gr.update(value=None),
            *build_initial_controls(),
            gr.update(interactive=True),
        )

    def source_mode_changed(mode):
        ui_state = init_processing_state()
        return (
            gr.update(visible=(mode == "YouTube URL")),
            None,
            ui_state,
            [],
            build_processing_status_markdown(ui_state),
            gr.update(value="", visible=False),
            gr.update(value=None),
            *build_initial_controls(),
            gr.update(interactive=True),
        )

    def process_video_workflow(
        current_video_state,
        current_ui_state,
        source_mode,
        uploaded_video,
        youtube_url,
    ):

        ui_state = init_processing_state()
        ui_state.source_type = source_mode
        ui_state.source_label = "YouTube URL" if source_mode == "YouTube URL" else "Uploaded video"
        ui_state.transcript_status = "Skipped"
        ui_state.embedding_status = "Skipped"

        def emit(
            video_state_value,
            preview_value,
            chatbot_value=None,
            error_value="",
            error_visible=False,
        ):
            return (
                video_state_value,
                ui_state,
                chatbot_value if chatbot_value is not None else [],
                build_processing_status_markdown(ui_state),
                gr.update(value=error_value, visible=error_visible),
                gr.update(value=preview_value),
                *build_initial_controls(),
                gr.update(interactive=False),
            )

        try:
            if source_mode == "YouTube URL":

                if not (youtube_url or "").strip():
                    raise ValueError("Paste a YouTube URL before processing.")

                ui_state.stage = "Downloading video..."
                yield emit(None, None)

                video_path = download_youtube_video(youtube_url.strip())

            else:

                ui_state.stage = "Preparing uploaded video..."
                yield emit(None, None)

                video_path = normalize_uploaded_video(uploaded_video)

                if not video_path:
                    raise ValueError("Upload a video before processing.")

                if not os.path.exists(video_path):
                    raise ValueError("Unsupported video or missing file.")

            ui_state.video_path = video_path
            yield emit(None, video_path)

            ui_state.stage = "Extracting key frames..."
            yield emit(None, video_path)

            vid_dir = "Data"
            extracted_frames_path = os.path.join(vid_dir, "extracted_frame")

            Path(extracted_frames_path).mkdir(parents=True, exist_ok=True)

            vid_metadata, metadata_path = extract_key_frames_and_metadata(
                video_path=video_path,
                extracted_frames_path=extracted_frames_path,
                vid_dir=vid_dir,
            )

            ui_state.frame_count = len(vid_metadata)
            ui_state.metadata_path = metadata_path

            ui_state.stage = "Preparing Gemini summary..."
            yield emit(None, video_path)

            ui_state.embedding_status = "Skipped"
            ui_state.stage = "Ready for questions!"
            ui_state.ready = True

            new_state = VideoQA(rag_chain=get_default_rag_chain(vid_metadata))

            yield (
                new_state,
                ui_state,
                [],
                build_processing_status_markdown(ui_state),
                gr.update(value="", visible=False),
                gr.update(value=video_path),
                *build_ready_controls(),
                gr.update(interactive=True),
            )

        except Exception as exc:

            message = str(exc)

            if "Upload a video" in message:
                message = "Unsupported video or no local upload was provided."
            elif "Paste a YouTube URL" in message:
                message = "No YouTube URL was provided."

            ui_state.stage = "Processing failed"
            ui_state.error = message
            ui_state.ready = False

            yield (
                None,
                ui_state,
                [],
                build_processing_status_markdown(ui_state),
                gr.update(value=f"<div><strong>Processing failed:</strong> {message}</div>", visible=True),
                gr.update(value=None),
                *build_initial_controls(),
                gr.update(interactive=True),
            )

    def wrapped_process_query(video_state, query, chat_history):

        if video_state is None:
            empty_state = init_processing_state()
            return (
                chat_history or [],
                None,
                None,
            )

        if chat_history is None:
            chat_history = []

        return process_query(video_state, query, chat_history)

    def clear_fn():

        ui_state = init_processing_state()

        return (
            [],
            None,
            ui_state,
            build_processing_status_markdown(ui_state),
            gr.update(value="", visible=False),
            gr.update(value=None),
            *build_initial_controls(),
            gr.update(interactive=True),
        )

    with gr.Blocks(
        theme=theme,
        css=css,
        title="Multimodal Video Intelligence System",
        elem_id="app-shell",
    ) as demo:

        with gr.Column(elem_id="hero"):
            gr.Markdown(
                "# Multimodal Video Intelligence System\n"
                "Ask questions about uploaded videos or YouTube content using AI."
            )
            gr.Markdown(
                "<div class='workflow-strip'><strong>Step 1</strong> → Upload/Paste URL &nbsp;&nbsp;"
                "<strong>Step 2</strong> → Click <strong>Process Video</strong> &nbsp;&nbsp;"
                "<strong>Step 3</strong> → Ask Questions</div>"
            )

        with gr.Row(equal_height=True):

            with gr.Column(scale=4, min_width=360, elem_id="control-card"):

                gr.Markdown("### Source")

                source_mode = gr.Radio(
                    choices=["Upload Video", "YouTube URL"],
                    value="Upload Video",
                    label="Choose a source",
                )

                with gr.Column(visible=False) as youtube_section:
                    youtube_url = gr.Textbox(
                        label="YouTube URL",
                        placeholder="Paste a YouTube link here...",
                    )

                video_preview = gr.Video(
                    label="Video upload / preview",
                    height=300,
                    interactive=True,
                    autoplay=True,
                    elem_id="video-preview",
                )

                process_btn = gr.Button(
                    "Process Video",
                    variant="primary",
                )

                with gr.Accordion("Processing Status", open=True, elem_id="status-card"):
                    status_panel = gr.Markdown(
                        build_processing_status_markdown(init_processing_state()),
                        elem_id="status-panel",
                    )
                    error_banner = gr.Markdown(
                        visible=False,
                        elem_id="error-banner",
                    )

            with gr.Column(scale=6, min_width=520, elem_id="chat-card"):

                gr.Markdown("### Conversation")

                chatbot = gr.Chatbot(
                    height=560,
                    elem_id="chatbot",
                )

                with gr.Row():
                    query = gr.Textbox(
                        label="Ask a question",
                        placeholder="Process a video first to ask questions.",
                        interactive=False,
                    )

                    submit_btn = gr.Button(
                        "Ask",
                        variant="primary",
                        interactive=False,
                    )

                gr.Markdown(
                    "Tip: questions work best after the video finishes processing and the status shows Ready for questions!"
                )

        video_state = gr.State(None)
        ui_state = gr.State(init_processing_state())

        source_mode.change(
            source_mode_changed,
            inputs=source_mode,
            outputs=[
                youtube_section,
                video_state,
                ui_state,
                chatbot,
                status_panel,
                error_banner,
                video_preview,
                query,
                submit_btn,
                process_btn,
            ],
        )

        video_preview.change(
            preview_source_upload,
            inputs=video_preview,
            outputs=video_preview,
        )

        process_btn.click(
            process_video_workflow,
            inputs=[video_state, ui_state, source_mode, video_preview, youtube_url],
            outputs=[
                video_state,
                ui_state,
                chatbot,
                status_panel,
                error_banner,
                video_preview,
                query,
                submit_btn,
                process_btn,
            ],
        )

        submit_btn.click(
            wrapped_process_query,
            inputs=[video_state, query, chatbot],
            outputs=[chatbot, video_state, video_preview],
        )

        gr.Examples(
            examples=[
                ["Summarize the video"],
                ["What is the speaker talking about?"],
                ["Describe the scene"],
                ["What happens at 1 minute?"],
            ],
            inputs=query,
            label="Try these questions",
        )

        gr.Button("Clear").click(
            clear_fn,
            outputs=[
                chatbot,
                video_state,
                ui_state,
                status_panel,
                error_banner,
                video_preview,
                query,
                submit_btn,
                process_btn,
            ],
        )

        demo.load(
            reset_ui_state,
            None,
            [
                video_state,
                ui_state,
                chatbot,
                status_panel,
                error_banner,
                video_preview,
                query,
                submit_btn,
                process_btn,
            ],
        )

    return demo


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    demo = create_demo()

    demo.launch(
        server_name="127.0.0.1",
        server_port=get_launch_port()
    )