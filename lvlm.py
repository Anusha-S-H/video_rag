import base64
import json
import os
import urllib.error
import urllib.request
from io import BytesIO
from dotenv import load_dotenv

load_dotenv(override=True)

from PIL import Image

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


def _get_gemini_api_key():
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")

    if not api_key:
        raise ValueError(
            "Missing GEMINI_API_KEY environment variable."
        )

    return api_key


def _image_to_inline_part(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {
        "inline_data": {
            "mime_type": "image/jpeg",
            "data": encoded_image,
        }
    }


def _extract_gemini_text(response_payload):
    candidates = response_payload.get("candidates", [])

    for candidate in candidates:
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                return text.strip()

    return ""


def lvlm_inference_module(result):
    try:
        images = result.get("images")

        if images:
            normalized_images = []

            for image in images:

                if isinstance(image, str):
                    image = Image.open(image).convert("RGB")
                elif isinstance(image, Image.Image):
                    image = image.convert("RGB")

                normalized_images.append(image)

            images = normalized_images

        else:
            image = result["image"]

            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            elif isinstance(image, Image.Image):
                image = image.convert("RGB")

            images = [image]

        prompt = result.get(
            "prompt",
            "Describe the visible content in these images in plain language."
        )

        request_body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        *[_image_to_inline_part(image) for image in images],
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 120,
            },
        }

        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?key={_get_gemini_api_key()}"
        )

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            response_payload = json.loads(response.read().decode("utf-8"))

        answer = _extract_gemini_text(response_payload)

        if not answer:
            return "No meaningful visual description could be generated."

        return f"Visual summary: {answer}"

    except urllib.error.HTTPError as e:
        try:
            error_payload = json.loads(e.read().decode("utf-8"))
            error_message = error_payload.get("error", {}).get("message", str(e))
        except Exception:
            error_message = str(e)

        return f"Error during inference: {error_message}"

    except Exception as e:
        return f"Error during inference: {str(e)}"