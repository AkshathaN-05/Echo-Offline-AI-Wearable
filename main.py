# ============================================================
# Echo - An Offline AI Wearable for Memory Support
#
# main.py
#
# STAGE 1 STORAGE ARCHITECTURE
#
# ESP32:
#   - Camera
#   - Speaker
#   - Onboard microphone
#   - Physical button
#   - Wi-Fi
#   - Permanent SD storage
#   - Caretaker portal
#
# Laptop:
#   - Face detection
#   - Face recognition
#   - Vosk speech recognition
#   - Piper text-to-speech
#   - Temporary processing only
#
# Permanent storage:
#   ESP32 SD card
#
# /echo/
#   known/
#   pending/
#   logs/
#
# ============================================================

import os
import warnings

warnings.filterwarnings("ignore")

import face_recognition
import numpy as np
import cv2
import time
from PIL import Image
from io import BytesIO

from datetime import datetime

import sys
import time
import json
import subprocess
import requests
from vosk import Model, KaldiRecognizer

import wave


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

global LATEST_PENDING_FILE
# ============================================================
# CONFIGURATION
# ============================================================

ESP32_URL = "http://192.168.4.1"

VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"

SPEECH_FILE = "speech.wav"

PIPER_EXE = r"piper\piper.exe"

PIPER_MODEL = (
    r"piper\models\en_US-lessac-medium.onnx"
)

RECOGNITION_THRESHOLD = 0.6

POLL_INTERVAL = 0.2

CARETAKER_POLL_SLEEP = 0.15

LISTEN_WINDOW_SECONDS = 2


# ============================================================
# LOGGING
# ============================================================

def log(tag, message):
    print(f"[ECHO][{tag}] {message}")


# ============================================================
# ESP32 REQUEST HELPERS
# ============================================================

def esp32_get(path, timeout=5, params=None):
    try:
        return requests.get(
            ESP32_URL + path,
            params=params,
            timeout=timeout
        )

    except requests.exceptions.RequestException as e:
        log(
            "ERROR",
            f"ESP32 GET failed {path}: {e}"
        )
        return None


def esp32_post(path, timeout=8, data=None, files=None):
    try:
        return requests.post(
            ESP32_URL + path,
            data=data,
            files=files,
            timeout=timeout
        )

    except requests.exceptions.RequestException as e:
        log(
            "ERROR",
            f"ESP32 POST failed {path}: {e}"
        )
        return None


# ============================================================
# ESP32 SD STORAGE
# ============================================================

def safe_filename(name, relationship):
    name = clean_text(name).lower()
    relationship = clean_text(
        relationship
    ).lower()

    name = name.replace(" ", "_")
    relationship = relationship.replace(" ", "_")

    return f"{name}__{relationship}"


def profile_json_filename(name, relationship):
    return safe_filename(
        name,
        relationship
    ) + ".json"


def profile_image_filename(name, relationship):
    return safe_filename(
        name,
        relationship
    ) + ".jpg"


def save_profile_to_esp32(
    name,
    relationship,
    context,
    encoding,
    image_bytes
):
    """
    Save a known person's profile, face encoding, and image
    to the ESP32 SD card.
    """

    name = clean_text(name)
    relationship = clean_text(relationship)
    context = clean_text(context)

    if not name or not relationship:
        log("STORAGE", "Name or relationship is missing")
        return False

    if image_bytes is None or not image_bytes:
        log("STORAGE", "Profile image is empty")
        return False

    try:
        encoding = np.asarray(encoding, dtype=np.float64).reshape(-1)

        if len(encoding) != 128:
            log(
                "STORAGE",
                f"Invalid face encoding length: {len(encoding)}"
            )
            return False

        if not np.all(np.isfinite(encoding)):
            log("STORAGE", "Face encoding contains invalid values")
            return False

    except (TypeError, ValueError) as e:
        log("STORAGE", f"Invalid face encoding: {e}")
        return False

    json_filename = profile_json_filename(name, relationship)
    image_filename = profile_image_filename(name, relationship)

    encoding_text = ",".join(
        f"{float(value):.10f}"
        for value in encoding
    )

    # Keep the same line-based format expected by the current
    # Python-to-ESP32 profile-saving protocol.
    body = "\n".join([
        f"filename={json_filename}",
        f"name={name}",
        f"relationship={relationship}",
        f"context={context}",
        f"encoding={encoding_text}"
    ])

    # Step 1: Save profile details and encoding.
    response = esp32_post(
        "/storage/saveProfile",
        timeout=15,
        data=body
    )

    if response is None:
        log("STORAGE", "ESP32 did not respond to profile save")
        return False

    if response.status_code != 200:
        log(
            "STORAGE",
            f"Profile save failed: HTTP {response.status_code}"
        )
        log("STORAGE", response.text[:300])
        return False

    # Step 2: Upload the profile image.
    try:
        response = requests.post(
            ESP32_URL + "/storage/uploadKnownImage",
            params={"file": image_filename},
            files={
                "file": (
                    image_filename,
                    BytesIO(image_bytes),
                    "image/jpeg"
                )
            },
            timeout=20
        )

    except requests.exceptions.RequestException as e:
        log("STORAGE", f"Known image upload failed: {e}")
        log(
            "STORAGE",
            "The profile may already have been saved; "
            "check the SD card before retrying."
        )
        return False

    if response.status_code != 200:
        log(
            "STORAGE",
            f"Known image upload failed: HTTP {response.status_code}"
        )
        log(
            "STORAGE",
            "The profile may already have been saved; "
            "check the SD card before retrying."
        )
        return False

    log(
        "STORAGE",
        f"Profile and image saved to ESP32 SD: {name}"
    )
    return True


def load_database():
    """
    Load known-person profiles from the ESP32 SD card.
    Face encodings are kept in laptop RAM for recognition.
    """

    global _known_encodings
    global _known_labels
    global _known_contexts

    _known_encodings = []
    _known_labels = []
    _known_contexts = []

    response = esp32_get(
        "/storage/listProfiles",
        timeout=5
    )

    if response is None:
        log("DB", "Could not contact ESP32 storage")
        return _known_encodings, _known_labels, _known_contexts

    if response.status_code != 200:
        log(
            "DB",
            f"Profile list failed: HTTP {response.status_code}"
        )
        return _known_encodings, _known_labels, _known_contexts

    try:
        profile_files = response.json()

        if not isinstance(profile_files, list):
            raise ValueError("Profile list must be a JSON list")

    except (ValueError, json.JSONDecodeError) as e:
        log("DB", f"Invalid profile list response: {e}")
        log("DB", f"ESP32 response: {response.text[:200]}")
        return _known_encodings, _known_labels, _known_contexts

    log("DB", f"Profiles found on ESP32 SD: {len(profile_files)}")

    for filename in profile_files:
        if not isinstance(filename, str):
            log("DB", f"Skipping invalid filename: {filename!r}")
            continue

        if not filename.lower().endswith(".json"):
            log("DB", f"Skipping non-JSON profile: {filename}")
            continue

        try:
            response = esp32_get(
                "/storage/profile",
                timeout=5,
                params={"file": filename}
            )

            if response is None:
                log("DB", f"No response while loading {filename}")
                continue

            if response.status_code != 200:
                log(
                    "DB",
                    f"Could not load {filename}: "
                    f"HTTP {response.status_code}"
                )
                continue

            data = response.json()

            if not isinstance(data, dict):
                log("DB", f"Skipping {filename}: profile is not a JSON object")
                continue

            name = clean_text(data.get("name", ""))
            relationship = clean_text(data.get("relationship", ""))
            context = clean_text(data.get("context", ""))
            encoding = data.get("encoding", [])

            if not name or not relationship:
                log("DB", f"Skipping {filename}: missing name or relationship")
                continue

            if not isinstance(encoding, list) or len(encoding) != 128:
                count = len(encoding) if isinstance(encoding, list) else "invalid"
                log(
                    "DB",
                    f"Skipping {filename}: encoding has {count} values"
                )
                continue

            encoding = np.asarray(encoding, dtype=np.float64)

            if not np.all(np.isfinite(encoding)):
                log("DB", f"Skipping {filename}: encoding has invalid values")
                continue

            if relationship.lower().startswith(("ur ", "your ")):
                label = f"{name}, {relationship}"
            else:
                label = f"{name}, your {relationship}"

            _known_encodings.append(encoding)
            _known_labels.append(label)
            _known_contexts.append(context)

            log("DB", f"Loaded: {label}")

        except (ValueError, TypeError, KeyError) as e:
            log("DB", f"Invalid profile {filename}: {e}")

        except Exception as e:
            log("DB", f"Could not load {filename}: {e}")

    log(
        "DB",
        f"Database ready - {len(_known_labels)} faces loaded"
    )

    return _known_encodings, _known_labels, _known_contexts

def find_existing_person(encoding, threshold=0.50):
    """
    Return the saved person's label if the new face
    matches an existing face encoding.
    Otherwise, return None.
    """
    if not _known_encodings:
        return None

    distances = face_recognition.face_distance(
        np.asarray(_known_encodings),
        np.asarray(encoding)
    )

    best_index = int(np.argmin(distances))
    best_distance = float(distances[best_index])

    log(
        "ENROLL",
        f"Closest saved face distance: {best_distance:.4f}"
    )

    if best_distance <= threshold:
        return _known_labels[best_index]

    return None

# ============================================================
# TEXT TO SPEECH
# ============================================================

def speak_text(text):
    log("AUDIO", text)

    try:
        subprocess.run(
            [
                PIPER_EXE,
                "-m",
                PIPER_MODEL,
                "-f",
                SPEECH_FILE
            ],
            input=text.encode("utf-8"),
            check=True
        )

        with open(SPEECH_FILE, "rb") as f:
            response = requests.post(
                ESP32_URL + "/uploadSpeech",
                files={
                    "file": ("speech.wav", f, "audio/wav")
                },
                timeout=30
            )

        if response.status_code == 200:
            log("AUDIO", "Speech uploaded successfully")
        else:
            log(
                "ERROR",
                f"ESP32 replied {response.status_code}"
            )

    except requests.exceptions.RequestException as e:
        log("ERROR", f"Speech upload failed: {e}")

    except Exception as e:
        log("ERROR", f"Speech generation/playback failed: {e}")

    finally:
        try:
            if os.path.isfile(SPEECH_FILE):
                os.remove(SPEECH_FILE)
                log("AUDIO", "Temporary local speech file deleted")
        except OSError as e:
            log("WARN", f"Could not delete local speech file: {e}")


# ============================================================
# INTERACTION LOG
# ============================================================

def log_recognition(
    name,
    relationship,
    context,
    confidence
):

    try:

        now = datetime.now()

        entry = {
            "timestamp":
                now.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "name":
                name,

            "relationship":
                relationship,

            "context":
                context,

            "confidence":
                round(
                    confidence,
                    1
                )
        }

        entry_json = json.dumps(
            entry,
            ensure_ascii=False
        )

        date_string = now.strftime(
            "%Y-%m-%d"
        )

        response = requests.post(
            ESP32_URL +
            "/storage/saveLog",

            params={
                "date": date_string,
                "entry": entry_json
            },

            timeout=5
        )

        if response.status_code == 200:

            log(
                "LOG",
                "Interaction saved to "
                "ESP32 SD"
            )

        else:

            log(
                "ERROR",
                f"ESP32 log save failed: "
                f"HTTP {response.status_code}"
            )

    except requests.exceptions.RequestException as e:

        log(
            "ERROR",
            f"Could not contact ESP32 for log: {e}"
        )

    except Exception as e:

        log(
            "ERROR",
            f"Could not write interaction log: {e}"
        )


# ============================================================
# VOICE TRIGGER
# ============================================================

vosk_model = Model(
    VOSK_MODEL_PATH
)

recognizer = KaldiRecognizer(
    vosk_model,
    16000
)


def listen_for_command(listen_seconds=LISTEN_WINDOW_SECONDS):
    log("VOICE", "Requesting audio from Echo microphone...")

    try:
        response = requests.get(
            ESP32_URL + "/recordAudio",
            timeout=listen_seconds + 5
        )

        if response.status_code != 200:
            log(
                "VOICE",
                f"ESP32 microphone returned HTTP {response.status_code}"
            )
            return False

        audio_data = response.content

        if len(audio_data) < 44:
            log("VOICE", "Invalid or empty audio received")
            return False

        log("VOICE", f"Received {len(audio_data)} bytes")

        with wave.open(BytesIO(audio_data), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frames = wav_file.readframes(wav_file.getnframes())

        log(
            "VOICE",
            f"WAV: {sample_rate} Hz, {channels} channel, "
            f"{sample_width * 8}-bit"
        )

        if sample_rate != 16000:
            log("VOICE", f"Unexpected sample rate: {sample_rate}")
            return False

        if channels != 1:
            log("VOICE", f"Unexpected channel count: {channels}")
            return False

        if sample_width != 2:
            log("VOICE", f"Unexpected sample width: {sample_width * 8}-bit")
            return False

        recognizer.Reset()
        chunk_size = 4000
        heard_anything = False

        for i in range(0, len(frames), chunk_size):
            chunk = frames[i:i + chunk_size]

            if recognizer.AcceptWaveform(chunk):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").lower().strip()

                if text:
                    heard_anything = True
                    log("VOICE", f"Heard: {text}")

                    if is_trigger(text):
                        log("VOICE", "Recognition command detected")
                        return True

        final_result = json.loads(recognizer.FinalResult())
        final_text = final_result.get("text", "").lower().strip()

        if final_text:
            heard_anything = True
            log("VOICE", f"Heard (final): {final_text}")

            if is_trigger(final_text):
                log("VOICE", "Recognition command detected")
                return True

        if not heard_anything:
            log("VOICE", "Vosk did not recognize any speech")
        else:
            log(
                "VOICE",
                "Speech detected, but no recognition command"
            )

        return False

    except requests.exceptions.RequestException as e:
        log("VOICE", f"Could not contact Echo microphone: {e}")
        return False

    except Exception as e:
        log("VOICE", f"Microphone processing error: {e}")
        return False

    finally:
        # Small delay before the next microphone request.
        time.sleep(0.5)


def is_trigger(text):
    normalized = text.lower().strip()

    normalized = normalized.replace("who's", "who is")
    normalized = normalized.replace("whos", "who is")
    normalized = normalized.replace("whose", "who is")
    normalized = " ".join(normalized.split())

    # Trigger on any of these words or phrases.
    trigger_words = {"who", "is", "this", "please"}
    words = set(normalized.split())

    if words & trigger_words:
        return True

    trigger_phrases = [
        "who is this",
        "is",
        "who",
        "this",
        "who is that",
        "who is he",
        "who is she",
        "who is this person",
        "who is that person",
        "please this",
    ]

    return any(phrase in normalized for phrase in trigger_phrases)

# ============================================================
# PHYSICAL BUTTON
# ============================================================

def check_physical_button():

    try:

        response = requests.get(
            ESP32_URL +
            "/buttonStatus",
            timeout=1
        )

        if response.status_code == 200:

            return (
                response.text.strip()
                == "1"
            )

        return False

    except requests.exceptions.RequestException:

        return False

    except Exception as e:

        log(
            "BUTTON",
            f"Button check error: {e}"
        )

        return False


# ============================================================
# HELPERS
# ============================================================

def clean_text(text):

    if text is None:
        return ""

    return " ".join(
        str(text)
        .strip()
        .split()
    )


def make_save_message(
    name,
    relationship
):

    name = clean_text(
        name
    ).title()

    relationship = clean_text(
        relationship
    ).lower()

    if (
        relationship.startswith("ur ")
        or
        relationship.startswith("your ")
    ):

        return (
            f"{name} registered as "
            f"{relationship}"
        )

    return (
        f"{name} registered as your "
        f"{relationship}"
    )


def label_from_filename(
    filename
):

    raw_name = os.path.splitext(
        filename
    )[0]

    if "__" in raw_name:

        name_part, relationship_part = (
            raw_name.split(
                "__",
                1
            )
        )

        name = (
            name_part
            .replace("_", " ")
            .title()
        )

        relationship = (
            relationship_part
            .replace("_", " ")
            .strip()
            .lower()
        )

        if (
            relationship.startswith("ur ")
            or
            relationship.startswith("your ")
        ):

            return (
                f"{name}, "
                f"{relationship}"
            )

        return (
            f"{name}, your "
            f"{relationship}"
        )

    return (
        raw_name
        .replace("_", " ")
        .title()
    )


def save_valid_jpeg(
    image_bytes,
    save_path
):

    try:

        with open(
            save_path,
            "wb"
        ) as f:

            f.write(
                image_bytes
            )

    except Exception:

        img = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        img.save(
            save_path,
            "JPEG",
            quality=95
        )

        img.close()


def load_rgb_image(
    image_path
):

    img = cv2.imread(
        image_path,
        cv2.IMREAD_COLOR
    )

    if img is None or img.size == 0:

        raise ValueError(
            f"Could not read image: "
            f"{image_path}"
        )

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = np.asarray(
        img,
        dtype=np.uint8
    )

    img = np.ascontiguousarray(
        img
    )

    return img


def load_rgb_from_bytes(
    image_bytes
):

    array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            "Could not decode JPEG"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = np.asarray(
        image,
        dtype=np.uint8
    )

    return np.ascontiguousarray(
        image
    )


def enhance_for_detection(
    image
):

    try:

        lab = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2LAB
        )

        l, a, b = cv2.split(
            lab
        )

        clahe = cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        lab = cv2.merge(
            (l, a, b)
        )

        enhanced = cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2RGB
        )

        return np.ascontiguousarray(
            enhanced
        )

    except Exception as e:

        log(
            "WARN",
            f"Image enhancement skipped: {e}"
        )

        return image


def select_main_face(
    face_locations,
    image_shape
):

    if not face_locations:
        return None

    img_h, img_w = (
        image_shape[:2]
    )

    image_center_x = (
        img_w / 2
    )

    image_center_y = (
        img_h / 2
    )

    max_distance = np.sqrt(
        image_center_x ** 2 +
        image_center_y ** 2
    )

    best_face = None

    best_score = -1

    for face in face_locations:

        top, right, bottom, left = face

        face_width = (
            right - left
        )

        face_height = (
            bottom - top
        )

        face_area = (
            face_width *
            face_height
        )

        face_center_x = (
            left + right
        ) / 2

        face_center_y = (
            top + bottom
        ) / 2

        center_distance = np.sqrt(
            (
                face_center_x -
                image_center_x
            ) ** 2
            +
            (
                face_center_y -
                image_center_y
            ) ** 2
        )

        center_score = max(
            0.0,
            1 -
            (
                center_distance /
                max_distance
            )
        )

        size_score = (
            face_area /
            (
                img_w *
                img_h
            )
        )

        final_score = (
            0.65 *
            size_score
            +
            0.35 *
            center_score
        )

        if final_score > best_score:

            best_score = (
                final_score
            )

            best_face = face

    return best_face


def detect_and_encode_face(
    image,
    source_label="",
    try_cnn=True
):

    candidates = [
        image
    ]

    enhanced = (
        enhance_for_detection(
            image
        )
    )

    if not np.array_equal(
        enhanced,
        image
    ):

        candidates.append(
            enhanced
        )

    models = (
        ["hog", "cnn"]
        if try_cnn
        else ["hog"]
    )

    for candidate in candidates:

        for model in models:

            try:

                face_locations = (
                    face_recognition
                    .face_locations(
                        candidate,
                        number_of_times_to_upsample=1,
                        model=model
                    )
                )

            except Exception as e:

                log(
                    "WARN",
                    f"{source_label} "
                    f"detection ({model}) "
                    f"error: {e}"
                )

                continue

            if face_locations:

                main_face = (
                    select_main_face(
                        face_locations,
                        candidate.shape
                    )
                )

                if main_face is None:
                    continue

                encodings = (
                    face_recognition
                    .face_encodings(
                        candidate,
                        [main_face]
                    )
                )

                if encodings:

                    log(
                        "DETECT",
                        f"{source_label} "
                        f"face found ({model})"
                    )

                    return (
                        encodings[0],
                        main_face
                    )

    try:

        face_locations = (
            face_recognition
            .face_locations(
                image,
                number_of_times_to_upsample=2,
                model="hog"
            )
        )

        if face_locations:

            main_face = (
                select_main_face(
                    face_locations,
                    image.shape
                )
            )

            encodings = (
                face_recognition
                .face_encodings(
                    image,
                    [main_face]
                )
            )

            if encodings:

                log(
                    "DETECT",
                    f"{source_label} "
                    "face found "
                    "(raw upsample x2)"
                )

                return (
                    encodings[0],
                    main_face
                )

    except Exception as e:

        log(
            "WARN",
            f"{source_label} "
            f"upsample retry error: {e}"
        )

    log(
        "DETECT",
        f"{source_label} no face found"
    )

    return None, None


# ============================================================
# FACE DATABASE
# ============================================================

_known_encodings = []

_known_labels = []

_known_contexts = []


# ============================================================
# PENDING APPROVAL
# ============================================================

LATEST_PENDING_FILE = None

def get_latest_pending_file():
    response = esp32_get("/pendingStatus", timeout=5)

    if response is None or response.status_code != 200:
        return None

    status = response.text.strip().upper()

    if status in ("YES", "1", "TRUE"):
        return "current.jpg"

    return None

def download_pending_image(
    pending_filename=None
):

    """
    Downloads the current pending image directly
    from the ESP32 caretaker endpoint.

    The filename is no longer needed.
    """

    try:

        response = esp32_get(
            "/pending.jpg",
            timeout=8
        )

        if response is None:
            return None

        if response.status_code != 200:

            log(
                "PENDING",
                "Pending image download failed: "
                f"HTTP {response.status_code}"
            )

            return None

        image_bytes = response.content

        if not image_bytes:

            log(
                "PENDING",
                "Pending image is empty"
            )

            return None

        log(
            "PENDING",
            f"Pending image downloaded: "
            f"{len(image_bytes)} bytes"
        )

        return image_bytes

    except Exception as e:

        log(
            "PENDING",
            f"Pending image download error: {e}"
        )

        return None

def approve_pending_face(
    pending_filename,
    name,
    relationship,
    context
):
    global LATEST_PENDING_FILE

    log(
        "ENROLL",
        "Processing pending person"
    )

    # --------------------------------------------------------
    # DOWNLOAD CURRENT PENDING IMAGE
    # --------------------------------------------------------

    image_bytes = download_pending_image()

    if not image_bytes:
        log(
            "ERROR",
            "Pending image could not be downloaded"
        )
        return False

    # --------------------------------------------------------
    # DECODE IMAGE
    # --------------------------------------------------------

    try:
        image = load_rgb_from_bytes(image_bytes)

    except Exception as e:
        log(
            "ERROR",
            f"Pending image decode failed: {e}"
        )
        return False

    # --------------------------------------------------------
    # CREATE FACE ENCODING
    # --------------------------------------------------------

    try:
        encoding, _ = detect_and_encode_face(
            image,
            source_label="[Pending Approval]",
            try_cnn=True
        )

    except Exception as e:
        log(
            "ERROR",
            f"Face encoding failed: {e}"
        )
        return False

    if encoding is None:
        log(
            "ERROR",
            "No face found in pending image"
        )

        speak_text(
            "I could not recognize the face"
        )
        return False

    log(
        "ENROLL",
        "Face encoding created successfully"
    )

    log(
        "ENROLL",
        f"Encoding length: {len(encoding)}"
    )

    # --------------------------------------------------------
    # DUPLICATE FACE CHECK
    # --------------------------------------------------------

    existing_label = find_existing_person(encoding)

    if existing_label is not None:
        log(
            "ENROLL",
            f"Pending face already exists: {existing_label}"
        )

        speak_text(
            f"{existing_label} is already saved"
        )

        # Clear the pending image because the face is already
        # represented in the known-person database.
        try:
            response = esp32_get(
                "/clearPending",
                timeout=5
            )

            if response is not None and response.status_code == 200:
                log(
                    "PENDING",
                    "Duplicate pending image removed from SD"
                )
            else:
                log(
                    "WARN",
                    "Could not confirm removal of duplicate pending image"
                )

        except Exception as e:
            log(
                "WARN",
                f"Could not clear duplicate pending image: {e}"
            )

        load_database()
        LATEST_PENDING_FILE = None

        return "duplicate"

    # --------------------------------------------------------
    # SAVE PROFILE + ENCODING TO ESP32 SD
    # --------------------------------------------------------

    saved = save_profile_to_esp32(
        name,
        relationship,
        context,
        encoding,
        image_bytes
    )

    if not saved:
        log(
            "ERROR",
            "Could not save profile to ESP32 SD"
        )
        return False

    log(
        "ENROLL",
        "Profile and face encoding saved to ESP32 SD"
    )

    # --------------------------------------------------------
    # REMOVE CURRENT PENDING IMAGE
    # --------------------------------------------------------

    try:
        response = esp32_get(
            "/clearPending",
            timeout=5
        )

        if response is not None and response.status_code == 200:
            log(
                "PENDING",
                "Pending image removed from SD"
            )
        else:
            log(
                "WARN",
                "Pending image could not be cleared"
            )

    except Exception as e:
        log(
            "WARN",
            f"Could not clear pending image: {e}"
        )

    # --------------------------------------------------------
    # REFRESH FACE DATABASE
    # --------------------------------------------------------

    load_database()

    LATEST_PENDING_FILE = None

    log(
        "PENDING",
        f"Approved pending person as {name}"
    )

    return True

# ============================================================
# CARETAKER COMMUNICATION
# ============================================================

def parse_meta(
    meta_text
):

    data = {}

    for line in meta_text.splitlines():

        if "=" in line:

            key, value = (
                line.split(
                    "=",
                    1
                )
            )

            data[
                key.strip()
            ] = value.strip()

    return data


def clear_esp32_meta():

    try:

        requests.get(
            ESP32_URL +
            "/clear",
            timeout=1
        )

    except Exception:

        pass


def wait_for_caretaker_info(
    timeout_seconds=1.0,
    poll_interval=0.15
):

    start = time.time()

    while (
        time.time() - start
        <
        timeout_seconds
    ):

        try:

            response = requests.get(
                ESP32_URL +
                "/meta",
                timeout=0.5
            )

            text = (
                response.text
                .strip()
            )

            if (
                response.status_code == 200
                and
                text
                and
                text != "NO_META"
            ):

                return parse_meta(
                    text
                )

        except Exception:

            pass

        time.sleep(
            poll_interval
        )

    return None


# ============================================================
# CAMERA
# ============================================================

def capture_recognition_image():

    try:

        response = requests.get(
            ESP32_URL +
            "/frame.jpg",
            timeout=4
        )

        if response.status_code != 200:

            log(
                "CAMERA",
                f"ESP32 returned HTTP "
                f"{response.status_code}"
            )

            return None

        return response.content

    except Exception as e:

        log(
            "CAMERA",
            f"Recognition capture error: {e}"
        )

        return None


# ============================================================
# PENDING UPLOAD
# ============================================================

def upload_pending_to_esp32(
    image_bytes
):

    if not image_bytes:

        log(
            "PENDING",
            "No image bytes available"
        )

        return False

    try:

        response = requests.post(
            ESP32_URL +
            "/uploadPending",

            files={
                "file": (
                    "pending.jpg",
                    BytesIO(image_bytes),
                    "image/jpeg"
                )
            },

            timeout=15
        )

        if response.status_code == 200:

            log(
                "PENDING",
                "Unknown-person image "
                "uploaded to ESP32 SD"
            )

            return True

        log(
            "ERROR",
            "ESP32 pending upload failed: "
            f"HTTP {response.status_code}"
        )

        return False

    except requests.exceptions.RequestException as e:

        log(
            "ERROR",
            f"Pending image upload failed: {e}"
        )

        return False

    except Exception as e:

        log(
            "ERROR",
            f"Pending upload error: {e}"
        )

        return False


# ============================================================
# ENROLLMENT
# ============================================================

def handle_save(meta):

    log("ENROLL", "Saving person")

    if meta is None:
        log(
            "ENROLL",
            "No caretaker information received"
        )
        return

    name = clean_text(meta.get("name", ""))
    relationship = clean_text(meta.get("relationship", ""))
    context = clean_text(meta.get("context", ""))

    mode = (
        meta.get("mode", "normal")
        .strip()
        .lower()
    )

    if name == "" or relationship == "":
        log(
            "ENROLL",
            "Name or relationship missing"
        )
        return

    # ========================================================
    # PENDING APPROVAL
    # ========================================================

    if mode == "pending":

        pending_filename = get_latest_pending_file()

        if not pending_filename:
            log(
                "ERROR",
                "No current pending image available"
            )
            return

        log(
            "ENROLL",
            "Current pending image found"
        )

        success = approve_pending_face(
            pending_filename,
            name,
            relationship,
            context
        )

        # Duplicate faces are handled separately from failures.

        if success == "duplicate":
            log(
                "ENROLL",
                "Pending enrollment skipped because the face already exists"
            )
            return

        if not success:
            log(
                "ERROR",
                "Pending person could not be saved"
            )
            return


        # Clear caretaker metadata after successful approval.
        clear_esp32_meta()

        speak_text(
            make_save_message(
                name,
                relationship
            )
        )

        log(
            "PENDING",
            f"{name} added to Echo memory"
        )

        return

    # ========================================================
    # NORMAL ADD-PERSON ENROLLMENT
    # ========================================================

    try:
        response = esp32_get(
            "/capture.jpg",
            timeout=5
        )

        if response is None:
            log(
                "ERROR",
                "Could not contact ESP32 "
                "for enrollment image"
            )
            return

        if response.status_code != 200:
            log(
                "ERROR",
                "Enrollment image request failed: "
                f"HTTP {response.status_code}"
            )
            return

        image_bytes = response.content

    except Exception as e:
        log(
            "ERROR",
            f"Normal enrollment image error: {e}"
        )
        return

    if not image_bytes:
        log(
            "ERROR",
            "Empty enrollment image"
        )
        return

    # --------------------------------------------------------
    # Decode image
    # --------------------------------------------------------

    try:
        image = load_rgb_from_bytes(image_bytes)

    except Exception as e:
        log(
            "ERROR",
            f"Enrollment image decode failed: {e}"
        )
        return

    # --------------------------------------------------------
    # Detect and encode face
    # --------------------------------------------------------

    try:
        encoding, _ = detect_and_encode_face(
            image,
            source_label="[Enrollment]",
            try_cnn=True
        )

    except Exception as e:
        log(
            "ERROR",
            f"Face encoding failed: {e}"
        )
        return

    if encoding is None:
        log(
            "ENROLL",
            "No usable face found during enrollment"
        )

        speak_text(
            "I could not recognize the face"
        )
        return

    log(
        "ENROLL",
        "Face encoding created successfully"
    )

    log(
        "ENROLL",
        f"Encoding length: {len(encoding)}"
    )

    # --------------------------------------------------------
    # DUPLICATE FACE CHECK
    # --------------------------------------------------------

    existing_label = find_existing_person(encoding)

    if existing_label is not None:
        log(
            "ENROLL",
            f"Duplicate enrollment prevented: {existing_label}"
        )

        speak_text(
            f"{existing_label} is already saved"
        )

        clear_esp32_meta()
        return

    # --------------------------------------------------------
    # Save profile and encoding to ESP32 SD
    # --------------------------------------------------------

    saved = save_profile_to_esp32(
        name,
        relationship,
        context,
        encoding,
        image_bytes
    )

    if not saved:
        log(
            "ERROR",
            "Could not save profile to ESP32 SD"
        )
        return

    # --------------------------------------------------------
    # Refresh database
    # --------------------------------------------------------

    load_database()

    clear_esp32_meta()

    # --------------------------------------------------------
    # Confirmation speech
    # --------------------------------------------------------

    speak_text(
        make_save_message(
            name,
            relationship
        )
    )

    log(
        "ENROLL",
        "Normal enrollment complete"
    )

# ============================================================
# RECOGNITION
# ============================================================

def handle_recognize(
    image_bytes
):

    global LATEST_PENDING_FILE

    if not image_bytes:

        log(
            "RECOGNIZE",
            "No recognition image"
        )

        return

    # --------------------------------------------------------
    # PROCESS IMAGE DIRECTLY FROM RAM
    #
    # IMPORTANT:
    # The recognition image is NOT permanently stored
    # on the laptop anymore.
    # --------------------------------------------------------

    try:

        image = load_rgb_from_bytes(
            image_bytes
        )

    except Exception as e:

        log(
            "ERROR",
            f"Recognition image load failed: {e}"
        )

        speak_text(
            "Person not recognized"
        )

        return

    # --------------------------------------------------------
    # FACE ENCODING
    # --------------------------------------------------------

    enc, _ = (
        detect_and_encode_face(
            image,
            source_label="[Recognition]",
            try_cnn=False
        )
    )

    if enc is None:

        log(
            "RECOGNIZE",
            "No usable face detected"
        )

        speak_text(
            "Person not recognized"
        )

        return

    # --------------------------------------------------------
    # NO KNOWN PEOPLE
    # --------------------------------------------------------

    if not _known_encodings:

        log(
            "RECOGNIZE",
            "No known faces available"
        )

        uploaded = (
            upload_pending_to_esp32(
                image_bytes
            )
        )

        if uploaded:

            LATEST_PENDING_FILE = (
                get_latest_pending_file()
            )

            log(
                "PENDING",
                "Unknown person is now "
                "available in caretaker portal"
            )

        else:

            log(
                "WARN",
                "Could not save unknown person "
                "to ESP32 SD"
            )

        speak_text(
            "Person not recognized"
        )

        return

    # --------------------------------------------------------
    # FACE DISTANCE
    # --------------------------------------------------------

    distances = (
        face_recognition.face_distance(
            np.array(
                _known_encodings
            ),
            enc
        )
    )

    best_index = int(
        np.argmin(
            distances
        )
    )

    best_distance = float(
        distances[
            best_index
        ]
    )

    log(
        "RECOGNIZE",
        f"Best distance: "
        f"{best_distance:.4f}"
    )

    # --------------------------------------------------------
    # RECOGNIZED
    # --------------------------------------------------------

    if (
        best_distance
        <=
        RECOGNITION_THRESHOLD
    ):

        label = (
            _known_labels[
                best_index
            ]
        )

        context = (
            _known_contexts[
                best_index
            ]
        )

        parts = (
            label.split(
                ",",
                1
            )
        )

        person_name = (
            parts[0].strip()
        )

        person_relationship = ""

        if len(parts) > 1:

            person_relationship = (
                parts[1].strip()
            )

        confidence = (
            (1 - best_distance)
            * 100
        )

        log_recognition(
            person_name,
            person_relationship,
            context,
            round(
                confidence,
                1
            )
        )

        if context:

            speak_text(
                label +
                ". " +
                context
            )

        else:

            speak_text(
                label
            )

        log(
            "RECOGNIZE",
            f"Matched {label}"
        )

        return

    # --------------------------------------------------------
    # UNKNOWN PERSON
    # --------------------------------------------------------

    log(
        "RECOGNIZE",
        "Face did not match "
        "known database"
    )

    uploaded = (
        upload_pending_to_esp32(
            image_bytes
        )
    )

    if uploaded:

        LATEST_PENDING_FILE = (
            get_latest_pending_file()
        )

        log(
            "PENDING",
            "Unknown person displayed "
            "in caretaker portal"
        )

    else:

        log(
            "WARN",
            "Unknown person could not "
            "be stored on ESP32 SD"
        )

    speak_text(
        "Person not recognized"
    )

    log(
        "RECOGNIZE",
        "Unknown person handling complete"
    )


# ============================================================
# STARTUP
# ============================================================

log(
    "ECHO",
    "System starting"
)

log(
    "ECHO",
    "Permanent storage: ESP32 SD card"
)

known_encodings, known_labels, known_contexts = (
    load_database()
)

log(
    "ECHO",
    f"Faces loaded: "
    f"{len(known_labels)}"
)

speak_text(
    "Hello"
)


# ============================================================
# MAIN LOOP
# ============================================================

try:

    log(
        "ECHO",
        "Running — press the physical button "
        "or say 'who is this'"
    )

    while True:

        # -------------------------------------------------
        # CARETAKER COMMUNICATION
        # -------------------------------------------------

        meta = (
            wait_for_caretaker_info(
                timeout_seconds=0.2
            )
        )

        if meta:

            handle_save(
                meta
            )

            continue

        # -------------------------------------------------
        # PHYSICAL BUTTON
        # -------------------------------------------------

        if check_physical_button():

            log(
                "RECOGNITION",
                "Triggered by physical button"
            )

            img = (
                capture_recognition_image()
            )

            if img:

                handle_recognize(
                    img
                )

            continue

        # -------------------------------------------------
        # VOICE RECOGNITION
        # -------------------------------------------------

        if listen_for_command(
            LISTEN_WINDOW_SECONDS
        ):

            log(
                "RECOGNITION",
                "Triggered by voice "
                "(Echo microphone)"
            )

            img = (
                capture_recognition_image()
            )

            if img:

                handle_recognize(
                    img
                )

        time.sleep(
            POLL_INTERVAL
        )

except KeyboardInterrupt:

    log(
        "ECHO",
        "Stopped"
    )