import os
import html
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile

import streamlit as st

from pathlib import Path
from src.inference import MiniGPTInference


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Mini-GPT | Story Generator",
    page_icon="📖",
    layout="centered"
)


# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        max-width: 900px;
        margin: auto;
    }

    .title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        text-align: center;
        color: #888888;
        margin-top: 5px;
        margin-bottom: 30px;
    }

    .generated-text {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 22px;
        border-radius: 12px;
        line-height: 1.8;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL PACKAGE DISCOVERY AND DOWNLOAD
# ============================================================

MODEL_RELEASE_URL = (
    "https://github.com/rudrakshv9/Mini-GPT/releases/download/"
    "v1.0.0/mini-gpt-v1.0.0-inference.zip"
)

MODEL_RELEASE_SHA256 = (
    "87dc6b8b17f39aaeef861fa614a777c95da15e7ab759af10024764d2008c69ca"
)

MODEL_CACHE_DIR = Path("/tmp/mini-gpt-v1.0.0")

PACKAGE_FILES = (
    "model.pt",
    "config.json",
    "tokenizer.json",
    "metadata.json",
)

ARCHIVE_FILES = tuple(
    f"inference_package/{filename}" for filename in PACKAGE_FILES
)


def package_is_valid(package_dir):
    return package_dir.is_dir() and all(
        (package_dir / filename).is_file()
        for filename in PACKAGE_FILES
    )


def download_release_package():
    """Download and verify the published v1.0.0 inference package."""

    cached_package = MODEL_CACHE_DIR / "inference_package"

    if package_is_valid(cached_package):
        return cached_package

    staging_dir = Path(
        tempfile.mkdtemp(prefix="mini-gpt-", dir="/tmp")
    )

    try:
        archive_path = staging_dir / "model-release.zip"

        request = urllib.request.Request(
            MODEL_RELEASE_URL,
            headers={"User-Agent": "Mini-GPT-Streamlit-App"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            with archive_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)

        digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()

        if digest != MODEL_RELEASE_SHA256:
            raise RuntimeError(
                "The downloaded model archive failed SHA-256 verification."
            )

        with zipfile.ZipFile(archive_path, "r") as archive:
            bad_member = archive.testzip()

            if bad_member is not None:
                raise RuntimeError(
                    f"The model archive contains a corrupted file: {bad_member}"
                )

            available_files = set(archive.namelist())
            missing_files = set(ARCHIVE_FILES) - available_files

            if missing_files:
                raise RuntimeError(
                    "The model archive is missing required files: "
                    + ", ".join(sorted(missing_files))
                )

            package_dir = staging_dir / "inference_package"
            package_dir.mkdir()

            # Extract only the expected files.
            for archive_name, filename in zip(ARCHIVE_FILES, PACKAGE_FILES):
                destination = package_dir / filename

                with archive.open(archive_name, "r") as source_file:
                    with destination.open("wb") as target_file:
                        shutil.copyfileobj(source_file, target_file)

        if not package_is_valid(package_dir):
            raise RuntimeError(
                "The downloaded inference package is incomplete."
            )

        # The ZIP is no longer needed.
        archive_path.unlink()

        if MODEL_CACHE_DIR.exists():
            shutil.rmtree(MODEL_CACHE_DIR)

        # Atomic rename within the same filesystem.
        os.replace(staging_dir, MODEL_CACHE_DIR)

        return cached_package

    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


@st.cache_resource
def locate_package():
    """Prefer a supplied local package; otherwise fetch the official release."""

    candidates = []

    env_path = os.environ.get("MINI_GPT_PACKAGE_DIR")

    if env_path:
        candidates.append(Path(env_path))

    candidates.extend([
        Path(__file__).parent / "outputs" / "inference_package",
        Path("/content/drive/MyDrive/Mini-GPT-Data/outputs/inference_package"),
    ])

    for candidate in candidates:
        if package_is_valid(candidate):
            return candidate

    return download_release_package()


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model(package_dir):

    return MiniGPTInference(package_dir)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="title">Mini-GPT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'A small language model trained from scratch'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Continue a story using a compact decoder-only Transformer "
    "trained on the TinyStories dataset."
)


# ============================================================
# LOAD MODEL
# ============================================================

try:

    package_dir = locate_package()
    mini_gpt = load_model(str(package_dir))

    st.success(
        f"Model loaded successfully · Device: {mini_gpt.device}"
    )

except Exception as error:

    st.error(f"Unable to load Mini-GPT: {error}")
    st.stop()


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander("Model information"):

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Parameters",
            f"{mini_gpt.parameter_count:,}"
        )

        st.metric(
            "Vocabulary",
            f"{mini_gpt.vocab_size:,}"
        )

    with col2:

        st.metric(
            "Context length",
            mini_gpt.context_length
        )

        st.metric(
            "Device",
            str(mini_gpt.device)
        )


# ============================================================
# GENERATION SETTINGS
# ============================================================

st.subheader("Generation settings")

with st.expander(
    "Adjust generation parameters",
    expanded=True
):

    temperature = st.slider(
        "Temperature",
        0.1, 1.5, 0.8, 0.1
    )

    top_k = st.slider(
        "Top-k",
        1, 200, 50
    )

    top_p = st.slider(
        "Top-p",
        0.1, 1.0, 0.9, 0.05
    )

    max_new_tokens = st.slider(
        "Maximum new tokens",
        20, 256, 120, 10
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=2**31 - 1,
        value=42,
        step=1
    )


# ============================================================
# PROMPT INPUT
# ============================================================

st.subheader("Your story prompt")

prompt = st.text_area(
    "Enter the beginning of a story:",
    placeholder=(
        "Once upon a time, there was a little girl named Lily..."
    ),
    height=130
)

# Display prompt token count.

if prompt.strip():

    prompt_token_count = len(
        mini_gpt.tokenizer.encode(prompt).ids
    )

    st.caption(
        f"Prompt length: {prompt_token_count} tokens "
        f"/ {mini_gpt.context_length} context tokens"
    )

    if prompt_token_count > mini_gpt.context_length:

        st.warning(
            "Your prompt exceeds the model's context length. "
            "Only its most recent 256 tokens will be used."
        )


# ============================================================
# GENERATION
# ============================================================

if st.button(
    "Generate story",
    type="primary",
    use_container_width=True
):

    if not prompt.strip():

        st.warning("Please enter a story prompt.")

    else:

        try:

            with st.spinner("Generating your story..."):

                generated_text = mini_gpt.generate(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=int(seed)
                )

            st.subheader("Generated continuation")

            if generated_text.strip():

                # Escape generated text before HTML rendering.
                safe_text = html.escape(generated_text)

                st.markdown(
                    f'<div class="generated-text">{safe_text}</div>',
                    unsafe_allow_html=True
                )

            else:

                st.info(
                    "The model stopped without generating visible text."
                )

            st.caption(
                "Mini-GPT · 5.27M parameters · TinyStories-trained"
            )

        except ValueError as error:

            st.warning(f"Invalid generation settings: {error}")

        except Exception as error:

            st.error(f"Generation failed: {error}")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Mini-GPT is an experimental language model trained from "
    "random initialization. It is designed for short story "
    "generation and is not a general-purpose conversational assistant."
)
