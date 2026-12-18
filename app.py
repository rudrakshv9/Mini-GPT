import os
import html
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
# MODEL PACKAGE DISCOVERY
# ============================================================

def locate_package():

    candidates = []

    env_path = os.environ.get("MINI_GPT_PACKAGE_DIR")

    if env_path:
        candidates.append(Path(env_path))

    candidates.extend([
        Path(__file__).parent / "outputs" / "inference_package",
        Path("/content/drive/MyDrive/Mini-GPT-Data/outputs/inference_package")
    ])

    required = (
        "model.pt",
        "config.json",
        "tokenizer.json"
    )

    for candidate in candidates:

        if candidate.is_dir() and all(
            (candidate / filename).is_file()
            for filename in required
        ):
            return candidate

    raise FileNotFoundError(
        "Inference package not found. Place the package in "
        "outputs/inference_package or set MINI_GPT_PACKAGE_DIR."
    )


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
