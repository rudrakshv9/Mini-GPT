import json
import math
import torch
import torch.nn.functional as F

from pathlib import Path
from tokenizers import Tokenizer

from src.model import MiniGPT, GPTConfig


class MiniGPTInference:

    REQUIRED_FILES = (
        "config.json",
        "model.pt",
        "tokenizer.json",
    )

    def __init__(self, package_dir, device=None):

        self.package_dir = Path(package_dir)

        # ----------------------------------------------------
        # Validate package directory.
        # ----------------------------------------------------

        if not self.package_dir.exists():
            raise FileNotFoundError(
                f"Model package directory not found: "
                f"{self.package_dir}"
            )

        if not self.package_dir.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {self.package_dir}"
            )

        for filename in self.REQUIRED_FILES:

            file_path = self.package_dir / filename

            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Required model package file missing: "
                    f"{file_path}"
                )

        # ----------------------------------------------------
        # Configure device.
        # ----------------------------------------------------

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError) as error:
            raise ValueError(
                f"Invalid device specification: {device}"
            ) from error

        if self.device.type not in ("cpu", "cuda"):
            raise ValueError(
                "Only CPU and CUDA inference are supported."
            )

        if self.device.type == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested but is unavailable."
                )

            if self.device.index is not None:
                if self.device.index >= torch.cuda.device_count():
                    raise ValueError(
                        f"CUDA device index {self.device.index} "
                        "does not exist."
                    )

        # ----------------------------------------------------
        # Load configuration.
        # ----------------------------------------------------

        config_path = self.package_dir / "config.json"

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)

        except (json.JSONDecodeError, OSError) as error:
            raise ValueError(
                f"Could not read model configuration: {error}"
            ) from error

        if not isinstance(config_data, dict):
            raise ValueError(
                "Model configuration must be a JSON object."
            )

        try:
            self.config = GPTConfig(**config_data)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid GPT configuration: {error}"
            ) from error

        if self.config.context_length <= 0:
            raise ValueError("Context length must be positive.")

        if self.config.vocab_size <= 0:
            raise ValueError("Vocabulary size must be positive.")

        if not (
            0 <= self.config.eos_token_id < self.config.vocab_size
        ):
            raise ValueError("Invalid EOS token ID.")

        # ----------------------------------------------------
        # Load tokenizer.
        # ----------------------------------------------------

        tokenizer_path = self.package_dir / "tokenizer.json"

        try:
            self.tokenizer = Tokenizer.from_file(
                str(tokenizer_path)
            )
        except Exception as error:
            raise RuntimeError(
                f"Failed to load tokenizer: {error}"
            ) from error

        tokenizer_vocab_size = self.tokenizer.get_vocab_size()

        if tokenizer_vocab_size != self.config.vocab_size:
            raise ValueError(
                "Tokenizer/model vocabulary mismatch: "
                f"tokenizer={tokenizer_vocab_size}, "
                f"model={self.config.vocab_size}"
            )

        # ----------------------------------------------------
        # Reconstruct model.
        # ----------------------------------------------------

        self.model = MiniGPT(self.config).to(self.device)

        checkpoint_path = self.package_dir / "model.pt"

        try:
            state_dict = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=True
            )

            if not isinstance(state_dict, dict):
                raise ValueError(
                    "Model checkpoint must contain a state dictionary."
                )

            self.model.load_state_dict(
                state_dict,
                strict=True
            )

        except Exception as error:
            raise RuntimeError(
                f"Failed to load model checkpoint: {error}"
            ) from error

        self.model.eval()

        self.parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        self.vocab_size = tokenizer_vocab_size
        self.context_length = self.config.context_length

    # ========================================================
    # AUTOREGRESSIVE GENERATION
    # ========================================================

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=150,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        seed=42
    ):

        # ----------------------------------------------------
        # Validate inputs.
        # ----------------------------------------------------

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt must be a non-empty string."
            )

        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens <= 0
        ):
            raise ValueError(
                "max_new_tokens must be a positive integer."
            )

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(
                "Temperature must be a finite positive number."
            )

        if top_k is not None:

            if (
                isinstance(top_k, bool)
                or not isinstance(top_k, int)
                or top_k < 0
            ):
                raise ValueError(
                    "top_k must be None or a non-negative integer."
                )

        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError(
                "top_p must be between 0 and 1."
            )

        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not 0 <= seed < 2**63
        ):
            raise ValueError(
                "Seed must be an integer between 0 and 2**63 - 1."
            )

        # ----------------------------------------------------
        # Tokenize prompt.
        # ----------------------------------------------------

        input_ids = self.tokenizer.encode(prompt).ids

        if not input_ids:
            raise ValueError(
                "Prompt produced no tokens."
            )

        input_ids = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=self.device
        )

        # Long prompts are handled by retaining the latest
        # context_length tokens during generation.

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)

        generated_ids = []

        # ----------------------------------------------------
        # Autoregressive generation loop.
        # ----------------------------------------------------

        for _ in range(max_new_tokens):

            context = input_ids[:, -self.context_length:]

            # CUDA FP16 inference; CPU FP32 inference.
            if self.device.type == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):
                    logits = self.model(context)

            else:
                logits = self.model(context)

            if logits.ndim != 3:
                raise RuntimeError(
                    "Model must return logits with shape "
                    "(batch, sequence, vocabulary)."
                )

            if logits.size(-1) != self.vocab_size:
                raise RuntimeError(
                    "Model output vocabulary dimension mismatch."
                )

            next_logits = logits[:, -1, :].float()

            next_logits = next_logits / temperature

            # ------------------------------------------------
            # Top-k filtering.
            # ------------------------------------------------

            if top_k is not None and top_k > 0:

                k = min(top_k, next_logits.size(-1))

                threshold = torch.topk(
                    next_logits,
                    k
                ).values[:, -1, None]

                next_logits = next_logits.masked_fill(
                    next_logits < threshold,
                    float("-inf")
                )

            # ------------------------------------------------
            # Top-p filtering.
            # ------------------------------------------------

            if top_p < 1.0:

                sorted_logits, sorted_indices = torch.sort(
                    next_logits,
                    descending=True
                )

                sorted_probs = F.softmax(
                    sorted_logits,
                    dim=-1
                )

                cumulative_probs = torch.cumsum(
                    sorted_probs,
                    dim=-1
                )

                remove = cumulative_probs > top_p

                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False

                indices_to_remove = torch.zeros_like(
                    next_logits,
                    dtype=torch.bool
                )

                indices_to_remove.scatter_(
                    1,
                    sorted_indices,
                    remove
                )

                next_logits = next_logits.masked_fill(
                    indices_to_remove,
                    float("-inf")
                )

            # ------------------------------------------------
            # Sample next token.
            # ------------------------------------------------

            probs = F.softmax(
                next_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probs,
                num_samples=1,
                generator=generator
            )

            token_id = next_token.item()

            # Stop at EOS.
            if token_id == self.config.eos_token_id:
                break

            generated_ids.append(token_id)

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

        return self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )
