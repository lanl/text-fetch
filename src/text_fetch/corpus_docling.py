"""IBM Granite-Docling PDF→JATS backend for ``text-fetch corpus import``.

Invokes Apache 2.0 ``ibm-granite/granite-docling-*`` models (Google SigLIP2 +
IBM Granite ``.safetensors`` weights) directly via ``transformers``
(``Idefics3ForConditionalGeneration``) + ``pillow`` + ``pypdfium2`` on Linux,
Windows, macOS, and CUDA HPC nodes, with optional ``mlx-vlm`` acceleration on
Apple Silicon.

Strict provenance & HPC constraints (ADR 0002 / ADR 0005):
- Zero ``rapidocr`` / PaddleOCR or Chinese-origin base weights.
- Respects ``HF_HOME``, ``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``, and
  ``TRANSFORMERS_USE_SAFE_TENSORS=1`` (always loads SafeTensors weights).
"""

from __future__ import annotations

import importlib.util
import inspect
import io
import os
import platform
import re
import struct
import sys
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pdfminer.pdfdocument import (
    PDFDocument,
    PDFEncryptionError,
    PDFPasswordIncorrect,
)
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import PDFException
from pdfminer.psparser import PSException

from .corpus import CorpusFileError
from .corpus_ocr import CorpusOCRPageError, is_rasterizer_available, render_pdf_pages
from .corpus_pdf import _pdf_title
from .docling_jats import docling_pages_to_jats

PdfBackendChoice = Literal["auto", "docling", "fast", "grobid"]
DoclingRuntimeChoice = Literal["auto", "transformers", "mlx"]
DoclingDeviceChoice = Literal["auto", "cuda", "mps", "cpu"]

VALID_PDF_BACKENDS: tuple[PdfBackendChoice, ...] = (
    "auto",
    "docling",
    "fast",
    "grobid",
)
VALID_DOCLING_RUNTIMES: tuple[DoclingRuntimeChoice, ...] = (
    "auto",
    "transformers",
    "mlx",
)
VALID_DOCLING_DEVICES: tuple[DoclingDeviceChoice, ...] = (
    "auto",
    "cuda",
    "mps",
    "cpu",
)

DEFAULT_DOCLING_MODEL = "ibm-granite/granite-docling-258M"
DEFAULT_DOCLING_MLX_MODEL = "ibm-granite/granite-docling-258M-mlx"
DEFAULT_DOCLING_PROMPT = "Convert this page to docling."
DEFAULT_DOCLING_V2_PROMPT = "<doclang>"
DEFAULT_DOCLING_DPI = 200
DEFAULT_DOCLING_MAX_TOKENS = 4096

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


class DoclingError(RuntimeError):
    """Base error for the Granite-Docling PDF backend."""


class DoclingUnavailableError(DoclingError):
    """Granite-Docling runtime or cached offline weights are unavailable."""


class DoclingPageError(DoclingError):
    """Rasterizing or running Granite-Docling inference on a page failed."""


class DoclingPageConverter(Protocol):
    """Protocol implemented by Granite-Docling inference runtimes."""

    runtime: str
    model_id: str

    def convert_image(self, image: Any) -> str:
        """Convert a PIL page image into raw DocTags/DocLang markup."""


@dataclass(frozen=True)
class DoclingExtraction:
    """Result of converting one PDF via Granite-Docling."""

    jats_bytes: bytes
    total_pages: int
    runtime: str
    model_id: str


def _env_is_truthy(name: str, env: Mapping[str, str]) -> bool:
    return env.get(name, "").strip().lower() in _TRUTHY_ENV_VALUES


def is_offline_mode(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` is enabled."""
    source = os.environ if env is None else env
    return _env_is_truthy("HF_HUB_OFFLINE", source) or _env_is_truthy(
        "TRANSFORMERS_OFFLINE", source
    )


def hf_cache_root(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the Hugging Face Hub cache directory honoring ``HF_HUB_CACHE`` / ``HF_HOME``."""
    source = os.environ if env is None else env
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        hub_cache = source.get(var, "").strip()
        if hub_cache:
            return Path(hub_cache).expanduser()
    hf_home = source.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    xdg_cache = source.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def expected_hf_repo_cache_dir(
    model_id: str, env: Mapping[str, str] | None = None
) -> Path:
    """Return the expected Hugging Face cache directory for ``model_id``."""
    local_candidate = Path(model_id).expanduser()
    if local_candidate.is_absolute() or model_id.startswith((".", "~")):
        return local_candidate
    safe_name = "models--" + model_id.strip("/").replace("/", "--")
    return hf_cache_root(env) / safe_name


def _has_safetensors_files(directory: Path) -> bool:
    return (
        any(p.is_file() for p in directory.glob("*.safetensors"))
        or (directory / "model.safetensors.index.json").is_file()
    )


def _has_model_files(directory: Path, *, require_safetensors: bool = False) -> bool:
    if not directory.is_dir() or not (directory / "config.json").is_file():
        return False
    if require_safetensors:
        return _has_safetensors_files(directory)
    return True


def find_cached_hf_snapshot(
    model_id: str,
    *,
    revision: str | None = None,
    env: Mapping[str, str] | None = None,
    require_safetensors: bool = False,
) -> Path | None:
    """Locate a local directory or cached Hugging Face snapshot for ``model_id``."""
    local_path = Path(model_id).expanduser()
    if _has_model_files(local_path, require_safetensors=require_safetensors):
        return local_path

    repo_dir = expected_hf_repo_cache_dir(model_id, env=env)
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None

    if revision:
        direct = snapshots_dir / revision
        if _has_model_files(direct, require_safetensors=require_safetensors):
            return direct
        ref_file = repo_dir / "refs" / revision
        if ref_file.is_file():
            commit = ref_file.read_text(encoding="utf-8").strip()
            target = snapshots_dir / commit
            if commit and _has_model_files(
                target, require_safetensors=require_safetensors
            ):
                return target
        return None

    main_ref = repo_dir / "refs" / "main"
    if main_ref.is_file():
        commit = main_ref.read_text(encoding="utf-8").strip()
        target = snapshots_dir / commit
        if commit and _has_model_files(target, require_safetensors=require_safetensors):
            return target

    for candidate in sorted(snapshots_dir.iterdir()):
        if _has_model_files(candidate, require_safetensors=require_safetensors):
            return candidate
    return None


def is_apple_silicon() -> bool:
    """Return True on Apple Silicon macOS (``darwin`` + ``arm64``)."""
    return sys.platform == "darwin" and platform.machine().lower() in {
        "arm64",
        "aarch64",
    }


def is_transformers_docling_available() -> bool:
    """Return True if ``transformers`` + ``torch`` + ``safetensors`` + rasterizer are importable."""
    return (
        is_rasterizer_available()
        and importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("safetensors") is not None
    )


def is_mlx_docling_available() -> bool:
    """Return True on Apple Silicon when ``mlx_vlm`` + rasterizer are importable."""
    return (
        is_apple_silicon()
        and is_rasterizer_available()
        and importlib.util.find_spec("mlx_vlm") is not None
    )


def default_prompt_for_model(model_id: str) -> str:
    """Choose the standard Granite-Docling page conversion prompt for ``model_id``."""
    lowered = model_id.lower()
    if "v2" in lowered or "doclang" in lowered or "500m" in lowered:
        return DEFAULT_DOCLING_V2_PROMPT
    return DEFAULT_DOCLING_PROMPT


def normalize_pdf_backend(backend: str | None = None) -> PdfBackendChoice:
    """Validate and normalize ``--pdf-backend``."""
    raw = (backend or "auto").strip().lower()
    if raw not in VALID_PDF_BACKENDS:
        raise ValueError(
            f"Invalid --pdf-backend value {backend!r}; "
            f"expected one of: {', '.join(VALID_PDF_BACKENDS)}"
        )
    return raw  # type: ignore[return-value]


def normalize_docling_runtime(runtime: str | None = None) -> DoclingRuntimeChoice:
    """Validate and normalize Granite-Docling runtime selection."""
    raw = (runtime or "auto").strip().lower()
    if raw not in VALID_DOCLING_RUNTIMES:
        raise ValueError(
            f"Invalid docling runtime {runtime!r}; "
            f"expected one of: {', '.join(VALID_DOCLING_RUNTIMES)}"
        )
    return raw  # type: ignore[return-value]


def normalize_docling_device(device: str | None = None) -> DoclingDeviceChoice:
    """Validate and normalize Granite-Docling torch device selection."""
    raw = (device or "auto").strip().lower()
    if raw not in VALID_DOCLING_DEVICES:
        raise ValueError(
            f"Invalid docling device {device!r}; "
            f"expected one of: {', '.join(VALID_DOCLING_DEVICES)}"
        )
    return raw  # type: ignore[return-value]


def resolve_cached_docling_for_auto(
    *,
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    runtime: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Literal["mlx", "transformers"], Path] | None:
    """Return ``(runtime, cached_snapshot_dir)`` if Granite-Docling is ready locally.

    Requires both an installed runtime compatible with ``device`` AND a local
    SafeTensors snapshot so ``--pdf-backend auto`` never triggers an unsolicited
    network download or crashes on a partial cache.
    """
    chosen_runtime = normalize_docling_runtime(runtime)
    requested_device = normalize_docling_device(device)

    if (
        chosen_runtime in {"auto", "mlx"}
        and requested_device in {"auto", "mps"}
        and is_mlx_docling_available()
    ):
        target_model = model_id or DEFAULT_DOCLING_MLX_MODEL
        snap = find_cached_hf_snapshot(
            target_model,
            revision=revision,
            env=env,
            require_safetensors=True,
        )
        if snap is not None:
            return "mlx", snap
        if chosen_runtime == "mlx":
            return None

    if (
        chosen_runtime in {"auto", "transformers"}
        and is_transformers_docling_available()
    ):
        target_model = model_id or DEFAULT_DOCLING_MODEL
        snap = find_cached_hf_snapshot(
            target_model,
            revision=revision,
            env=env,
            require_safetensors=True,
        )
        if snap is not None:
            return "transformers", snap

    return None


def is_docling_ready_for_auto(
    *,
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    runtime: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when Granite-Docling is installed AND SafeTensors weights are cached locally."""
    return (
        resolve_cached_docling_for_auto(
            model_id=model_id,
            revision=revision,
            device=device,
            runtime=runtime,
            env=env,
        )
        is not None
    )


def _offline_missing_snapshot_error(
    model_id: str,
    *,
    revision: str | None,
    env: Mapping[str, str],
) -> DoclingUnavailableError:
    expected = expected_hf_repo_cache_dir(model_id, env=env)
    rev_note = f" (revision {revision})" if revision else ""
    return DoclingUnavailableError(
        f"Offline mode is enabled (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE), "
        f"but no cached snapshot for {model_id!r}{rev_note} was found under "
        f"{expected}. Prefetch the model into HF_HOME or pass --pdf-backend fast."
    )


def _select_torch_device_and_dtype(
    torch_mod: Any, requested: DoclingDeviceChoice
) -> tuple[str, Any]:
    # PyTorch 2.6's Metal backend aborts on Granite grouped-query attention.
    # Eager attention bypasses the abort but can exhaust disk compiling a graph
    # for each generation step. CPU inference works with the same snapshot.
    mps_supported = not str(torch_mod.__version__).startswith("2.6.")
    if requested == "cuda":
        if not torch_mod.cuda.is_available():
            raise DoclingUnavailableError(
                "Requested docling device 'cuda', but CUDA is not available in PyTorch."
            )
        dtype = (
            torch_mod.bfloat16
            if getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)()
            else torch_mod.float16
        )
        return "cuda", dtype
    if requested == "mps":
        mps_backend = getattr(torch_mod.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise DoclingUnavailableError(
                "Requested docling device 'mps', but Apple MPS is not available in PyTorch."
            )
        if not mps_supported:
            raise DoclingUnavailableError(
                "Granite-Docling on PyTorch 2.6 requires CPU inference on macOS. Select docling device 'cpu' or 'auto'."
            )
        return "mps", torch_mod.float16
    if requested == "cpu":
        return "cpu", torch_mod.float32

    # auto device selection
    if torch_mod.cuda.is_available():
        dtype = (
            torch_mod.bfloat16
            if getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)()
            else torch_mod.float16
        )
        return "cuda", dtype
    mps_backend = getattr(torch_mod.backends, "mps", None)
    if mps_supported and mps_backend is not None and mps_backend.is_available():
        return "mps", torch_mod.float16
    return "cpu", torch_mod.float32


def _verify_safetensors_snapshot(
    snapshot_dir: Path,
    model_id: str,
    env: Mapping[str, str],
) -> None:
    """Reject pickle-only (.bin) local snapshots when SafeTensors weights are required."""
    has_safetensors = _has_safetensors_files(snapshot_dir)
    has_bin_weights = any(p.is_file() for p in snapshot_dir.glob("*.bin"))
    if has_bin_weights and not has_safetensors:
        raise DoclingUnavailableError(
            f"Cached snapshot for {model_id!r} at {snapshot_dir} contains only "
            "legacy .bin weights without .safetensors files (TRANSFORMERS_USE_SAFE_TENSORS=1 "
            "requires native SafeTensors weights)."
        )
    if _env_is_truthy("TRANSFORMERS_USE_SAFE_TENSORS", env) and not has_safetensors:
        raise DoclingUnavailableError(
            f"TRANSFORMERS_USE_SAFE_TENSORS=1 is set, but snapshot for {model_id!r} "
            f"at {snapshot_dir} has no .safetensors weight files."
        )


def _resolve_load_target(
    model_id: str,
    *,
    revision: str | None,
    offline: bool,
    env: Mapping[str, str],
) -> tuple[str, bool]:
    """Return ``(load_target, is_local_dir)`` expanding ``~`` and verifying offline cache."""
    local_candidate = Path(model_id).expanduser()
    if _has_model_files(local_candidate):
        _verify_safetensors_snapshot(local_candidate, model_id, env)
        return str(local_candidate), True

    if offline:
        cached = find_cached_hf_snapshot(model_id, revision=revision, env=env)
        if cached is None:
            raise _offline_missing_snapshot_error(model_id, revision=revision, env=env)
        _verify_safetensors_snapshot(cached, model_id, env)
        return str(cached), True

    return model_id, False


class TransformersDoclingBackend:
    """Direct ``transformers`` (``Idefics3ForConditionalGeneration``) Granite-Docling backend."""

    runtime = "transformers"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DOCLING_MODEL,
        revision: str | None = None,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_DOCLING_MAX_TOKENS,
        prompt: str | None = None,
        local_files_only: bool | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        source_env = os.environ if env is None else env
        self.model_id = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt or default_prompt_for_model(model_id)
        requested_device = normalize_docling_device(device)
        offline = (
            is_offline_mode(source_env)
            if local_files_only is None
            else (local_files_only or is_offline_mode(source_env))
        )

        try:
            import torch
            import transformers as transformers_mod
            from transformers import AutoProcessor
        except ImportError as exc:
            raise DoclingUnavailableError(
                "Granite-Docling requires transformers, torch, safetensors, pillow, "
                "and pypdfium2. Install with: pip install 'chatty-text-fetch[docling]'"
            ) from exc

        model_cls = getattr(
            transformers_mod, "Idefics3ForConditionalGeneration", None
        ) or getattr(transformers_mod, "AutoModelForImageTextToText", None)
        if model_cls is None:
            raise DoclingUnavailableError(
                "Installed transformers version does not provide "
                "Idefics3ForConditionalGeneration. Upgrade to transformers>=4.49.0,<5."
            )

        load_target, is_local_dir = _resolve_load_target(
            model_id, revision=revision, offline=offline, env=source_env
        )
        resolved_device, dtype = _select_torch_device_and_dtype(torch, requested_device)

        common_kwargs: dict[str, Any] = {"local_files_only": offline or is_local_dir}
        if revision and not is_local_dir:
            common_kwargs["revision"] = revision
        if env is not None and not is_local_dir:
            common_kwargs["cache_dir"] = str(hf_cache_root(source_env))

        try:
            processor = AutoProcessor.from_pretrained(load_target, **common_kwargs)
            model = model_cls.from_pretrained(
                load_target,
                torch_dtype=dtype,
                use_safetensors=True,
                **common_kwargs,
            )
            model = model.to(resolved_device)
            if hasattr(model, "eval"):
                model.eval()
        except DoclingUnavailableError:
            raise
        except Exception as exc:
            raise DoclingUnavailableError(
                f"Failed to load Granite-Docling model {model_id!r} via transformers: {exc}"
            ) from exc

        self._torch = torch
        self._processor = processor
        self._model = model
        self.device = resolved_device

    def convert_image(self, image: Any) -> str:
        rgb = image.convert("RGB") if hasattr(image, "convert") else image
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        try:
            chat_prompt = self._processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = self._processor(
                text=chat_prompt, images=[rgb], return_tensors="pt"
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)
            with self._torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    # The published generation config disables KV caching. Reuse
                    # the prefix across tokens when converting a page locally.
                    use_cache=True,
                )
            prompt_len = int(inputs["input_ids"].shape[1])
            trimmed = generated_ids[:, prompt_len:]
            decoded = self._processor.batch_decode(trimmed, skip_special_tokens=False)
            return str(decoded[0]).lstrip() if decoded else ""
        except Exception as exc:
            raise DoclingPageError(
                f"Granite-Docling inference failed ({self.runtime}): {exc}"
            ) from exc
        finally:
            if rgb is not image:
                close_rgb = getattr(rgb, "close", None)
                if callable(close_rgb):
                    close_rgb()


def _mlx_temperature_kwargs(generate_fn: Any) -> dict[str, float]:
    """Choose ``temperature=0.0`` (mlx-vlm 0.3+) or ``temp=0.0`` (older mlx-vlm)."""
    try:
        params = inspect.signature(generate_fn).parameters
    except (TypeError, ValueError):
        return {"temperature": 0.0}
    if "temperature" in params:
        return {"temperature": 0.0}
    if "temp" in params:
        return {"temp": 0.0}
    return {"temperature": 0.0}


class MLXDoclingBackend:
    """Optional Apple Silicon ``mlx-vlm`` Granite-Docling backend."""

    runtime = "mlx"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DOCLING_MLX_MODEL,
        revision: str | None = None,
        max_new_tokens: int = DEFAULT_DOCLING_MAX_TOKENS,
        prompt: str | None = None,
        local_files_only: bool | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not is_apple_silicon():
            raise DoclingUnavailableError(
                "MLX Granite-Docling acceleration requires Apple Silicon macOS (arm64)."
            )
        source_env = os.environ if env is None else env
        self.model_id = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt or default_prompt_for_model(model_id)
        offline = (
            is_offline_mode(source_env)
            if local_files_only is None
            else (local_files_only or is_offline_mode(source_env))
        )

        try:
            import mlx_vlm
            from mlx_vlm.prompt_utils import apply_chat_template
        except ImportError as exc:
            raise DoclingUnavailableError(
                "MLX Granite-Docling requires mlx-vlm, pillow, and pypdfium2. "
                "Install with: pip install 'chatty-text-fetch[docling-macos]'"
            ) from exc

        load_target, is_local_dir = _resolve_load_target(
            model_id, revision=revision, offline=offline, env=source_env
        )

        try:
            load_kwargs: dict[str, Any] = {}
            if revision and not is_local_dir:
                load_kwargs["revision"] = revision
            model, processor = mlx_vlm.load(load_target, **load_kwargs)
            model_config = getattr(model, "config", None)
            if model_config is None:
                try:
                    from mlx_vlm.utils import load_config as mlx_load_config

                    model_config = mlx_load_config(load_target)
                except Exception:
                    model_config = {}
        except DoclingUnavailableError:
            raise
        except Exception as exc:
            raise DoclingUnavailableError(
                f"Failed to load Granite-Docling model {model_id!r} via mlx-vlm: {exc}"
            ) from exc

        self._mlx_vlm = mlx_vlm
        self._apply_chat_template = apply_chat_template
        self._model = model
        self._model_config = model_config
        self._processor = processor
        self._temp_kwargs = _mlx_temperature_kwargs(mlx_vlm.generate)

    def convert_image(self, image: Any) -> str:
        rgb = image.convert("RGB") if hasattr(image, "convert") else image
        try:
            formatted_prompt = self._apply_chat_template(
                self._processor, self._model_config, self.prompt, num_images=1
            )
            result = self._mlx_vlm.generate(
                self._model,
                self._processor,
                formatted_prompt,
                image=[rgb],
                max_tokens=self.max_new_tokens,
                **self._temp_kwargs,
            )
            if hasattr(result, "text"):
                text = str(result.text)
            elif isinstance(result, tuple):
                text = str(result[0]) if result else ""
            else:
                text = str(result)
            return text.lstrip()
        except Exception as exc:
            raise DoclingPageError(
                f"Granite-Docling inference failed ({self.runtime}): {exc}"
            ) from exc
        finally:
            if rgb is not image:
                close_rgb = getattr(rgb, "close", None)
                if callable(close_rgb):
                    close_rgb()


def resolve_docling_backend(
    *,
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    runtime: str | None = None,
    max_new_tokens: int = DEFAULT_DOCLING_MAX_TOKENS,
    local_files_only: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> DoclingPageConverter:
    """Resolve and instantiate a Granite-Docling backend (MLX on Apple Silicon or transformers)."""
    if not is_rasterizer_available():
        hint = (
            "pip install 'chatty-text-fetch[docling-macos]' or 'chatty-text-fetch[docling]'"
            if is_apple_silicon()
            else "pip install 'chatty-text-fetch[docling]'"
        )
        raise DoclingUnavailableError(
            f"Granite-Docling PDF rasterization requires pypdfium2 and pillow. Install with: {hint}"
        )

    chosen_runtime = normalize_docling_runtime(runtime)

    if chosen_runtime == "mlx":
        return MLXDoclingBackend(
            model_id=model_id or DEFAULT_DOCLING_MLX_MODEL,
            revision=revision,
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
            env=env,
        )

    if chosen_runtime == "transformers":
        return TransformersDoclingBackend(
            model_id=model_id or DEFAULT_DOCLING_MODEL,
            revision=revision,
            device=device,
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
            env=env,
        )

    # chosen_runtime == "auto": prefer mlx-vlm on Apple Silicon when installed,
    # unless an explicit non-mlx device (cuda/cpu) was requested.
    requested_device = normalize_docling_device(device)
    if requested_device in {"auto", "mps"} and is_mlx_docling_available():
        try:
            return MLXDoclingBackend(
                model_id=model_id or DEFAULT_DOCLING_MLX_MODEL,
                revision=revision,
                max_new_tokens=max_new_tokens,
                local_files_only=local_files_only,
                env=env,
            )
        except DoclingUnavailableError:
            if not is_transformers_docling_available():
                raise

    if is_transformers_docling_available():
        return TransformersDoclingBackend(
            model_id=model_id or DEFAULT_DOCLING_MODEL,
            revision=revision,
            device=device,
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
            env=env,
        )

    hint = (
        "pip install 'chatty-text-fetch[docling-macos]' (Apple Silicon MLX) or "
        "pip install 'chatty-text-fetch[docling]' (PyTorch/Transformers)"
        if is_apple_silicon()
        else "pip install 'chatty-text-fetch[docling]'"
    )
    raise DoclingUnavailableError(
        f"Granite-Docling backend is not installed. Install with: {hint}"
    )


def _preflight_pdf_metadata(path: Path) -> tuple[str, int]:
    """Validate PDF readability/encryption and extract PDF title + page count."""
    with path.open("rb") as stream:
        try:
            document = PDFDocument(PDFParser(stream))
            title = _pdf_title(document) or path.stem
            page_count = sum(1 for _ in PDFPage.create_pages(document))
        except PDFPasswordIncorrect as exc:
            raise CorpusFileError(
                "skipped", "password-protected", "PDF requires a password"
            ) from exc
        except PDFEncryptionError as exc:
            raise CorpusFileError(
                "skipped",
                "password-protected",
                f"PDF encryption is unsupported: {exc}",
            ) from exc
        except (
            PSException,
            PDFException,
            zlib.error,
            struct.error,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            ZeroDivisionError,
            ValueError,
            AssertionError,
            NotImplementedError,
            RecursionError,
        ) as exc:
            raise CorpusFileError(
                "failed", "corrupt PDF", f"Cannot read PDF: {exc}"
            ) from exc
    return title, page_count


# The 258M model describes paragraph boxes in units of 1/500 of a page.
_LOCATED_TEXT = re.compile(
    r"<text>\s*<loc_(\d{1,3})><loc_(\d{1,3})><loc_(\d{1,3})><loc_(\d{1,3})>([^<>]+)</text>"
)


def _check_repeated_scan_line(doctags: str, image: Any) -> str:
    """Drop phantom rows only on a scan with one visible line of ink."""
    if doctags.count("<text>") < 2 or not hasattr(image, "convert"):
        return doctags
    lines = list(_LOCATED_TEXT.finditer(doctags))
    if len(lines) < 2 or len({m[5].strip() for m in lines}) != 1:
        return doctags
    # Restrict the correction to a page made entirely of copies of one
    # plain-text line. Preserve mixed layouts and differently placed columns.
    rest = _LOCATED_TEXT.sub("", doctags)
    if re.sub(r"</?(?:doctag|doctags|doclang)>|<\|[^>]*\|>|</s>|<s>|\s+", "", rest):
        return doctags
    boxes = [tuple(int(v) for v in m.groups()[:4]) for m in lines]
    x0, _, x1, _ = boxes[0]
    last_y = -1
    for left, top, right, bottom in boxes:
        if not (0 <= left < right <= 500 and last_y <= top < bottom <= 500):
            return doctags
        if abs(left - x0) > 10 or abs(right - x1) > 10:
            return doctags
        last_y = bottom

    # Require an unbroken band of ink with clear space above and below.
    # Faint marks count as ink, so a second printed line or a noisy scan
    # conservatively retains the original transcription.
    with image.convert("L") as gray, gray.point(lambda v: 255 if v < 250 else 0) as ink:
        cols, rows = (bytes(axis) for axis in ink.getprojection())
        band = rows.strip(b"\0")
        if (
            not band
            or 0 in band
            or not rows.startswith(b"\0")
            or not rows.endswith(b"\0")
        ):
            return doctags
        typical_height = max(bottom - top for _, top, _, bottom in boxes)
        if len(band) > 2 * typical_height * gray.height / 500:
            return doctags
        # Ink from adjacent real lines can touch and look like one band.
        # At least one claimed row must be entirely blank, and two boxes
        # mostly spanned by ink are evidence for two printed rows, even
        # when rounding the coordinates adds a few white edge pixels.
        supports = []
        for _, top, _, bottom in boxes:
            region = rows[
                top * gray.height // 500 : (bottom * gray.height + 499) // 500
            ]
            supports.append((any(region), 5 * sum(region) >= 4 * len(region)))
        if (
            all(has_ink for has_ink, _ in supports)
            or sum(mostly_ink for _, mostly_ink in supports) > 1
        ):
            return doctags
        # Two separately positioned labels can share a baseline.
        if b"\0" * len(band) in cols.strip(b"\0"):
            return doctags
    end = lines[0].end()
    return doctags[:end] + _LOCATED_TEXT.sub("", doctags[end:])


def extract_pdf_with_docling(
    path: Path,
    relative: Path,
    *,
    converter: DoclingPageConverter | None = None,
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    runtime: str | None = None,
    dpi: int = DEFAULT_DOCLING_DPI,
    render_pages: Callable[[Path, Sequence[int], int], Iterator[tuple[int, bytes]]]
    | None = None,
    image_loader: Callable[[bytes], Any] | None = None,
) -> DoclingExtraction:
    """Rasterize each physical page of ``path`` and convert to JATS via Granite-Docling."""
    metadata_title, page_count = _preflight_pdf_metadata(path)
    if page_count == 0:
        raise CorpusFileError(
            "skipped",
            "no extractable text",
            "PDF has zero pages.",
        )

    active_converter = (
        converter
        if converter is not None
        else resolve_docling_backend(
            model_id=model_id,
            revision=revision,
            device=device,
            runtime=runtime,
        )
    )

    load_image: Callable[[bytes], Any]
    if image_loader is None:
        try:
            from PIL import Image
        except ImportError as exc:
            raise DoclingUnavailableError(
                "Granite-Docling requires pillow to decode rendered PDF pages. "
                "Install with: pip install 'chatty-text-fetch[docling]'"
            ) from exc

        def _load_pil(png_bytes: bytes) -> Any:
            return Image.open(io.BytesIO(png_bytes))

        load_image = _load_pil
    else:
        load_image = image_loader

    page_indices = list(range(page_count))
    page_doctags: list[str] = [""] * page_count

    try:
        rendered = (
            render_pages(path, page_indices, dpi)
            if render_pages is not None
            else render_pdf_pages(path, page_indices, dpi=dpi)
        )
        try:
            for page_idx, png_bytes in rendered:
                img = load_image(png_bytes)
                try:
                    page_doctags[page_idx] = _check_repeated_scan_line(
                        active_converter.convert_image(img), img
                    )
                finally:
                    close_img = getattr(img, "close", None)
                    if callable(close_img):
                        close_img()
        finally:
            close_rendered = getattr(rendered, "close", None)
            if callable(close_rendered):
                close_rendered()
    except (CorpusOCRPageError, DoclingPageError) as exc:
        raise CorpusFileError("failed", "docling conversion failed", str(exc)) from exc

    jats_bytes = docling_pages_to_jats(
        page_doctags,
        relative,
        metadata_title=metadata_title,
    )
    return DoclingExtraction(
        jats_bytes=jats_bytes,
        total_pages=page_count,
        runtime=active_converter.runtime,
        model_id=active_converter.model_id,
    )


__all__ = [
    "DEFAULT_DOCLING_DPI",
    "DEFAULT_DOCLING_MAX_TOKENS",
    "DEFAULT_DOCLING_MLX_MODEL",
    "DEFAULT_DOCLING_MODEL",
    "DEFAULT_DOCLING_PROMPT",
    "DEFAULT_DOCLING_V2_PROMPT",
    "DoclingDeviceChoice",
    "DoclingError",
    "DoclingExtraction",
    "DoclingPageConverter",
    "DoclingPageError",
    "DoclingRuntimeChoice",
    "DoclingUnavailableError",
    "MLXDoclingBackend",
    "PdfBackendChoice",
    "TransformersDoclingBackend",
    "VALID_DOCLING_DEVICES",
    "VALID_DOCLING_RUNTIMES",
    "VALID_PDF_BACKENDS",
    "default_prompt_for_model",
    "expected_hf_repo_cache_dir",
    "extract_pdf_with_docling",
    "find_cached_hf_snapshot",
    "hf_cache_root",
    "is_apple_silicon",
    "is_docling_ready_for_auto",
    "is_mlx_docling_available",
    "is_offline_mode",
    "is_transformers_docling_available",
    "normalize_docling_device",
    "normalize_docling_runtime",
    "normalize_pdf_backend",
    "resolve_cached_docling_for_auto",
    "resolve_docling_backend",
]
