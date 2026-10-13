"""Workarounds for third-party quirks (Unsloth, vLLM, math-verify), kept out of the training and eval logic."""

import json
import os
import resource
import signal
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from math_verify.errors import TimeoutException

# Unsloth autotunes its GRPO scoring chunks from the free VRAM at first call and OOMs once vLLM's share is resident:
# pin them to 256/64 = 4 rows
UNSLOTH_GRPO = dict(unsloth_grpo_mini_batch=64)


@contextmanager
def grading_deadline(
    seconds: float = 5, headroom_bytes: int = 4 << 30
) -> Iterator[None]:
    """Time and memory bound around math-verify; a call that hits either one is abandoned.

    Re-firing SIGALRM: its own one-shot alarm is lost when it lands inside a __del__ (exception ignored), leaving sympy unbounded.
    Address-space cap: an answer like `3.**3.**3.**...` has mpmath build one giant integer in C, which no signal interrupts.
    """

    def raise_timeout(*_: object) -> None:
        raise TimeoutException("grading timed out")

    # soft address-space limit just above the current size, so a runaway allocation fails as a MemoryError
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    address_space = (
        int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
    )
    finite = [limit for limit in (soft, hard) if limit != resource.RLIM_INFINITY]
    resource.setrlimit(
        resource.RLIMIT_AS, (min([address_space + headroom_bytes, *finite]), hard)
    )

    previous = signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds, 1)
    try:
        yield
    except (TimeoutException, MemoryError):
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def declare_pad_token(hf_id: str, pad_token_id: int) -> None:
    """Unsloth synthesizes (and then rejects) a pad token unless the model config already declares one."""
    from transformers import AutoConfig

    from_pretrained = AutoConfig.from_pretrained

    def from_pretrained_with_pad(name, *args, **kwargs):
        config = from_pretrained(name, *args, **kwargs)
        if name == hf_id:
            config.pad_token_id = pad_token_id
        return config

    AutoConfig.from_pretrained = from_pretrained_with_pad


def vllm_lora_rank(rank: int) -> int:
    """vLLM's LoRA kernels accept only ranks {1, 8, 16, ...}; smaller adapters get padded to 8."""
    return max(rank, 8)


def lora_request(model, run_dir: Path):
    """vLLM LoRARequest of the live adapter under a fresh id, through Unsloth's config-only placeholder dir in `run_dir`.

    Same dir Unsloth's GRPO rollouts use (relative to the cwd, named <trainer file>_lora_model_<CUDA_VISIBLE_DEVICES>);
    only its adapter_config.json is ever read, the tensors come from the state_dict.
    """
    placeholder = "grpo_trainer_lora_model_" + os.environ.get(
        "CUDA_VISIBLE_DEVICES", "0"
    ).replace(",", "")
    return model.load_lora(str(run_dir / placeholder), load_tensors=True)


def vllm_engine_args(hf_id: str) -> tuple[int, dict]:
    """Context length and extra vLLM engine kwargs from the model's config.json (multimodal configs nest the text one)."""
    from huggingface_hub import hf_hub_download

    config = json.loads(Path(hf_hub_download(hf_id, "config.json")).read_text())
    # multimodal bases (Ministral 3): skip the vision tower, whose xformers kernels are missing here
    multimodal = (
        {"limit_mm_per_prompt": {"image": 0}} if "vision_config" in config else {}
    )
    return config.get("text_config", config)["max_position_embeddings"], multimodal


def exit_hard(main: Callable[[], None]) -> None:
    """Run `main` and os._exit with its status: vLLM's engine teardown can hang the interpreter at exit, even after a crash."""
    try:
        main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1 if exc.code else 0
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
