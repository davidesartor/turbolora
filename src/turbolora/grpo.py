"""Shared GRPO/GSPO loop: train_<adapter>.py scripts add adapter args, then call `run`."""

import argparse
import os
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must import before trl/transformers

import torch
from safetensors.torch import save_file
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from vllm import SamplingParams

from turbolora import lifecycle, patches
from turbolora.adapters import Adapter
from turbolora.eval import evaluate, summarize, write_result
from turbolora.models import MODELS, Model
from turbolora.tasks import TASKS, reward

# target per-step ‖ΔR‖_F: Adam moves each param ~lr/step, so lr = R_STEP_NORM / (r·√u)
R_STEP_NORM = 1e-3
PROMPTS_PER_STEP = 64
ROLLOUTS_PER_PROMPT = 4
MAX_PROMPT_LENGTH = 512  # 75 of 8521 hard prompts exceed it and are dropped
EVAL_TASKS = ["gsm8k", "math500", "aime24", "amc23", "minerva", "olympiad"]
# GSPO (arXiv 2507.18071) = GRPO with sequence-level importance ratios and tighter clipping
LOSSES = dict(
    grpo=dict(importance_sampling_level="token", epsilon=0.2, epsilon_high=None),
    gspo=dict(importance_sampling_level="sequence", epsilon=3e-4, epsilon_high=4e-4),
)


def load_model(
    spec: Model,
    adapter: type[Adapter],
    rank: int,
    seed: int,
    max_completion: int,
    vllm_share: float | None = None,
    max_loras: int = 1,
    bases: dict[str, torch.Tensor] | None = None,
    **adapter_kwargs,
):
    """Base weights + colocated vLLM (one weight copy) with `adapter` attached, in the space of `bases` if given."""
    if vllm_share is None:
        # GRPO leaves half the card for training state; smaller GPUs (L40S 48G, A100 40G) give vLLM a bit more for KV cache
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        vllm_share = 0.5 if vram_gb < 60 else 0.45
    if spec.pad_token_id is not None:
        patches.declare_pad_token(spec.hf_id, spec.pad_token_id)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=spec.hf_id,
        max_seq_length=MAX_PROMPT_LENGTH + max_completion,
        load_in_4bit=False,
        fast_inference=True,
        max_lora_rank=patches.vllm_lora_rank(rank),
        gpu_memory_utilization=vllm_share,
        max_loras=max_loras,  # adapters vLLM can serve in one batch
    )
    model = adapter.attach(model, rank, seed, bases=bases, **adapter_kwargs)
    if bases is not None:
        lifecycle.pin_signs(model, bases)
    return model, tokenizer


def train_dataset(spec: Model, tokenizer, task: str):
    """Raw-text prompts as in SimpleRL-Zoo (TRL then skips the chat template), cut to MAX_PROMPT_LENGTH tokens."""
    dataset = TASKS[task]("train").map(lambda r: {"prompt": spec.prompt(r["question"])})
    # the colocated vLLM path never truncates prompts, and an over-long batch crashes Unsloth's compiled loss
    return dataset.filter(
        lambda r: len(tokenizer(r["prompt"]).input_ids) <= MAX_PROMPT_LENGTH
    )


class Snapshot(TrainerCallback):
    """At steps 1, 2, 4, ... and the last: save the trainable tensors to snapshots/step-N and eval greedily on the full test sets.

    The last snapshot is also evaluated sampled (K=4, T=1, GRPO's rollout setting), written under eval@4 like eval.py --samples 4.

    Each snapshot also refreshes the run's final_adapter PEFT export, which eval.py loads standalone; an earlier snapshot is that
    export with its trainable tensors swapped in (SVD adapters: `attach(..., bases=<its lora_A>)` + trainable.safetensors).
    """

    def __init__(
        self,
        model,
        adapter: type[Adapter],
        spec: Model,
        tasks: list[str],
        max_tokens: int,
        root: Path,
        export_dir: Path,
    ):
        self.model, self.adapter, self.spec, self.root, self.export_dir = (
            model,
            adapter,
            spec,
            root,
            export_dir,
        )
        self.trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.datasets = {task: TASKS[task]("test") for task in tasks}
        stop = list(spec.prompt.stop)
        self.greedy = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop)
        self.sampled = SamplingParams(
            n=4, temperature=1.0, max_tokens=max_tokens, stop=stop
        )

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step & (step - 1) and step != state.max_steps:  # not a power of two
            return
        self.save_and_eval(step, last=step == state.max_steps)

    def save_and_eval(self, step: int, last: bool) -> Path:
        """Write snapshots/step-N (trainable tensors), refresh the final_adapter export, and eval on every task."""
        out_dir = self.root / f"step-{step:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        params = dict(self.model.named_parameters())
        save_file(
            {n: params[n].detach().cpu().contiguous() for n in self.trainable},
            out_dir / "trainable.safetensors",
        )
        self.adapter.export(self.model, str(self.export_dir))
        request = patches.lora_request(self.model, self.export_dir.parent)
        for sampling in [self.greedy, self.sampled] if last else [self.greedy]:
            generate = lambda prompts: [
                [c.text for c in o.outputs]
                for o in self.model.fast_generate(
                    prompts, sampling, use_tqdm=False, lora_request=request
                )
            ]
            for task, dataset in self.datasets.items():
                records = evaluate(generate, self.spec, dataset)
                stats = summarize(records)
                print(
                    f"[step {step} {task}@{sampling.n}] accuracy: {stats['accuracy']:.4f} "
                    f"({stats['n_correct']}/{stats['n'] * sampling.n})"
                )
                write_result(
                    out_dir,
                    task,
                    stats,
                    records,
                    sampling.n,
                    step=step,
                    temperature=sampling.temperature,
                )
        return out_dir


def argument_parser() -> argparse.ArgumentParser:
    """Arguments shared by every train_<adapter>.py; adapter-specific ones get added on top."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--out", required=True, help="output dir (unique per run)")
    parser.add_argument("--loss", choices=LOSSES, default="grpo")
    parser.add_argument(
        "--lr", type=float, default=None, help="override the per-adapter default"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-completion", type=int, default=1024)
    parser.add_argument(
        "--max-steps", type=int, default=-1, help="cap optimizer steps (smoke runs)"
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="snapshot adapters only, skip their evals",
    )
    parser.add_argument("--eval-tasks", nargs="+", choices=TASKS, default=EVAL_TASKS)
    return parser


def run(
    args: argparse.Namespace, adapter: type[Adapter], rank: int, **adapter_kwargs
) -> None:
    """Load the base, attach `adapter`, train with GRPO/GSPO, snapshot+eval at steps 1, 2, 4, ..., write run.json."""
    out = Path(args.out).resolve()
    args.out = str(out)
    spec = MODELS[args.model]
    if lifecycle.finished(out):
        print(f"{out} already finished")
        return
    checkpoint = lifecycle.resume_checkpoint(out)
    if checkpoint is None and lifecycle.stamp_if_evaluated(out):
        return

    # every (re)start rebuilds the adapter in the space the run trained in: SVD solvers on different cards flip signs
    bases = lifecycle.trained_bases(out, checkpoint)
    model, tokenizer = load_model(
        spec,
        adapter,
        rank,
        args.seed,
        args.max_completion,
        bases=bases,
        **adapter_kwargs,
    )
    final_adapter = out / "final_adapter"
    if not (final_adapter / "adapter_model.safetensors").is_file():
        adapter.export(model, str(final_adapter))

    # paper setup: 64 problems x 4 generations = 256 completions per optimizer step
    config = GRPOConfig(
        output_dir=args.out,
        use_vllm=True,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        optim="adamw_8bit",
        num_generations=ROLLOUTS_PER_PROMPT,
        per_device_train_batch_size=ROLLOUTS_PER_PROMPT,
        gradient_accumulation_steps=PROMPTS_PER_STEP,
        beta=0.0,
        # dual-clip PPO: caps ratio·|A| for A<0 tokens, whose bf16 old-logp noise otherwise gives unbounded grad spikes
        delta=2.0,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_completion_length=args.max_completion,
        generation_kwargs={"stop": list(spec.prompt.stop)},
        seed=args.seed,
        logging_steps=1,
        report_to="none",
        **LOSSES[args.loss],
        **lifecycle.CHECKPOINTING,
        **patches.UNSLOTH_GRPO,
    )
    callbacks: list[TrainerCallback] = [
        lifecycle.SaveOnPreempt(),
        *([lifecycle.CheckResume(model, checkpoint)] if checkpoint else []),
        Snapshot(
            model,
            adapter,
            spec,
            [] if args.no_eval else args.eval_tasks,
            args.max_completion,
            out / "snapshots",
            final_adapter,
        ),
    ]
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward],
        args=config,
        train_dataset=train_dataset(spec, tokenizer, args.task),
        callbacks=callbacks,
    )
    lifecycle.log_curves(trainer)

    # config half of run.json goes out before training so the dashboard can show the run while it trains
    lifecycle.stamp(
        out,
        model=args.model,
        task=args.task,
        adapter=adapter.__name__.lower(),
        loss=args.loss,
        rank=rank,
        **adapter_kwargs,
        lr=args.lr,
        seed=args.seed,
        params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        gpu=torch.cuda.get_device_name(0),
    )

    start = time.time()
    os.chdir(
        out
    )  # Unsloth's rollouts write their placeholder LoRA config dir into the cwd
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    # stamped before any cleanup so a cleanup error can't hide a finished run
    summary = lifecycle.stamp(
        out,
        steps=trainer.state.global_step,
        train_hours=round((time.time() - start) / 3600, 3),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
    lifecycle.remove_checkpoints(out)
    print(
        f"peak VRAM: {summary['peak_vram_gb']:.1f} GiB, {summary['params']} trainable params"
    )
