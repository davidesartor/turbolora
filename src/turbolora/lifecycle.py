"""Run-dir bookkeeping around training: preemption, resume, finish stamps, and the bases a restart must reuse."""

from turbolora.adapters import SVD_B  # first: pulls in unsloth before transformers

import json
import shutil
import signal
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import TrainerCallback

# resume points; the snapshots, not these, hold the trained adapters
CHECKPOINTING = dict(save_steps=25, save_total_limit=2)


class StopFlag:
    """Raised by the SIGUSR1 (wall limit) / SIGTERM (preemption) Slurm sends ahead of a kill; slurm/env.sh forwards both."""

    def __init__(self):
        self.requested = False
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, lambda *_: setattr(self, "requested", True))


class SaveOnPreempt(TrainerCallback):
    """Checkpoint at the step after a stop signal so the requeue resumes from it."""

    def __init__(self):
        self.stop = StopFlag()

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop.requested:
            control.should_save = True
            self.stop.requested = False


class CheckResume(TrainerCallback):
    """Once the checkpoint is restored, assert the rebuilt adapter reproduces its materialized lora_B (same SVD signs and P).

    Tolerance: bf16 storage costs ~0.3%; near-degenerate singular pairs (e.g. Qwen2.5-7B layer-0 up_proj, σ₂/σ₃ = 4.711/4.705)
    give solver-dependent directions worth up to ~2%; a flipped sign is ≥13%.
    """

    def __init__(self, model, checkpoint: Path):
        self.model, self.checkpoint = model, checkpoint

    def on_train_begin(self, args, state, control, **kwargs):
        saved = load_file(self.checkpoint / "adapter_model.safetensors")
        live = self.model.state_dict()
        for key, expected in saved.items():
            if not key.endswith(".lora_B.weight"):
                continue
            actual = (
                live[key.replace(".lora_B.weight", ".lora_B.default.weight")]
                .detach()
                .float()
                .cpu()
            )
            error = (actual - expected.float()).norm() / max(
                expected.float().norm(), 1e-12
            )
            if error > 5e-2:
                raise RuntimeError(
                    f"resumed adapter differs from {self.checkpoint} at {key} (rel err {error:.3f}): SVD bases or P mismatch"
                )
        print(f"resumed adapter matches {self.checkpoint}")


class CurveLogger(TrainerCallback):
    """Stamps peak VRAM and elapsed wall time on every logged step and rewrites curves.jsonl from log_history."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        extra = dict(
            peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
            elapsed_hours=(time.time() - self.start) / 3600,
        )
        logs.update(extra)
        # Trainer.log copies into log_history before on_log, so stamp the checkpointed copy too
        if state.log_history and state.log_history[-1].get("step") == state.global_step:
            state.log_history[-1].update(extra)
        # rewritten whole every step: resume-safe, and the curve outlives the rotating checkpoints
        with (Path(args.output_dir) / "curves.jsonl").open("w") as f:
            f.writelines(json.dumps(row) + "\n" for row in state.log_history)


def log_curves(trainer) -> None:
    """Install CurveLogger ahead of every other callback so its extra keys are in the log dict they see."""
    trainer.callback_handler.callbacks.insert(0, CurveLogger())


def snapshots(out: Path) -> list[Path]:
    return sorted(out.glob("snapshots/step-*"), key=lambda p: int(p.name.split("-")[1]))


def stamp(out: Path, **fields) -> dict:
    """Merge `fields` into run.json; the dashboard reads the run while it trains and `train_hours` marks it finished."""
    run_json = out / "run.json"
    summary = (json.loads(run_json.read_text()) if run_json.is_file() else {}) | fields
    run_json.write_text(json.dumps(summary, indent=1))
    return summary


def finished(out: Path) -> bool:
    run_json = out / "run.json"
    return run_json.is_file() and "train_hours" in json.loads(run_json.read_text())


def last_checkpoint(out: Path) -> Path | None:
    """Newest complete checkpoint-N: the Trainer writes trainer_state.json last."""
    complete = [
        c for c in out.glob("checkpoint-*") if (c / "trainer_state.json").is_file()
    ]
    return max(complete, key=lambda c: int(c.name.split("-")[1]), default=None)


def resume_checkpoint(out: Path) -> Path | None:
    """last_checkpoint after pruning the husks: empty (finish cleanup blocked by an NFS .nfs* stub) or torn (killed mid-save)."""
    for husk in out.glob("checkpoint-*"):
        if not (husk / "trainer_state.json").is_file():
            shutil.rmtree(husk, ignore_errors=True)
    return last_checkpoint(out)


def stamp_if_evaluated(out: Path) -> bool:
    """A kill between the final eval@4 and the stamp leaves a finished run without checkpoints: stamp it from the curves."""
    done = snapshots(out)
    if not done or not (done[-1] / "eval@4" / "summary.json").is_file():
        return False
    curves = [
        json.loads(line) for line in (out / "curves.jsonl").read_text().splitlines()
    ]
    summary = stamp(
        out,
        steps=int(done[-1].name.split("-")[1]),
        train_hours=round(max(r.get("elapsed_hours", 0) for r in curves), 3),
        peak_vram_gb=round(max(r.get("peak_vram_gib", 0) for r in curves), 2),
    )
    print(
        f"already finished at step {summary['steps']}: stamped run.json, nothing to train"
    )
    return True


def remove_checkpoints(out: Path) -> None:
    """Best effort: a file still open in-process becomes an NFS .nfs* stub that only vanishes at exit; the next start prunes it."""
    for checkpoint in out.glob("checkpoint-*"):
        shutil.rmtree(checkpoint, ignore_errors=True)


def trained_bases(
    run: Path, checkpoint: Path | None = None
) -> dict[str, Tensor] | None:
    """The `<module>.lora_{A.weight,B.weight,v}` tensors `run` trained with, None before its first export.

    A checkpoint has all three; the final_adapter export strips lora_v, so it comes from the snapshot the export was made at
    (a tied v is stored once, under the first module).
    """
    if checkpoint is not None:
        return {
            k: t
            for k, t in load_file(checkpoint / "adapter_model.safetensors").items()
            if ".lora_" in k
        }
    export = run / "final_adapter" / "adapter_model.safetensors"
    if not export.is_file():
        return None
    bases = {k: t for k, t in load_file(export).items() if ".lora_" in k}
    saved = [
        s / "trainable.safetensors"
        for s in snapshots(run)
        if (s / "trainable.safetensors").is_file()
    ]
    vs = (
        {
            k.removesuffix(".default"): t
            for k, t in load_file(saved[-1]).items()
            if k.endswith(".lora_v.default")
        }
        if saved
        else {}
    )
    if vs:
        for name in [
            k.removesuffix(".lora_B.weight")
            for k in bases
            if k.endswith(".lora_B.weight")
        ]:
            bases[f"{name}.lora_v"] = (
                vs[f"{name}.lora_v"] if len(vs) > 1 else next(iter(vs.values()))
            )
    return bases


def pin_signs(model, bases: dict[str, Tensor]) -> None:
    """Flip each B0 = UΣ's columns to the signs of the trained lora_B = U'·Σ·R(v) in `bases`.

    Requeues before 2026-09-07 took U from a fresh SVD but Vᵀ from the checkpoint, so such a run trained with U' = U·D for a
    sign matrix D; rebuilding B0 from W·V alone would flip those components back. A zero lora_B (v = 0) carries no signs.
    """
    for name, module in model.named_modules():
        if not isinstance(module, SVD_B):
            continue
        layer = name.removesuffix(".lora_B.default")
        B = bases.get(f"{layer}.lora_B.weight")
        if B is None or not B.any():
            continue
        if f"{layer}.lora_v" not in bases:
            raise KeyError(
                f"bases has lora_B but no lora_v for {layer}: pass the snapshot's or checkpoint's v"
            )
        B0 = module.B0
        # Uᵀ·B·Rᵀ = D·Σ·(R·Rᵀ) has diagonal D·Σ·‖Rᵢ‖² (and Σ > 0): reads D without inverting an ill-conditioned R
        R = module.rotation(bases[f"{layer}.lora_v"].to(B0))
        signs = torch.sign(torch.diagonal(B0.T @ B.to(B0) @ R.T))
        module.B0 = B0 * torch.where(signs == 0, 1.0, signs)
