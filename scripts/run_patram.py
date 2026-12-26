"""Cloud-GPU adapter stub for bharatgenai/Patram1.5-7B.

Needs a 20 GB+ GPU and HF_TOKEN after accepting access on Hugging Face.
Per PRD 6.1, copy the exact message and generation format from
examples/hf_examples.py in the gated model repo instead of guessing it.
"""
import os


def make_live_reader(model_id="bharatgenai/Patram1.5-7B", vllm_url=None):
    """Return live(image_path, prompt) -> str for CachedReader."""
    if vllm_url:
        raise NotImplementedError(
            f"Configure vLLM request format for {vllm_url} from Patram's vllm_patch examples."
        )
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "HF_TOKEN is not set. Accept access on https://huggingface.co/bharatgenai/Patram1.5-7B "
            "and run on a 20 GB+ GPU machine with HF_TOKEN exported."
        )
    raise NotImplementedError(
        f"Copy loading and greedy generation (do_sample=False) from examples/hf_examples.py "
        f"in {model_id} here before running --live."
    )
