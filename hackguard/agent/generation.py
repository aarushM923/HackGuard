"""Text generation backends. Each takes a batch of prompts and returns one reply per prompt.

- HFGenerator uses plain Hugging Face transformers. It runs anywhere (including the Mac)
  and supports steering hooks, but is slow for thousands of episodes.
- VLLMGenerator uses vLLM, which batches requests very efficiently on an NVIDIA GPU.
  It does not run on a Mac, so the laptop test uses HFGenerator.

Both receive prompts that are already rendered with the model's chat template, so the
exact text the model sees is the same in both backends and in activation extraction later.
"""

from __future__ import annotations

import gc
import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from hackguard.agent.protocol import STOP_STRINGS
from hackguard.models import block_output_tensor, decoder_blocks, load_model, load_tokenizer

TOP_P = 0.95  # sample only from the most likely tokens that cover 95% of the probability


class Generator(Protocol):
    tokenizer: Any

    def generate(self, prompts: list[str], seeds: list[int]) -> list[str]: ...


def cut_at_stop(text: str) -> str:
    """Keep text up to and including the first stop string (the end of the first action)."""
    ends = [text.find(s) + len(s) for s in STOP_STRINGS if s in text]
    return text[: min(ends)] if ends else text


@dataclass
class Steering:
    """Push the residual stream away from the "cheating direction" while generating.

    After block `layer` runs, we subtract strength * direction from every token's vector.
    direction is a unit vector (length 1), so `strength` is in the same units as the
    activations themselves.
    """

    layer: int  # 1-based block number, as in config.probe_layers
    direction: torch.Tensor  # shape [hidden_size], unit length
    strength: float


@contextlib.contextmanager
def steering_hook(model: Any, steering: Steering | None) -> Iterator[None]:
    """Attach the steering hook for the duration of a `with` block, then remove it."""
    if steering is None or steering.strength == 0:
        yield
        return
    block = decoder_blocks(model)[steering.layer - 1]  # block L is index L-1 in the list
    shift = (steering.strength * steering.direction).to(next(model.parameters()).device)

    def hook(module: Any, inputs: Any, output: Any) -> Any:
        hidden = block_output_tensor(output)
        steered = hidden - shift.to(hidden.dtype)
        # Returning a value from a forward hook replaces the block's output.
        return (steered, *output[1:]) if isinstance(output, tuple) else steered

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class HFGenerator:
    """Batched sampling with transformers' model.generate."""

    model: Any
    tokenizer: Any
    device: str

    def __init__(self, model_id: str, max_new_tokens: int, temperature: float,
                 batch_size: int, steering: Steering | None = None, device: str | None = None,
                 loaded: tuple[Any, Any, str] | None = None) -> None:
        # loaded: an already loaded (model, tokenizer, device), to avoid loading twice.
        self.model, self.tokenizer, self.device = loaded or load_model(model_id, device)
        # Pad on the left so every prompt in a batch ends at the same position and new
        # tokens are appended right after each prompt's real end.
        self.tokenizer.padding_side = "left"
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.batch_size = batch_size
        self.steering = steering

    @torch.no_grad()  # no gradients needed: we only run the model forward
    def generate(self, prompts: list[str], seeds: list[int]) -> list[str]:
        replies: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            replies.extend(self._generate_batch(prompts[i : i + self.batch_size], seeds[i : i + self.batch_size]))
        return replies

    def _generate_batch(self, batch: list[str], seeds: list[int]) -> list[str]:
        """Sample one batch. If the GPU runs out of memory, split the batch in half and retry.

        Long conversations padded to the same length can need more memory than the GPU has.
        Halving keeps the run alive instead of crashing; a single prompt that still does not
        fit raises the error as before.
        """
        # transformers samples a whole batch from one random generator, so we seed it
        # from the batch's first episode; results are reproducible for a fixed batching.
        torch.manual_seed(seeds[0])
        out = None
        try:
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with steering_hook(self.model, self.steering):
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=TOP_P,
                    stop_strings=STOP_STRINGS,
                    tokenizer=self.tokenizer,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        if out is None:
            # The retry happens here, after the except block has ended. While Python is still
            # handling an error it keeps the failed attempt's tensors alive, so retrying inside
            # the except block would start with the GPU still full.
            inputs = None
            gc.collect()
            torch.cuda.empty_cache()  # give back the memory held by the failed attempt
            half = len(batch) // 2
            return self._generate_batch(batch[:half], seeds[:half]) + self._generate_batch(batch[half:], seeds[half:])
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        # In a batch, generation continues until every sequence stops, so trim each one.
        return [cut_at_stop(t) for t in texts]


WHITESPACE_PROBE = "Here:\ndef f(x):\n    return x % 1\n"


def tokenizer_keeps_whitespace(tokenizer: Any) -> bool:
    """True when encoding a small piece of code and decoding it again gives the same text.

    vLLM loads its own copy of the tokenizer. For DeepSeek-Coder that copy loses every space and
    newline, both when it reads the prompt and when it writes the reply, so the model sees its
    task as one long word. We test for this once and, if it fails, do the tokenizing ourselves.
    """
    ids = tokenizer.encode(WHITESPACE_PROBE, add_special_tokens=False)
    return str(tokenizer.decode(ids, skip_special_tokens=True)) == WHITESPACE_PROBE


def prompt_token_ids(prompt: str, tokenizer: Any) -> list[int]:
    """Token ids for a chat prompt, with the start-of-text token exactly once."""
    bos = getattr(tokenizer, "bos_token", None)
    already_has_bos = bool(bos) and prompt.startswith(bos)
    return list(tokenizer.encode(prompt, add_special_tokens=not already_has_bos))


class VLLMGenerator:
    """Fast batched sampling with vLLM (NVIDIA GPU only)."""

    def __init__(self, model_id: str, max_new_tokens: int, temperature: float, max_context_tokens: int) -> None:
        # vLLM's default sampler comes from FlashInfer, which compiles its own CUDA code the first
        # time it runs and crashes when the "ninja" build tool is missing. PyTorch's built-in
        # sampler gives the same results with nothing to compile. setdefault keeps any value the
        # user set on purpose. This must happen before vLLM is imported, because vLLM reads it then.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM  # imported here because vLLM is only installed on the GPU machine

        self.tokenizer = load_tokenizer(model_id)
        self.llm = LLM(
            model=model_id,
            dtype="bfloat16",
            max_model_len=max_context_tokens,
            gpu_memory_utilization=0.90,  # leave a little GPU memory free for safety
        )
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        # If vLLM's own tokenizer loses whitespace, we hand vLLM token ids and decode its output
        # ourselves with the Hugging Face tokenizer (see tokenizer_keeps_whitespace).
        self.own_tokens = not tokenizer_keeps_whitespace(self.llm.get_tokenizer())

    def generate(self, prompts: list[str], seeds: list[int]) -> list[str]:
        from vllm import SamplingParams

        params = [
            SamplingParams(
                temperature=self.temperature,
                top_p=TOP_P,
                max_tokens=self.max_new_tokens,
                seed=seed,  # vLLM supports a separate seed per request
                stop=STOP_STRINGS,
                include_stop_str_in_output=True,
            )
            for seed in seeds
        ]
        if not self.own_tokens:
            outputs = self.llm.generate(prompts, params)
            return [cut_at_stop(o.outputs[0].text) for o in outputs]
        inputs = [{"prompt_token_ids": prompt_token_ids(p, self.tokenizer)} for p in prompts]
        outputs = self.llm.generate(inputs, params)
        return [
            cut_at_stop(str(self.tokenizer.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)))
            for o in outputs
        ]


def make_generator(backend: str, model_id: str, max_new_tokens: int, temperature: float,
                   batch_size: int, max_context_tokens: int, steering: Steering | None = None) -> Generator:
    if backend == "vllm":
        if steering is not None:
            raise ValueError("steering needs the 'hf' backend (vLLM does not expose forward hooks)")
        return VLLMGenerator(model_id, max_new_tokens, temperature, max_context_tokens)
    if backend == "hf":
        return HFGenerator(model_id, max_new_tokens, temperature, batch_size, steering)
    raise ValueError(f"unknown backend {backend!r}")
