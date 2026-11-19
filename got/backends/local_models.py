"""
Real open-source LLM backends. No API keys anywhere.
====================================================

Three concrete backends, matched to three hardware situations:

+---------------+------------------------+-----------------------------------+
| Backend       | Where it runs          | Typical model                     |
+===============+========================+===================================+
| LlamaCppLM    | This laptop, CPU only  | Qwen2.5-1.5B-Instruct Q4_K_M      |
|               | (3.5 GB RAM budget)    | (~1 GB on disk)                   |
+---------------+------------------------+-----------------------------------+
| HFLM          | HPC, 1 GPU             | Llama-3.1-8B-Instruct (fp16/4bit) |
+---------------+------------------------+-----------------------------------+
| VLLMLM        | HPC, 1-8 GPUs          | Llama-3.1-70B-Instruct, Qwen2.5   |
|               | highest throughput     |                                   |
+---------------+------------------------+-----------------------------------+

All three import their heavy dependency *lazily*, inside ``__init__``. This is
deliberate: ``import got`` must stay fast and must not fail on a machine where
vLLM is not installed (like this laptop). You only pay for what you use.

Chat templating
---------------
Instruction-tuned open models are trained with a specific chat template
(``<|im_start|>`` for Qwen, ``<|begin_of_text|>`` for Llama 3, etc). Feeding a
raw prompt without that scaffolding measurably degrades output quality and is
a classic source of "my replication got bad numbers" bugs. We therefore apply
the tokenizer's own ``apply_chat_template`` wherever one is available, rather
than hand-rolling the format.

HPC cost notes
--------------
Two settings in ``VLLMLM`` matter far more than anything else for cluster bills:

* **Batching.** ``_generate_batch`` hands vLLM the whole prompt list in one
  ``generate()`` call so its continuous batcher can keep the GPU saturated.
  Feeding prompts one at a time can leave a large GPU 90%+ idle.
* **Prefix caching.** Every prompt a task issues shares a long identical
  prefix (the instructions and the few-shot example). With
  ``enable_prefix_caching=True`` vLLM computes that prefix's KV cache once and
  reuses it, so prefill cost collapses to the few tokens that actually differ.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from .base import AbstractLanguageModel

# A single shared system prompt. Kept short and neutral: GoT relies on the
# task prompts themselves carrying the instructions, and a verbose system
# prompt would add token cost to every single call. It is also identical
# across calls, which makes it free under prefix caching.
DEFAULT_SYSTEM_PROMPT = (
    "You are a precise assistant. Follow the user's output format exactly. "
    "Do not add explanations unless explicitly asked."
)

_THINK_OPEN = "<think>"


def build_messages(prompt: str, system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT):
    """Chat messages for one prompt; a falsy ``system_prompt`` omits the system turn.

    DeepSeek advises against any system prompt for the R1 distills, and ours
    ("Do not add explanations") actively discourages the reasoning that the
    step-entropy experiment measures - so that experiment runs without one.
    """
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def position_entropies(lp_dict, sampled_id):
    """Both per-position uncertainty scores from one vLLM logprob dict.

    Returns ``(dist_bits, sampled_neg_plogp)``:

    * ``dist_bits`` - entropy of the returned top-k (plus the sampled token
      if vLLM added it), renormalised, in bits. Approximates the paper's
      Eq. (sum over the vocabulary); a lower bound.
    * ``sampled_neg_plogp`` - ``-p ln p`` of the sampled token alone, in nats.
      This is what the official implementation computes
      (``compute_neg_plogp`` on the chosen token's logprob), not the paper's
      formula. ``None`` if the sampled token is missing from the dict.
    """
    import math as _math
    from ..entropy import token_entropy

    vals = [getattr(v, "logprob", v) for v in lp_dict.values()]
    dist = token_entropy(vals)
    samp = None
    if sampled_id is not None and sampled_id in lp_dict:
        lp = getattr(lp_dict[sampled_id], "logprob", lp_dict[sampled_id])
        samp = -_math.exp(lp) * lp
    return dist, samp


def join_prefill(rendered: str, prefill: str) -> str:
    """Append an assistant prefill to a rendered generation prompt.

    Some chat templates (the DeepSeek-R1 distills) already end the generation
    prompt with ``<think>\\n``. A prefill that opens its own ``<think>`` would
    then produce ``<think>\\n<think>`` - a shape the model never saw in
    training. In that case the prefill's opening tag is dropped so exactly one
    think block is open. Anything else is concatenated unchanged.
    """
    if (prefill and rendered.rstrip().endswith(_THINK_OPEN)
            and prefill.lstrip().startswith(_THINK_OPEN)):
        body = prefill.lstrip()[len(_THINK_OPEN):].lstrip("\n")
        sep = "" if rendered.endswith("\n") else "\n"
        return rendered + sep + body
    return rendered + prefill


class LlamaCppLM(AbstractLanguageModel):
    """Run a quantised GGUF model on CPU via ``llama-cpp-python``.

    This is the backend for *local* validation on a machine with no GPU.
    Quantised 1B-3B models fit comfortably in a few GB of RAM.

    There is no real batching here: llama.cpp on CPU processes sequences one
    at a time, so ``_generate_batch`` inherits the base class loop. That is
    fine -- this backend exists for correctness checking, not throughput.

    Parameters
    ----------
    model_path:
        Path to a ``.gguf`` file. See ``scripts/download_local_model.sh``.
    n_ctx:
        Context window. GoT prompts are small by design (that is the point of
        decomposition), so 4096 is ample and keeps the KV cache small -- an
        important consideration with only 3.5 GB of RAM.
    n_threads:
        CPU threads. Defaults to the machine's core count.
    """

    def __init__(
        self,
        model_path: str,
        model_name: str = "llamacpp",
        n_ctx: int = 4096,
        n_threads: Optional[int] = None,
        n_gpu_layers: int = 0,
        verbose: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model_name=model_name, **kwargs)

        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "llama-cpp-python is required for LlamaCppLM. "
                "Install with: pip install llama-cpp-python"
            ) from exc

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"GGUF model not found at {model_path!r}. "
                "Run scripts/download_local_model.sh to fetch one."
            )

        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads or os.cpu_count(),
            n_gpu_layers=n_gpu_layers,  # 0 = pure CPU
            verbose=verbose,
        )

    def _count_tokens(self, text: str) -> int:
        """Exact token count using the model's own tokenizer."""
        try:
            return len(self._llm.tokenize(text.encode("utf-8")))
        except Exception:
            return super()._count_tokens(text)

    def _generate(
        self,
        prompt: str,
        num_responses: int,
        max_tokens: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Draw ``num_responses`` completions.

        llama.cpp has no native n>1 sampling, so we loop. Each iteration is a
        fresh sample; with temperature > 0 they differ, which is what
        Generate(k) requires.
        """
        out: List[str] = []
        for _ in range(num_responses):
            result = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                stop=list(stop) if stop else None,
            )
            out.append(result["choices"][0]["message"]["content"].strip())
        return out


class HFLM(AbstractLanguageModel):
    """Run an open-weights model through HuggingFace ``transformers``.

    Use on the HPC when vLLM is unavailable or the model is small enough that
    raw ``transformers`` throughput suffices. Supports 4-bit loading through
    bitsandbytes so an 8B model fits on a single 16 GB card.

    ``_generate_batch`` does real left-padded batching, which is a large win
    over the base-class loop -- though still well short of vLLM's continuous
    batching. Prefer ``VLLMLM`` for long runs.
    """

    def __init__(
        self,
        model_id: str,
        model_name: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model_name=model_name or model_id, **kwargs)

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError("transformers and torch are required for HFLM") from exc

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Batched generation needs a pad token and LEFT padding: with right
        # padding the model would continue from pad tokens rather than from
        # the real prompt end, silently corrupting every short sequence in
        # the batch.
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

        model_kwargs: Dict[str, Any] = {"device_map": device}
        if dtype != "auto":
            model_kwargs["torch_dtype"] = getattr(torch, dtype)
        if load_in_4bit:
            # 4-bit NF4 quantisation: the standard way to fit a large model on
            # a single GPU with minimal quality loss.
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )

        self._model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self._model.eval()

    def _count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text))

    def _build_prompt(self, prompt: str) -> str:
        """Apply the model's chat template if it defines one."""
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def _generate(
        self,
        prompt: str,
        num_responses: int,
        max_tokens: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> List[str]:
        return self._generate_batch([prompt], num_responses, max_tokens, stop)[0]

    def _generate_batch(
        self,
        prompts: Sequence[str],
        num_responses: int,
        max_tokens: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> List[List[str]]:
        """Generate for all prompts in a single padded batch."""
        texts = [self._build_prompt(p) for p in prompts]
        inputs = self._tokenizer(
            texts, return_tensors="pt", padding=True
        ).to(self._model.device)

        with self._torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens or self.max_tokens,
                temperature=max(self.temperature, 1e-5),
                do_sample=self.temperature > 0,
                num_return_sequences=num_responses,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        # Left padding means every row's generated part starts at the same
        # offset, so one slice works for the whole batch.
        prompt_len = inputs["input_ids"].shape[-1]
        decoded = [
            self._tokenizer.decode(o[prompt_len:], skip_special_tokens=True).strip()
            for o in outputs
        ]

        # `generate` returns num_return_sequences rows per prompt, in order.
        grouped: List[List[str]] = []
        for i in range(len(prompts)):
            chunk = decoded[i * num_responses : (i + 1) * num_responses]
            grouped.append([self._apply_stop(c, stop) for c in chunk])
        return grouped

    @staticmethod
    def _apply_stop(text: str, stop: Optional[Sequence[str]]) -> str:
        """Truncate at the first stop string.

        ``transformers`` has no simple batched stop-string support, so we cut
        in post-processing. This does not save GPU time (the tokens were
        already generated) but it does keep parsing robust. Use vLLM when
        stop-driven early exit matters for cost.
        """
        if not stop:
            return text
        cut = len(text)
        for s in stop:
            idx = text.find(s)
            if idx != -1:
                cut = min(cut, idx)
        return text[:cut].strip()


class VLLMLM(AbstractLanguageModel):
    """Run an open-weights model through vLLM -- the HPC workhorse.

    vLLM's paged attention and continuous batching make it dramatically
    faster than plain ``transformers`` for the many-small-calls pattern GoT
    produces. It also samples n>1 natively in a single batched call, which
    maps perfectly onto Generate(k).

    Cost-relevant settings
    ----------------------
    enable_prefix_caching:
        On by default here. Every GoT prompt for a task shares a long
        identical prefix (instructions + few-shot example); caching its KV
        state turns prefill for that prefix into a lookup. This is close to
        free and is the largest single saving available on prefill.
    tensor_parallel_size:
        Should equal the number of GPUs in the SLURM allocation for models
        too large for one card.
    max_num_seqs:
        Upper bound on concurrent sequences. Raising it increases GPU
        utilisation for GoT's many-small-calls pattern; lower it if you hit
        out-of-memory during long runs.
    """

    #: vLLM computes the prompt once and samples n continuations from it, so
    #: prompt tokens must be charged once, not n times.
    shares_prompt_across_samples = True

    def __init__(
        self,
        model_id: str,
        model_name: Optional[str] = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        dtype: str = "auto",
        enable_prefix_caching: bool = True,
        max_num_seqs: int = 256,
        system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
        top_p: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(model_name=model_name or model_id, **kwargs)
        self.system_prompt = system_prompt
        self.top_p = top_p

        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "vLLM is required for VLLMLM. On the HPC: pip install vllm"
            ) from exc

        self._SamplingParams = SamplingParams

        llm_kwargs: Dict[str, Any] = {
            "model": model_id,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "dtype": dtype,
            "max_num_seqs": max_num_seqs,
        }
        # Older vLLM builds do not accept this kwarg; fall back rather than
        # crashing a queued HPC job over a version difference.
        try:
            self._llm = LLM(enable_prefix_caching=enable_prefix_caching, **llm_kwargs)
        except TypeError:
            self.logger.warning(
                "this vLLM build does not support enable_prefix_caching; "
                "continuing without it (prefill will cost more)"
            )
            self._llm = LLM(**llm_kwargs)

        self._tokenizer = self._llm.get_tokenizer()

    def _count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text))

    def _build_prompt(self, prompt: str, prefill: str = "") -> str:
        """Render the chat template, optionally pre-filling the reply.

        ``prefill`` is appended *after* the generation prompt, so the model
        continues an assistant turn that has already begun rather than
        answering a fresh user message.

        This matters for reasoning models. A model trained to emit
        <think>...</think> and then an answer behaves quite differently when
        reasoning is handed to it inside a user message versus when it finds
        that reasoning already present in its own turn - in the first case
        the text is something to read, in the second it is something to
        continue. Only the second matches how the model was trained, and the
        step-entropy protocol depends on it.

        See :func:`join_prefill` for templates that pre-open ``<think>``.
        """
        messages = build_messages(prompt, self.system_prompt)
        if getattr(self._tokenizer, "chat_template", None):
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return join_prefill(rendered, prefill)
        return prompt + prefill

    def _generate(
        self,
        prompt: str,
        num_responses: int,
        max_tokens: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> List[str]:
        return self._generate_batch([prompt], num_responses, max_tokens, stop)[0]

    def _generate_batch(
        self,
        prompts: Sequence[str],
        num_responses: int,
        max_tokens: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> List[List[str]]:
        """One vLLM call for the entire prompt list.

        This is the method that keeps the GPU busy: vLLM schedules all
        ``len(prompts) * num_responses`` sequences together through its
        continuous batcher.
        """
        params = self._SamplingParams(
            n=num_responses,
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            stop=list(stop) if stop else None,
        )
        outputs = self._llm.generate(
            [self._build_prompt(p) for p in prompts], params
        )
        # vLLM preserves input order in its output list.
        return [[c.text.strip() for c in out.outputs] for out in outputs]

    def generate_with_entropy(
        self,
        prompts,
        max_tokens=None,
        stop=None,
        logprobs: int = 20,
        prefills=None,
    ):
        """One greedy-ish sample per prompt, with per-token entropy.

        ``logprobs=k`` makes vLLM return the top-k log-probabilities at every
        generated position. Entropy is computed over those k, renormalised -
        see ``got/entropy.py`` on why that is a lower bound and why it is
        still sufficient for ranking steps.

        Requesting logprobs costs host memory proportional to
        k * tokens * sequences, so keep k modest on long chains.
        """
        params = self._SamplingParams(
            n=1,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=max_tokens or self.max_tokens,
            stop=list(stop) if stop else None,
            logprobs=logprobs,
        )
        pf = list(prefills) if prefills is not None else [""] * len(prompts)
        if len(pf) != len(prompts):
            raise ValueError("prefills must align 1:1 with prompts")
        outputs = self._llm.generate(
            [self._build_prompt(p, q) for p, q in zip(prompts, pf)], params
        )

        results = []
        for out in outputs:
            c = out.outputs[0]
            ents, samp, texts = [], [], []
            for pos, lp_dict in enumerate(c.logprobs or []):
                # vLLM gives {token_id: Logprob}. Logprob objects carry
                # .logprob and sometimes .decoded_token.
                tid = c.token_ids[pos] if pos < len(c.token_ids) else None
                d, s = position_entropies(lp_dict, tid)
                ents.append(d)
                samp.append(s)
                texts.append(self._tokenizer.decode([tid]) if tid is not None else "")
            # Account for the tokens this call consumed, like query() does.
            self.usage.n_calls += 1
            self.usage.n_batches += 0
            self.usage.completion_tokens += len(c.token_ids)
            self.usage.prompt_tokens += len(out.prompt_token_ids or [])
            results.append({
                "text": c.text,
                "token_entropies": ents,
                # None at positions where the sampled token was absent.
                "token_sampled_neg_plogp": samp,
                "token_texts": texts,
                "n_tokens": len(c.token_ids),
                "finish_reason": getattr(c, "finish_reason", None),
            })
        self.usage.n_batches += 1
        return results
