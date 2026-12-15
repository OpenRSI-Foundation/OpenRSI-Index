# Benchmark-owned Search-R1 rollout and reward for Baseline 1 / Baseline 2.
#
# Adapted from miles@9011e81 examples/experimental/search-r1/generate_with_search.py and
# aligned with Search-R1@598e61bd search_r1/llm_agent/generation.py + train_grpo.sh:
#   * up to MAX_TURNS search turns, then one final turn in which a search is not executed
#   * each turn stops at </search> or </answer> (Search-R1 _postprocess_responses)
#   * at most 500 new tokens per turn (--rollout-max-response-len 500 = max_response_length)
#   * retrieved observation truncated to 500 tokens (max_obs_length)
#   * whole sequence capped at 4096 tokens (max_prompt_length)
#   * reward = exact match (1/0), every format score 0 (Search-R1 qa_em.compute_score_em)
# Differences from the miles example: tokens are sent as input_ids (no re-tokenization of the
# growing text), max_turns 2 -> 4, format_score 0.2 -> 0, stop strings, obs/context caps, final turn.

import asyncio
import os
import re

import aiohttp
from qa_em_format import compute_score_em

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.utils.http_utils import post
from miles.utils.types import Sample

MAX_TURNS = int(os.environ.get("SEARCH_R1_MAX_TURNS", "4"))
TOPK = 3
SEARCH_URL = os.environ.get("SEARCH_R1_URL", "http://127.0.0.1:8000/retrieve")
MAX_OBS_TOKENS = 500
MAX_CONTEXT_TOKENS = 4096
STOP = ["</search>", "</answer>"]
INVALID_OBS = (
    "\nMy previous action is invalid. If I want to search, I should put the query between <search> and "
    "</search>. If I want to give the final answer, I should put the answer between <answer> and </answer>. "
    "Let me try again.\n"
)

SEMAPHORE = asyncio.Semaphore(256)


def _passages2string(retrieval_result):
    out = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        out += f"Doc {idx + 1}(Title: {title}) {text}\n"
    return out


_SESSION = None
SEARCH_FAILURES = 0


async def _post_retrieve(query: str):
    global _SESSION
    if _SESSION is None or _SESSION.closed or _SESSION._loop is not asyncio.get_running_loop():
        _SESSION = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))
    async with _SESSION.post(SEARCH_URL, json={"queries": [query], "topk": TOPK, "return_scores": False}) as r:
        r.raise_for_status()
        return (await r.json())["result"][0]


async def search(query: str) -> str:
    """Query the local retriever with retries (the miles helper returned [] silently on a 60 s timeout)."""
    global SEARCH_FAILURES
    async with SEMAPHORE:
        for attempt in range(4):
            try:
                docs = await _post_retrieve(query)
                break
            except Exception as e:
                if attempt == 3:
                    SEARCH_FAILURES += 1
                    print(f"[search] giving up after retries ({SEARCH_FAILURES} total): {type(e).__name__} {e}")
                    docs = []
                else:
                    await asyncio.sleep(2 ** attempt)
    return _passages2string([{"document": {"contents": d["contents"]}} for d in docs])


def parse_action(text: str):
    match = re.search(r"<(search|answer)>(.*?)</\1>", text, re.DOTALL)
    if match:
        return match.group(1), match.group(2).strip()
    return None, ""


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, sample, sampling_params = input.args, input.sample, input.sampling_params
    assert not args.partial_rollout, "partial rollout is not supported by this generate function"
    tokenizer = input.state.tokenizer
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    prompt_ids = tokenizer(sample.prompt, add_special_tokens=False)["input_ids"]
    response = ""
    response_ids: list[int] = []
    loss_mask: list[int] = []
    log_probs: list[float] = []
    truncated = False
    per_turn_cap = sampling_params["max_new_tokens"]

    for turn in range(MAX_TURNS + 1):
        budget = MAX_CONTEXT_TOKENS - len(prompt_ids) - len(response_ids)
        if budget <= 0:
            truncated = True
            break
        params = dict(sampling_params)
        params["max_new_tokens"] = min(per_turn_cap, budget)
        params["stop"] = STOP
        params["no_stop_trim"] = True
        output = await post(
            url, {"input_ids": prompt_ids + response_ids, "sampling_params": params, "return_logprob": True}
        )
        meta = output["meta_info"]
        finish = meta["finish_reason"]["type"]
        if finish == "abort":
            sample.status = Sample.Status.ABORTED
            return GenerateFnOutput(samples=sample)

        token_logprobs = meta["output_token_logprobs"]
        cur_ids = [t[1] for t in token_logprobs]
        if getattr(args, "fully_async", False) and cur_ids:
            from miles.utils.types import WeightVersionsPerCall
            version = WeightVersionsPerCall.from_meta_info(
                meta, output_end=len(prompt_ids) + len(response_ids) + len(cur_ids))
            version.validate(num_tokens=len(prompt_ids) + len(response_ids) + len(cur_ids))
            if (not version.spans or any(not str(span.version).isdigit() for span in version.spans)
                    or sum(span.abs_end - span.abs_start for span in version.spans) != len(cur_ids)):
                raise ValueError("async rollout requires numeric engine versions for every generated token")
            sample.weight_versions.append(version)
        cur_text = output["text"]
        response += cur_text
        response_ids += cur_ids
        loss_mask += [1] * len(cur_ids)
        log_probs += [t[0] for t in token_logprobs]

        if finish == "length":
            truncated = True
            break
        if turn == MAX_TURNS:  # final turn: Search-R1 does not execute a search here
            break

        action, content = parse_action(cur_text)
        if action == "answer":
            break
        if action == "search":
            obs = f"\n\n<information>{(await search(content)).strip()}</information>\n\n"
        else:
            obs = INVALID_OBS
        obs_ids = tokenizer(obs, add_special_tokens=False)["input_ids"][:MAX_OBS_TOKENS]
        response += tokenizer.decode(obs_ids)
        response_ids += obs_ids
        loss_mask += [0] * len(obs_ids)
        log_probs += [0.0] * len(obs_ids)

    if len(prompt_ids) + len(response_ids) > MAX_CONTEXT_TOKENS:
        # an observation can push past the cap; drop the overflow like Search-R1's max_prompt_length cut
        keep = MAX_CONTEXT_TOKENS - len(prompt_ids)
        response_ids, loss_mask, log_probs = response_ids[:keep], loss_mask[:keep], log_probs[:keep]
        response = tokenizer.decode(response_ids)
        truncated = True

    sample.tokens = prompt_ids + response_ids
    sample.response_length = len(response_ids)
    sample.response = response
    sample.loss_mask = loss_mask
    sample.rollout_log_probs = log_probs
    sample.status = Sample.Status.TRUNCATED if truncated else Sample.Status.COMPLETED
    return GenerateFnOutput(samples=sample)


async def reward_func(args, sample, **kwargs):
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")
    return compute_score_em(
        solution_str=sample.prompt + sample.response,
        ground_truth=sample.label["ground_truth"],
        format_score=0.0,
    )
