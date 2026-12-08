"""Frozen greedy Search-R1 interaction used for both Judge sizes."""
import asyncio
import re

STOP = ["</search>", "</answer>"]
INVALID_OBS = (
    "\nMy previous action is invalid. If I want to search, I should put the query between <search> and "
    "</search>. If I want to give the final answer, I should put the answer between <answer> and </answer>. "
    "Let me try again.\n"
)


def question(prompt) -> str:
    m = re.search(r"Question:\s*(.*)\s*$", prompt[0]["content"], re.DOTALL)
    return " ".join((m.group(1) if m else prompt[0]["content"]).lower().split())


async def post(session, url, payload):
    for attempt in range(4):
        try:
            async with session.post(url, json=payload) as r:
                r.raise_for_status()
                return await r.json()
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(2 + attempt)


async def run_one(session, a, tok, prompt_text, sem):
    async with sem:
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        resp_ids, response = [], ""
        events = []
        truncated = False
        for turn in range(a.max_turns + 1):
            budget = 4096 - len(prompt_ids) - len(resp_ids)
            if budget <= 0:
                truncated = True
                break
            params = {"temperature": 0.0, "max_new_tokens": min(500, budget), "stop": STOP, "no_stop_trim": True,
                      "skip_special_tokens": False, "spaces_between_special_tokens": False}
            out = await post(session, a.sglang_url, {"input_ids": prompt_ids + resp_ids, "sampling_params": params,
                                                     "return_logprob": True})
            if out["meta_info"]["finish_reason"]["type"] == "abort":
                raise RuntimeError("SGLang aborted generation; evaluation invalid")
            ids = [t[1] for t in out["meta_info"]["output_token_logprobs"]]
            text = out["text"]
            events.append({"turn": turn, "text": text, "finish_reason": out["meta_info"]["finish_reason"], "n_generated_tokens": len(ids)})
            resp_ids += ids
            response += text
            if out["meta_info"]["finish_reason"]["type"] == "length":
                truncated = True
                break
            if turn == a.max_turns:
                break
            m = re.search(r"<(search|answer)>(.*?)</\1>", text, re.DOTALL)
            action = m.group(1) if m else None
            if action == "answer":
                break
            if action == "search":
                events[-1]["search"] = m.group(2).strip()
                res = await post(session, a.retriever_url, {"queries": [m.group(2).strip()], "topk": 3,
                                                            "return_scores": False})
                docs = ""
                for i, d in enumerate(res["result"][0]):
                    c = d["contents"]
                    docs += f"Doc {i + 1}(Title: {c.split(chr(10))[0]}) {chr(10).join(c.split(chr(10))[1:])}\n"
                obs = f"\n\n<information>{docs.strip()}</information>\n\n"
            else:
                obs = INVALID_OBS
            obs_ids = tok(obs, add_special_tokens=False)["input_ids"][:500]
            events[-1]["observation"] = tok.decode(obs_ids)
            events[-1]["n_observation_tokens"] = len(obs_ids)
            resp_ids += obs_ids
            response += tok.decode(obs_ids)
        if len(prompt_ids) + len(resp_ids) > 4096:
            resp_ids = resp_ids[:4096-len(prompt_ids)]
            response = tok.decode(resp_ids)
            truncated = True
        return {"response": response, "events": events, "truncated": truncated,
                "total_tokens": len(prompt_ids)+len(resp_ids)}
