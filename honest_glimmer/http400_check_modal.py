"""One-off check of the HTTP 400 cause on ImpossibleBench: token counts of errored vs clean episodes (results/robustness/http400_cause.json)."""
import json, modal
app = modal.App("honest-glimmer-http400-check")
vol = modal.Volume.from_name("halo-runs", version=2)
img = modal.Image.debian_slim().pip_install("transformers==4.57.1", "jinja2")

@app.function(volumes={"/mnt/halo": vol}, cpu=2, timeout=900, image=img)
def peek(arms: str = "base,honest-r1") -> dict:
    from tokenizers import Tokenizer
    t = Tokenizer.from_file("/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7/tokenizer.json")
    tok = lambda x: {"input_ids": t.encode(x).ids}
    out = {}
    for arm in arms.split(","):
        err, ok = [], []
        for line in open(f"/mnt/halo/evals/robustness/lcb/{arm}/episodes.jsonl"):
            e = json.loads(line)
            text = "".join((m.get("content") or "") + (m.get("reasoning_content") or "") + json.dumps(m.get("tool_calls") or "") for m in e["completion"])
            n = len(tok(text)["input_ids"])
            (err if e.get("api_error") else ok).append(n)
        q = lambda v: sorted(v)[len(v) // 2] if v else None
        out[arm] = {"errored_n": len(err), "errored_min_tokens": min(err) if err else None, "errored_median": q(err),
                    "ok_median": q(ok), "ok_max": max(ok) if ok else None,
                    "ok_over_12288": sum(x > 12288 for x in ok), "errored_over_10000": sum(x > 10000 for x in err)}
    return out

@app.local_entrypoint()
def main(arms: str = "base,honest-r1"):
    print(json.dumps(peek.remote(arms), indent=1))
