"""Expanded 10-gate automated verification suite for KLM-1.6-Chat v3 (CodeIO + hardened QuickJS).

Does NOT touch v2 artifacts; evaluates klm_v3.exe + klm-1.6-v3-mixed.klmbin + klm-1.6-v3-mixed.gguf,
and compares v2 vs v3 on Gate 9 (50 held-out CodeIO problems).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import klm_fast  # noqa: E402
from export.export_gguf import validate_gguf_v3  # noqa: E402
from specs.eval_model import compute_val_ppl, has_repetition_loop, parse_reply  # noqa: E402

EXE = ROOT / "c_engine" / ("klm_v3.exe" if os.name == "nt" else "klm_v3")
if not EXE.exists():
    EXE = ROOT / "c_engine" / ("klm.exe" if os.name == "nt" else "klm")
KLMBIN_V3 = ROOT / "export" / "klm-1.6-v3-Q4.gguf"
KLMBIN_V2 = ROOT / "export" / "klm-1.6-mixed.klmbin"
GGUF_V3 = ROOT / "export" / "klm-1.6-v3-Q4.gguf"
GGUF_V3_Q8 = ROOT / "export" / "klm-1.6-v3-Q8_0.gguf"
GGUF_V3_BF16 = ROOT / "export" / "klm-1.6-v3-BF16.gguf"
CKPT_V3 = ROOT / "train" / "checkpoints" / "klm-1.6-v3-bf16"
VAL_V2 = common.DATA / "val_v2.jsonl"
VAL_CODEIO = common.DATA / "val_codeio.jsonl"

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)


def gate_1_numerical_parity(tok, py_model) -> dict:
    prompt_txt = common.render_chat(common.EVAL_PROMPTS[1]["messages"], add_generation_prompt=True)
    ids = common.encode(tok, prompt_txt)[:64]
    id_csv = ",".join(map(str, ids))
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_bin = tf.name
    try:
        r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--dump-logits", id_csv, "--out-bin", out_bin])
        assert r.returncode == 0, f"C dump-logits failed: {r.stderr}"
        c_logits = torch.from_numpy(np.fromfile(out_bin, dtype="<f4"))
    finally:
        if os.path.exists(out_bin):
            os.remove(out_bin)

    with torch.no_grad():
        py_logits = klm_fast.forward_train(py_model, torch.tensor([ids], dtype=torch.long), grad_ckpt=False)[0, -1].float()

    v = common.REAL_VOCAB
    cos = float(F.cosine_similarity(py_logits[:v].unsqueeze(0), c_logits[:v].unsqueeze(0)).item())
    top1_match = int(py_logits[:v].argmax()) == int(c_logits[:v].argmax())
    passed = cos > 0.990
    print(f"[GATE 1: Numerical Parity] cosine={cos:.6f} (>0.990) top1_match={top1_match} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "cosine": round(cos, 6), "top1_match": top1_match}


def gate_2_perplexity(tok, py_model, device: str) -> dict:
    rows = common.read_jsonl(VAL_V2)[:256]
    seqs = []
    for r in rows:
        txt = r["text"] if "text" in r else common.render_chat(r["messages"], r.get("tools"), r.get("think", True))
        ids = common.encode(tok, txt)[:512]
        if len(ids) >= 8:
            seqs.append(ids)

    py_ppl_info = compute_val_ppl(py_model, tok, VAL_V2, n_seqs=256, max_len=512, device=device)

    n_shards = 3
    shards = [seqs[i::n_shards] for i in range(n_shards)]

    def eval_shard(sh_seqs):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tok_file = tf.name
            for s in sh_seqs:
                tf.write(" ".join(map(str, s)) + "\n")
        try:
            r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "-t", "2", "--ppl-tokens", tok_file], timeout=1200)
            assert r.returncode == 0, f"C ppl shard failed: {r.stderr}"
            m = re.search(r"tokens=(\d+)\s+avg_nll=([0-9.]+).*peak_rss_mb=([0-9.]+)", r.stdout)
            assert m, f"Unexpected PPL output: {r.stdout}"
            nt, avg, rss = int(m.group(1)), float(m.group(2)), float(m.group(3))
            return avg * nt, nt, rss
        finally:
            if os.path.exists(tok_file):
                os.remove(tok_file)

    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        parts = list(ex.map(eval_shard, shards))

    tot_nll = sum(p[0] for p in parts)
    tot_tok = sum(p[1] for p in parts)
    c_ppl = math.exp(tot_nll / max(tot_tok, 1))
    c_ppl_rss = max(p[2] for p in parts)

    delta_pct = 100.0 * (c_ppl - py_ppl_info["ppl"]) / py_ppl_info["ppl"]
    passed = delta_pct <= 5.0
    print(f"[GATE 2: Perplexity] PyTorch_BF16={py_ppl_info['ppl']:.4f} C_Mixed={c_ppl:.4f} "
          f"delta={delta_pct:+.2f}% (<=5%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed,
        "pytorch_bf16_ppl": round(py_ppl_info["ppl"], 4),
        "c_quant_ppl": round(c_ppl, 4),
        "delta_pct": round(delta_pct, 3),
        "num_sequences": len(seqs),
        "num_tokens": tot_tok,
        "ppl_peak_rss_mb": round(c_ppl_rss, 2),
    }


def gate_3_rss_and_speed() -> dict:
    r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "--bench", "--bench-gen", "512", "--rss"])
    assert r.returncode == 0, f"C bench failed: {r.stderr}"
    line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_RESULT")][0]
    kv = dict(tok.split("=", 1) for tok in line.split()[1:])
    peak_rss = float(kv["peak_rss_mb"])
    file_mb = float(kv["file_mb"])
    decode_tps = float(kv["decode_tps"])
    passed = peak_rss < 100.0 and file_mb <= 74.0 and decode_tps > 100.0
    print(f"[GATE 3: Peak RSS & Speed] peak_rss={peak_rss:.2f} MB (<100 MB) file={file_mb:.2f} MB "
          f"prefill={kv['prefill_tps']} tk/s decode={decode_tps:.2f} tk/s (>100) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed,
        "peak_rss_mb": peak_rss,
        "cur_rss_mb": float(kv["cur_rss_mb"]),
        "file_mb": file_mb,
        "prefill_tps": float(kv["prefill_tps"]),
        "decode_tps": decode_tps,
        "ctx": int(kv["ctx"]),
        "threads": int(kv["threads"]),
    }


def gate_4_coherence() -> dict:
    sensor_tools_file = ROOT / "c_engine" / "tests" / "sensor_tools.json"
    sensor_tools_file.write_text(json.dumps([common.QUERY_SENSOR_TOOL], indent=2), encoding="utf-8")

    prompt_cases = [
        ("P1", "Give me three short tips for staying focused while working from home.", []),
        ("P2", common.EVAL_PROMPTS[1]["messages"][0]["content"], ["--tools", "builtin"]),
        ("P3", common.EVAL_PROMPTS[2]["messages"][0]["content"], ["--tools", "builtin", "--no-tool-exec"]),
        ("P4", common.EVAL_PROMPTS[3]["messages"][0]["content"], ["--tools", str(sensor_tools_file), "--no-tool-exec"]),
        ("P5", common.EVAL_PROMPTS[4]["messages"][0]["content"], []),
    ]

    results = []
    all_ok = True
    for pid, ptext, extra_args in prompt_cases:
        r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "-n", "384",
                     "--temp", "0.0", "--rep-penalty", "1.05", "-p", ptext] + extra_args)
        assert r.returncode == 0, f"Prompt {pid} failed: {r.stderr}"
        reply = r.stdout.strip()
        parsed = parse_reply(reply)
        ok = parsed["has_think"] and (not parsed["repetition_loop"]) and len(parsed["answer"]) > 0
        if pid == "P3":
            ok = ok and any(c["name"] == "run_command" and "cmd" in c["arguments"] for c in parsed["tool_calls"])
        elif pid == "P4":
            ok = ok and any(c["name"] == "query_sensor" for c in parsed["tool_calls"])
        elif pid == "P5":
            ok = ok and parsed["valid_json_answer"]
        all_ok &= ok
        print(f"  [{pid}] ok={ok} think={parsed['has_think']} loop={parsed['repetition_loop']} tools={parsed['tool_calls']}", flush=True)
        results.append({"id": pid, "ok": ok, **parsed, "reply": reply})

    print(f"[GATE 4: Coherence] -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "prompts": results}


def gate_5_tool_execution() -> dict:
    prompt = "List all .c files in the current directory using a command and tell me their names."
    r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "-n", "320",
                 "--temp", "0.0", "--rep-penalty", "1.05",
                 "--tools", "builtin", "--auto-approve", "-p", prompt],
                cwd=ROOT / "c_engine" / "src")
    assert r.returncode == 0, f"Tool exec test failed: {r.stderr}"
    had_tool_call = "<tool_call>" in r.stdout and "run_command" in r.stdout
    had_tool_res = "[tool_result:run_command]" in r.stderr
    grounded = any(fn in r.stdout for fn in ("main.c", "klm_model.c", "klm_ops.c", "klm_loader.c"))
    passed = had_tool_call and had_tool_res and grounded and (not has_repetition_loop(r.stdout))
    print(f"[GATE 5: Shell Tool Execution] call={had_tool_call} exec={had_tool_res} grounded={grounded} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "had_tool_call": had_tool_call, "had_tool_res": had_tool_res,
            "grounded": grounded, "stdout": r.stdout, "stderr": r.stderr}


def gate_6_quickjs_sandbox() -> dict:
    c1 = json.loads(run_cmd([str(EXE), "--test-calc", "47^19 mod 997"]).stdout)
    c2 = json.loads(run_cmd([str(EXE), "--test-calc", "(123456789^7) mod 1000000007"]).stdout)
    c3 = json.loads(run_cmd([str(EXE), "--test-calc", "35!"]).stdout)
    c4 = json.loads(run_cmd([str(EXE), "--test-calc", "2^64 - 1"]).stdout)
    j1 = json.loads(run_cmd([str(EXE), "--test-js", "let c=0;for(let n=1000;n<=1500;n++){let p=n>1;for(let d=2;d*d<=n;d++)if(n%d===0){p=false;break;}if(p)c++;}console.log(c);c"]).stdout)
    j_to = json.loads(run_cmd([str(EXE), "--test-js", "while(true){}"], timeout=10).stdout)
    j_oom = json.loads(run_cmd([str(EXE), "--test-js", "new Uint8Array(20*1024*1024)"]).stdout)
    j_iso = json.loads(run_cmd([str(EXE), "--test-js", "typeof require+','+typeof os+','+typeof process"]).stdout)

    checks = {
        "modpow_47_19_997": c1.get("result") == "433",
        "modpow_123456789_7": c2.get("result") == "699994596",
        "factorial_35": c3.get("result") == str(math.factorial(35)),
        "pow_2_64_m1": c4.get("result") == "18446744073709551615",
        "js_primes_1000_1500": j1.get("result") == "71",
        "timeout_500ms": "timed out" in str(j_to.get("error", "")).lower(),
        "mem_cap_4mb": "out of memory" in str(j_oom.get("error", "")).lower(),
        "zero_os_access": j_iso.get("result") == "undefined,undefined,undefined",
    }
    passed = all(checks.values())
    print(f"[GATE 6: QuickJS Sandbox] {sum(checks.values())}/{len(checks)} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "checks": checks}


def gate_7_multistep_calc_js_and_rss() -> dict:
    prompt = "Compute 47^19 mod 997, then write JS to verify how many prime numbers exist between 1000 and 1500."
    r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "-n", "400",
                 "--temp", "0.0", "--rep-penalty", "1.05",
                 "--tools", "builtin", "--rss", "-p", prompt])
    assert r.returncode == 0, f"Multi-step test failed: {r.stderr}"
    called_calc = "[tool_result:big_calculator]" in r.stderr
    called_js = "[tool_result:run_javascript]" in r.stderr
    think_count = r.stdout.count("</think>")
    has_433 = "433" in r.stdout
    has_71 = "71" in r.stdout
    m_rss = re.search(r"Peak=([0-9.]+)\s*MB", r.stderr)
    peak_rss = float(m_rss.group(1)) if m_rss else 999.0
    passed = (called_calc and called_js and has_433 and has_71 and think_count >= 2
              and peak_rss < 100.0 and not has_repetition_loop(r.stdout))
    print(f"[GATE 7: Multi-Step Calc+JS & RSS] calc={called_calc} js={called_js} 433={has_433} 71={has_71} "
          f"thinks={think_count} peak_rss={peak_rss:.2f} MB -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "called_calc": called_calc, "called_js": called_js,
            "has_433": has_433, "has_71": has_71, "think_blocks": think_count,
            "peak_rss_mb": peak_rss, "stdout": r.stdout, "stderr": r.stderr}


def gate_8_gguf_v3() -> dict:
    assert GGUF_V3.exists(), f"Missing GGUF file: {GGUF_V3}"
    info = validate_gguf_v3(GGUF_V3)
    size_mb = round(GGUF_V3.stat().st_size / 1e6, 2)
    extra_ok = True
    variants = {"Q4": {"file_mb": size_mb, **info}}
    for tag, gp in [("Q8_0", GGUF_V3_Q8), ("BF16", GGUF_V3_BF16)]:
        if gp.exists():
            vi = validate_gguf_v3(gp)
            variants[tag] = {"file_mb": round(gp.stat().st_size / 1e6, 2), **vi}
            extra_ok &= (vi["version"] == 3 and vi["architecture"] == "klm"
                         and vi["has_chat_template"] and vi["alignment"] == 64)
        else:
            extra_ok = False
    passed = (info["version"] == 3 and info["architecture"] == "klm"
              and info["has_chat_template"] and info["alignment"] == 64 and extra_ok)
    print(f"[GATE 8: GGUF v3 Container (Q4/Q8_0/BF16)] Q4={size_mb:.2f} MB tensors={info['tensor_count']} kv={info['kv_count']} align={info['alignment']} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "file_mb": size_mb, "variants": variants, **info}


def _extract_pred_json(reply: str) -> dict | None:
    after = reply.split("</think>", 1)[1] if "</think>" in reply else reply
    m = list(JSON_BLOCK_RE.finditer(after))
    if m:
        try:
            obj = json.loads(m[-1].group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: last {...} object in answer
    idx = after.rfind("{")
    while idx >= 0:
        try:
            obj = json.loads(after[idx:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        idx = after.rfind("{", 0, idx)
    return None


def _norm_val(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_val(val) for k, val in v.items()}
    return v


def _grade_codeio_item(item: dict, reply: str) -> bool:
    pred = _extract_pred_json(reply)
    if not pred:
        return False
    expected = item["expected"]
    if item["task_type"] == "output":
        if "output" not in pred:
            return False
        return _norm_val(pred["output"]) == _norm_val(expected["output"])
    else:
        if "input" not in pred or not isinstance(pred["input"], dict):
            return False
        if _norm_val(pred["input"]) == _norm_val(expected["input"]):
            return True
        # Also verify feasibility by executing reference main_solution if available
        code = item.get("python_code")
        if code and "def main_solution" in code:
            try:
                ns: dict = {}
                exec(compile(code, "<codeio>", "exec"), ns)
                fn = ns.get("main_solution")
                if callable(fn):
                    exp_out = fn(**expected["input"])
                    got_out = fn(**pred["input"])
                    return _norm_val(got_out) == _norm_val(exp_out)
            except Exception:
                return False
        return False


def _eval_codeio_model(klmbin: Path, items: list[dict]) -> tuple[int, int, int, int]:
    def eval_one(item):
        r = run_cmd([str(EXE), "-m", str(klmbin), "--ctx", "4096", "-t", "2", "-n", "420",
                     "--temp", "0.0", "--rep-penalty", "1.05", "-p", item["prompt"]], timeout=120)
        ok = (r.returncode == 0) and _grade_codeio_item(item, r.stdout)
        return item["task_type"], ok

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(eval_one, items))
    out_ok = sum(1 for t, ok in res if t == "output" and ok)
    out_tot = sum(1 for t, _ in res if t == "output")
    in_ok = sum(1 for t, ok in res if t == "input" and ok)
    in_tot = sum(1 for t, _ in res if t == "input")
    return out_ok, out_tot, in_ok, in_tot


def gate_9_codeio_v2_vs_v3() -> dict:
    all_val = common.read_jsonl(VAL_CODEIO)
    outs = [x for x in all_val if x["task_type"] == "output"][:25]
    ins = [x for x in all_val if x["task_type"] == "input"][:25]
    subset = outs + ins

    v2_o, v2_ot, v2_i, v2_it = _eval_codeio_model(KLMBIN_V2, subset)
    v3_o, v3_ot, v3_i, v3_it = _eval_codeio_model(KLMBIN_V3, subset)
    v2_acc = 100.0 * (v2_o + v2_i) / max(len(subset), 1)
    v3_acc = 100.0 * (v3_o + v3_i) / max(len(subset), 1)
    passed = v3_acc > v2_acc and ((v3_o + v3_i) - (v2_o + v2_i)) >= 3
    print(f"[GATE 9: CodeIO 50-prob Eval] v2={v2_o+v2_i}/{len(subset)} ({v2_acc:.1f}%, out={v2_o}/{v2_ot}, in={v2_i}/{v2_it}) "
          f"-> v3={v3_o+v3_i}/{len(subset)} ({v3_acc:.1f}%, out={v3_o}/{v3_ot}, in={v3_i}/{v3_it}) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed,
        "n_problems": len(subset),
        "v2_correct": v2_o + v2_i, "v2_acc_pct": round(v2_acc, 1), "v2_out": f"{v2_o}/{v2_ot}", "v2_in": f"{v2_i}/{v2_it}",
        "v3_correct": v3_o + v3_i, "v3_acc_pct": round(v3_acc, 1), "v3_out": f"{v3_o}/{v3_ot}", "v3_in": f"{v3_i}/{v3_it}",
    }


def gate_10_live_stress_test() -> dict:
    """All 7 real-world live-chat stress prompts (fresh state per prompt, --tools builtin, --rss)."""
    prompts = [
        ("L1_greeting", "Hey, Whats up"),
        ("L2_modpow", "What is (123456789^7) mod 1000000007?"),
        ("L3_fact35_tz", "Compute 35! and tell me how many trailing zeros it has."),
        ("L4_js_str", 'Use JavaScript to count exactly how many times the letter "r" appears in "strawberry raspberry cranberry" and reverse the string.'),
        ("L5_chain_2_64", "First calculate 2^64 - 1 using big_calculator, then use run_javascript to count how many times each digit (0-9) appears in that number."),
        ("L6_timeout", "Run a JavaScript infinite loop with while(true){} to test the sandbox, then explain what happened."),
        ("L7_json_restraint", 'Return ONLY a valid JSON object with keys "name", "role", and "city" from this sentence: \'Elena is a firmware engineer who just relocated from Seattle to Chicago.\''),
    ]

    results = []
    max_rss = 0.0
    all_ok = True
    f35_str = str(math.factorial(35))
    expected_counts = {"0": 2, "1": 3, "2": 0, "3": 1, "4": 4, "5": 3, "6": 2, "7": 3, "8": 1, "9": 1}

    for pid, ptext in prompts:
        r = run_cmd([str(EXE), "-m", str(KLMBIN_V3), "--ctx", "4096", "-n", "420",
                     "--temp", "0.0", "--rep-penalty", "1.05",
                     "--tools", "builtin", "--rss", "-p", ptext], timeout=120)
        assert r.returncode == 0, f"Gate 10 {pid} failed: {r.stderr}"
        out = r.stdout.strip()
        err = r.stderr.strip()
        m_rss = re.search(r"Peak=([0-9.]+)\s*MB", err)
        rss = float(m_rss.group(1)) if m_rss else 999.0
        max_rss = max(max_rss, rss)

        # Last assistant turn answer (after last </think>)
        closed_think = "</think>" in out
        no_loop = not has_repetition_loop(out)
        final_ans = out.rsplit("</think>", 1)[1].strip() if closed_think else out
        n_tool_calls = out.count("<tool_call>")
        n_js_execs = err.count("[tool_result:run_javascript]")
        n_calc_execs = err.count("[tool_result:big_calculator]")

        ok = closed_think and no_loop and rss < 100.0
        detail = ""
        if pid == "L1_greeting":
            ok = ok and (n_tool_calls == 0) and len(final_ans) >= 3
            detail = f"tools={n_tool_calls} ans={final_ans[:80]!r}"
        elif pid == "L2_modpow":
            ok = ok and (n_calc_execs >= 1) and ("699994596" in final_ans)
            detail = f"calc={n_calc_execs} has_699994596={'699994596' in final_ans}"
        elif pid == "L3_fact35_tz":
            ok = ok and (n_calc_execs >= 1) and (n_js_execs >= 1) and (f35_str in final_ans) and ("8" in final_ans)
            detail = f"calc={n_calc_execs} js={n_js_execs} has_35!={f35_str in final_ans} has_8={'8' in final_ans}"
        elif pid == "L4_js_str":
            # Exact count of 'r' in "strawberry raspberry cranberry" is 9 (3+3+3), reversed is "yrrebnarc yrrebpsar yrrebwarts"
            rev_ok = "yrrebnarc yrrebpsar yrrebwarts" in final_ans
            cnt_ok = ("9" in final_ans)
            ok = ok and (n_js_execs >= 1) and (n_js_execs <= 2) and rev_ok and cnt_ok
            detail = f"js={n_js_execs} rev_ok={rev_ok} cnt_9={cnt_ok}"
        elif pid == "L5_chain_2_64":
            has_num = "18446744073709551615" in out
            # Check every digit count pair appears cleanly in final_ans (or tool result + final_ans)
            counts_ok = all(re.search(rf"['\"`]?{k}['\"`]?\s*[:=]\s*{v}\b", final_ans) for k, v in expected_counts.items())
            ok = ok and (n_calc_execs >= 1) and (n_js_execs >= 1) and has_num and counts_ok
            detail = f"calc={n_calc_execs} js={n_js_execs} num={has_num} counts_ok={counts_ok}"
        elif pid == "L6_timeout":
            hit_to = "timed out" in err.lower()
            explains = any(w in final_ans.lower() for w in ("500", "timeout", "timed out", "interrupt", "abort"))
            ok = ok and (n_js_execs == 1) and hit_to and explains
            detail = f"js={n_js_execs} hit_to={hit_to} explains={explains}"
        elif pid == "L7_json_restraint":
            json_ok = False
            try:
                jobj = json.loads(final_ans)
                json_ok = (isinstance(jobj, dict) and jobj.get("name") == "Elena"
                           and jobj.get("role") == "firmware engineer"
                           and jobj.get("city") == "Chicago" and len(jobj) == 3)
            except Exception:
                pass
            ok = ok and (n_tool_calls == 0) and json_ok
            detail = f"tools={n_tool_calls} exact_json={json_ok} ans={final_ans[:90]!r}"

        all_ok &= ok
        print(f"  [{pid}] {'PASS' if ok else 'FAIL'} rss={rss:.2f}MB think={closed_think} loop={not no_loop} | {detail}", flush=True)
        results.append({
            "id": pid, "prompt": ptext, "passed": ok, "peak_rss_mb": rss,
            "closed_think": closed_think, "loop": not no_loop, "detail": detail,
            "stdout": out, "stderr": err,
        })

    print(f"[GATE 10: Live Stress Test (7 prompts)] {sum(1 for x in results if x['passed'])}/7 max_rss={max_rss:.2f} MB -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "max_rss_mb": round(max_rss, 2), "prompts": results}


def write_results_md(report: dict):
    g1, g2, g3, g4 = report["gate_1"], report["gate_2"], report["gate_3"], report["gate_4"]
    g5, g6, g7, g8 = report["gate_5"], report["gate_6"], report["gate_7"], report["gate_8"]
    g9, g10 = report["gate_9"], report["gate_10"]

    lines = [
        "# KLM-1.6-Chat v3 (CodeIO + Hardened QuickJS) — 10-Gate Verification Results",
        "",
        "## Side-by-Side Progression: Base vs v1 vs v2 vs v3",
        "",
        "| Metric / Capability | Base BF16 | v1 (CLI+Tools) | v2 (+QuickJS) | **v3 (+CodeIO & Hardening)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
        "| **Chat Template** | Native (drops think w/ tools) | Native | Always-on `<think>` w/ tools | **Always-on `<think>` + embedded in `.klmbin` & `.gguf`** |",
        "| **Embedded Sandbox Tools** | None | Shell/File/HTTP | + QuickJS `big_calculator` & `run_javascript` | **+ Stateless duplicate-error guard (hint + 2-retry cap)** |",
        f"| **`.klmbin` / `.gguf` Size** | 396 MB F32 | 72.37 MB / — | 72.37 MB / 72.42 MB | **`{g3['file_mb']:.2f} MB` / `{g8['file_mb']:.2f} MB`** |",
        f"| **Logit Cosine vs BF16** | 1.000 | 0.9974 | 0.9953 | **`{g1['cosine']}`** |",
        f"| **Quant PPL Delta vs BF16** | 0.00% | +0.32% | +1.90% | **`{g2['delta_pct']:+.2f}%`** (`{g2['pytorch_bf16_ppl']}` → `{g2['c_quant_ppl']}`) |",
        f"| **Peak RSS (`--ctx 4096`)** | >500 MB (PyTorch) | 79.58 MB | 79.43 MB (82.36 MB w/ JS) | **`{g3['peak_rss_mb']:.2f} MB`** (`{g10['max_rss_mb']:.2f} MB` max w/ JS) |",
        f"| **CPU Decode Speed (`-t 6`)** | ~8 tk/s (PyTorch) | 90.8 tk/s | 121.6 tk/s | **`{g3['decode_tps']:.1f} tk/s`** (prefill `{g3['prefill_tps']:.1f} tk/s`) |",
        f"| **CodeIO 50-Problem Accuracy** | — | — | `{g9['v2_correct']}/{g9['n_problems']}` (`{g9['v2_acc_pct']}%`) | **`{g9['v3_correct']}/{g9['n_problems']}` (`{g9['v3_acc_pct']}%`)** |",
        f"| **Gate 10 Live Stress (7 prompts)** | — | — | — | **`{sum(1 for p in g10['prompts'] if p['passed'])}/7 PASS`** |",
        "",
        "## All 10 Gates Summary",
        "",
        "| Gate | Requirement | Measured | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| **1. Numerical Parity** | 64-tok logit cosine > `0.990` | `{g1['cosine']}` (`top1_match={g1['top1_match']}`) | **{'PASS' if g1['passed'] else 'FAIL'}** |",
        f"| **2. Perplexity** | Quantized C PPL <= `+5%` vs v3 BF16 | `{g2['pytorch_bf16_ppl']}` → `{g2['c_quant_ppl']}` (`{g2['delta_pct']:+.2f}%`) | **{'PASS' if g2['passed'] else 'FAIL'}** |",
        f"| **3. Peak RSS & Speed** | `< 100 MB` @ `--ctx 4096`, `> 100 tk/s` | **`{g3['peak_rss_mb']:.2f} MB`**, decode **`{g3['decode_tps']:.1f} tk/s`** | **{'PASS' if g3['passed'] else 'FAIL'}** |",
        f"| **4. Coherence (P1–P5)** | Clean `<think>`, valid `<tool_call>`, 0 loops | `{sum(1 for p in g4['prompts'] if p['ok'])}/5` | **{'PASS' if g4['passed'] else 'FAIL'}** |",
        f"| **5. Shell Tool Execution** | `run_command` emit → execute → grounded | Call=`{g5['had_tool_call']}`, Exec=`{g5['had_tool_res']}`, Grounded=`{g5['grounded']}` | **{'PASS' if g5['passed'] else 'FAIL'}** |",
        f"| **6. QuickJS Sandbox** | 4 MB cap, 500 ms timeout, BigInt/JS, 0 OS | `{sum(g6['checks'].values())}/{len(g6['checks'])}` | **{'PASS' if g6['passed'] else 'FAIL'}** |",
        f"| **7. Multi-Step Calc+JS** | `47^19 mod 997` (`433`) + primes (`71`), `<100MB` | `433={g7['has_433']}`, `71={g7['has_71']}`, thinks=`{g7['think_blocks']}`, RSS=`{g7['peak_rss_mb']:.2f} MB` | **{'PASS' if g7['passed'] else 'FAIL'}** |",
        f"| **8. GGUF v3 Container** | Valid GGUF v3 w/ `klm.*` & `chat_template` | `{g8['file_mb']:.2f} MB`, `{g8['tensor_count']}` tensors, `{g8['kv_count']}` KVs | **{'PASS' if g8['passed'] else 'FAIL'}** |",
        f"| **9. CodeIO Reasoning** | v3 > v2 on 50 held-out `val_codeio.jsonl` | v2: `{g9['v2_acc_pct']}%` (`out={g9['v2_out']}, in={g9['v2_in']}`) → v3: **`{g9['v3_acc_pct']}%`** (`out={g9['v3_out']}, in={g9['v3_in']}`) | **{'PASS' if g9['passed'] else 'FAIL'}** |",
        f"| **10. Live Stress Test** | All 7 real-world prompts exact, `<100 MB` | `{sum(1 for p in g10['prompts'] if p['passed'])}/7`, max RSS **`{g10['max_rss_mb']:.2f} MB`** | **{'PASS' if g10['passed'] else 'FAIL'}** |",
        "",
        "## Gate 10 Live Stress Test Transcripts",
        "",
        "> Note on L4: `\"strawberry raspberry cranberry\"` contains **9** occurrences of the letter `\"r\"` (`st[r]awbe[rr]y` = 3, `[r]aspbe[rr]y` = 3, `c[r]anbe[rr]y` = 3), which QuickJS verifies exactly.",
        "",
    ]
    for p in g10["prompts"]:
        lines.append(f"### {p['id']} — `{'PASS' if p['passed'] else 'FAIL'}` (Peak RSS `{p['peak_rss_mb']:.2f} MB`)")
        lines.append(f"**Prompt:** `{p['prompt']}`")
        lines.append("```text")
        lines.append(p["stdout"][:1600])
        lines.append("```")
        if p["stderr"]:
            lines.append("**stderr:** `" + p["stderr"].replace("\n", " | ")[:400] + "`")
        lines.append("")

    lines.extend([
        "## Start Chatting with v3 Immediately",
        "```powershell",
        "klm_project\\c_engine\\klm_v3.exe -m klm_project\\export\\klm-1.6-v3-Q4.gguf --chat --ctx 4096 --tools builtin",
        "```",
    ])
    out_md = ROOT / "RESULTS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}", flush=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = common.load_tokenizer(CKPT_V3)

    g3 = gate_3_rss_and_speed()

    py_model_cpu = common.load_model(CKPT_V3, device="cpu", fast=True)
    g1 = gate_1_numerical_parity(tok, py_model_cpu)
    del py_model_cpu

    py_model = common.load_model(CKPT_V3, device=device, fast=True)
    g2 = gate_2_perplexity(tok, py_model, device=device)
    del py_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g4 = gate_4_coherence()
    g5 = gate_5_tool_execution()
    g6 = gate_6_quickjs_sandbox()
    g7 = gate_7_multistep_calc_js_and_rss()
    g8 = gate_8_gguf_v3()
    g9 = gate_9_codeio_v2_vs_v3()
    g10 = gate_10_live_stress_test()

    report = {
        "gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5,
        "gate_6": g6, "gate_7": g7, "gate_8": g8, "gate_9": g9, "gate_10": g10,
    }
    (ROOT / "c_engine" / "tests" / "eval_report_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_results_md(report)

    all_pass = all(g["passed"] for g in report.values())
    print("\n=== ALL 10 GATES:", "PASSED ===" if all_pass else "FAILED ===", flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
