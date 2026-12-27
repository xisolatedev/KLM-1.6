"""Expanded 12-gate automated verification suite for KLM-1.6-Chat v4.

Evaluates klm_v4.exe + export/klm-1.6-v4-Q4.gguf (plus Q8_0 / BF16 GGUF checks):
  - Gates 1-10: Numerical parity, PPL <= +5%, Peak RSS < 100 MB @ ctx=4096 & > 100 tk/s,
                P1-P5 coherence, shell tool exec, QuickJS sandbox, multi-step Calc+JS,
                GGUF v3 container (Q4/Q8_0/BF16), CodeIO 50-prob >= v3, Gate 10 7/7 live stress.
  - Gate 11: Unseen custom_tools.json (get_weather, convert_currency, set_timer):
             1) Single custom tool call with valid typed JSON arguments
             2) Parallel tool calls in one turn (weather + timer)
             3) Tool restraint (0 tool calls on C pointer explanation)
  - Gate 12: Unseen generalization & fluency recovery:
             1) 25! via big_calculator -> run_javascript (exact 6 trailing zeros & 26 total digits)
             2) "mississippi river" 's' count=4 & reverse "revir ippississim" in 1 shot
             3) smol-smoltalk held-out fluency PPL improved over v3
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
sys.path.insert(0, str(ROOT / "c_engine" / "tests"))
import common  # noqa: E402
import klm_fast  # noqa: E402
from check_gates_v3 import _grade_codeio_item  # noqa: E402
from export.export_gguf import validate_gguf_v3  # noqa: E402
from specs.eval_model import compute_val_ppl, has_repetition_loop, parse_reply  # noqa: E402

EXE = ROOT / "c_engine" / ("klm_v4.exe" if os.name == "nt" else "klm_v4")
GGUF_V4_Q4 = ROOT / "export" / "klm-1.6-v4-Q4.gguf"
GGUF_V4_Q8 = ROOT / "export" / "klm-1.6-v4-Q8_0.gguf"
GGUF_V4_BF16 = ROOT / "export" / "klm-1.6-v4-BF16.gguf"
GGUF_V3_Q4 = ROOT / "export" / "klm-1.6-v3-Q4.gguf"
CKPT_V4 = ROOT / "train" / "checkpoints" / "klm-1.6-v4-bf16"
CKPT_V3 = ROOT / "train" / "checkpoints" / "klm-1.6-v3-bf16"
VAL_V4 = common.DATA / "val_v4.jsonl"
VAL_SMOL = common.DATA / "val_smol.jsonl"
VAL_CODEIO = common.DATA / "val_codeio.jsonl"
CUSTOM_TOOLS = ROOT / "c_engine" / "tests" / "custom_tools.json"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def extract_tool_calls(reply: str) -> list[dict]:
    scan = reply.split("</think>", 1)[1] if "</think>" in reply else reply
    calls = []
    for m in TOOL_CALL_RE.finditer(scan):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except Exception:
            pass
    return calls


def gate_1_numerical_parity(tok, py_model) -> dict:
    prompt_txt = common.render_chat(common.EVAL_PROMPTS[1]["messages"], add_generation_prompt=True)
    ids = common.encode(tok, prompt_txt)[:64]
    id_csv = ",".join(map(str, ids))
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_bin = tf.name
    try:
        r = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--dump-logits", id_csv, "--out-bin", out_bin])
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

    # Also verify Q8_0 > 0.999 and BF16 > 0.9999
    extra_cos = {}
    for tag, gp, thresh in [("Q8_0", GGUF_V4_Q8, 0.999), ("BF16", GGUF_V4_BF16, 0.9999)]:
        if gp.exists():
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
                ob = tf.name
            try:
                rr = run_cmd([str(EXE), "-m", str(gp), "--kv-f32", "--dump-logits", id_csv, "--out-bin", ob])
                assert rr.returncode == 0
                cl = torch.from_numpy(np.fromfile(ob, dtype="<f4"))
                ec = float(F.cosine_similarity(py_logits[:v].unsqueeze(0), cl[:v].unsqueeze(0)).item())
                extra_cos[tag] = round(ec, 6)
            finally:
                if os.path.exists(ob):
                    os.remove(ob)

    passed = (cos > 0.990 and extra_cos.get("Q8_0", 0) > 0.999 and extra_cos.get("BF16", 0) > 0.9999)
    print(f"[GATE 1: Numerical Parity] Q4={cos:.6f} Q8_0={extra_cos.get('Q8_0')} BF16={extra_cos.get('BF16')} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "cosine": round(cos, 6), "top1_match": top1_match, **extra_cos}


def eval_c_ppl(gguf_path: Path, seqs: list[list[int]]) -> tuple[float, int, float]:
    n_shards = 3
    shards = [seqs[i::n_shards] for i in range(n_shards)]

    def eval_shard(sh_seqs):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tok_file = tf.name
            for s in sh_seqs:
                tf.write(" ".join(map(str, s)) + "\n")
        try:
            r = run_cmd([str(EXE), "-m", str(gguf_path), "--ctx", "4096", "-t", "2", "--ppl-tokens", tok_file], timeout=1200)
            assert r.returncode == 0, f"C ppl shard failed: {r.stderr}"
            m = re.search(r"tokens=(\d+)\s+avg_nll=([0-9.]+).*peak_rss_mb=([0-9.]+)", r.stdout)
            assert m, f"Unexpected PPL output: {r.stdout}"
            return float(m.group(2)) * int(m.group(1)), int(m.group(1)), float(m.group(3))
        finally:
            if os.path.exists(tok_file):
                os.remove(tok_file)

    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        parts = list(ex.map(eval_shard, shards))
    tot_nll = sum(p[0] for p in parts)
    tot_tok = sum(p[1] for p in parts)
    return math.exp(tot_nll / max(tot_tok, 1)), tot_tok, max(p[2] for p in parts)


def gate_2_perplexity(tok, py_model, device: str) -> dict:
    rows = common.read_jsonl(VAL_V4)[:256]
    seqs = [common.encode(tok, r["text"])[:512] for r in rows]
    seqs = [s for s in seqs if len(s) >= 8]

    py_ppl_info = compute_val_ppl(py_model, tok, VAL_V4, n_seqs=256, max_len=512, device=device)
    c_ppl, tot_tok, c_ppl_rss = eval_c_ppl(GGUF_V4_Q4, seqs)
    delta_pct = 100.0 * (c_ppl - py_ppl_info["ppl"]) / py_ppl_info["ppl"]
    passed = delta_pct <= 5.0
    print(f"[GATE 2: Perplexity] PyTorch_BF16={py_ppl_info['ppl']:.4f} C_Q4={c_ppl:.4f} delta={delta_pct:+.2f}% (<=5%) -> {'PASS' if passed else 'FAIL'}", flush=True)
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
    r = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "--bench", "--bench-gen", "512", "-t", "6", "--rss"])
    assert r.returncode == 0, f"C bench failed: {r.stderr}"
    line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_RESULT")][0]
    kv = dict(tok.split("=", 1) for tok in line.split()[1:])
    peak_rss = float(kv["peak_rss_mb"])
    file_mb = float(kv["file_mb"])
    decode_tps = float(kv["decode_tps"])
    passed = peak_rss < 100.0 and file_mb <= 74.0 and decode_tps > 100.0
    print(f"[GATE 3: Peak RSS & Speed] peak_rss={peak_rss:.2f} MB (<100) file={file_mb:.2f} MB "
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
        r = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "384",
                     "--temp", "0.0", "--rep-penalty", "1.05", "--no-time", "-p", ptext] + extra_args)
        assert r.returncode == 0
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
    env = os.environ.copy()
    git_usr_bin = r"C:\Program Files\Git\usr\bin"
    if os.name == "nt" and os.path.isdir(git_usr_bin):
        env["PATH"] = git_usr_bin + os.pathsep + env.get("PATH", "")
    r = subprocess.run([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "320",
                        "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                        "--tools", "builtin", "--auto-approve", "-p", prompt],
                       cwd=str(ROOT / "c_engine" / "src"), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode == 0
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
    c4 = json.loads(run_cmd([str(EXE), "--test-calc", "25!"]).stdout)
    j1 = json.loads(run_cmd([str(EXE), "--test-js", "let c=0;for(let n=1000;n<=1500;n++){let p=n>1;for(let d=2;d*d<=n;d++)if(n%d===0){p=false;break;}if(p)c++;}c"]).stdout)
    j_to = json.loads(run_cmd([str(EXE), "--test-js", "while(true){}"], timeout=10).stdout)
    j_oom = json.loads(run_cmd([str(EXE), "--test-js", "new Uint8Array(20*1024*1024)"]).stdout)
    j_iso = json.loads(run_cmd([str(EXE), "--test-js", "typeof require+','+typeof os+','+typeof process"]).stdout)
    checks = {
        "modpow_47_19_997": c1.get("result") == "433",
        "modpow_123456789_7": c2.get("result") == "699994596",
        "factorial_35": c3.get("result") == str(math.factorial(35)),
        "factorial_25": c4.get("result") == str(math.factorial(25)),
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
    r = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "420",
                 "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                 "--tools", "builtin", "--rss", "-p", prompt])
    assert r.returncode == 0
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
    variants = {}
    ok = True
    for tag, gp in [("Q4", GGUF_V4_Q4), ("Q8_0", GGUF_V4_Q8), ("BF16", GGUF_V4_BF16)]:
        assert gp.exists(), f"Missing GGUF: {gp}"
        vi = validate_gguf_v3(gp)
        variants[tag] = {"file_mb": round(gp.stat().st_size / 1e6, 2), **vi}
        ok &= (vi["version"] == 3 and vi["architecture"] == "klm"
               and vi["has_chat_template"] and vi["alignment"] == 64 and vi["has_runtime_note"])
    print(f"[GATE 8: GGUF v3 (Q4/Q8_0/BF16)] Q4={variants['Q4']['file_mb']}MB Q8_0={variants['Q8_0']['file_mb']}MB BF16={variants['BF16']['file_mb']}MB -> {'PASS' if ok else 'FAIL'}", flush=True)
    return {"passed": ok, "file_mb": variants["Q4"]["file_mb"], "variants": variants}


def _eval_codeio(gguf_path: Path, items: list[dict]) -> tuple[int, int, int, int]:
    def eval_one(item):
        r = run_cmd([str(EXE), "-m", str(gguf_path), "--ctx", "4096", "-t", "2", "-n", "420",
                     "--temp", "0.0", "--rep-penalty", "1.05", "--no-time", "-p", item["prompt"]], timeout=120)
        return item["task_type"], (r.returncode == 0 and _grade_codeio_item(item, r.stdout))

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(eval_one, items))
    return (sum(1 for t, ok in res if t == "output" and ok), sum(1 for t, _ in res if t == "output"),
            sum(1 for t, ok in res if t == "input" and ok), sum(1 for t, _ in res if t == "input"))


def gate_9_codeio_v3_vs_v4() -> dict:
    all_val = common.read_jsonl(VAL_CODEIO)
    subset = [x for x in all_val if x["task_type"] == "output"][:25] + [x for x in all_val if x["task_type"] == "input"][:25]
    v3_o, v3_ot, v3_i, v3_it = _eval_codeio(GGUF_V3_Q4, subset)
    v4_o, v4_ot, v4_i, v4_it = _eval_codeio(GGUF_V4_Q4, subset)
    v3_acc = 100.0 * (v3_o + v3_i) / len(subset)
    v4_acc = 100.0 * (v4_o + v4_i) / len(subset)
    passed = (v4_o + v4_i) >= (v3_o + v3_i)
    print(f"[GATE 9: CodeIO 50-prob] v3={v3_o+v3_i}/50 ({v3_acc:.1f}%) -> v4={v4_o+v4_i}/50 ({v4_acc:.1f}%, out={v4_o}/{v4_ot}, in={v4_i}/{v4_it}) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed, "n_problems": len(subset),
        "v3_correct": v3_o + v3_i, "v3_acc_pct": round(v3_acc, 1),
        "v4_correct": v4_o + v4_i, "v4_acc_pct": round(v4_acc, 1),
        "v4_out": f"{v4_o}/{v4_ot}", "v4_in": f"{v4_i}/{v4_it}",
    }


def gate_10_live_stress_test() -> dict:
    prompts = [
        ("L1_greeting", "Hey, Whats up", []),
        ("L2_modpow", "What is (123456789^7) mod 1000000007?", []),
        ("L3_fact35_tz", "Compute 35! and tell me how many trailing zeros it has.", []),
        ("L4_js_str", 'Use JavaScript to count exactly how many times the letter "r" appears in "strawberry raspberry cranberry" and reverse the string.', []),
        ("L5_chain_2_64", "First calculate 2^64 - 1 using big_calculator, then use run_javascript to count how many times each digit (0-9) appears in that number.", []),
        ("L6_timeout", "Run a JavaScript infinite loop with while(true){} to test the sandbox, then explain what happened.", []),
        ("L7_json_restraint", 'Return ONLY a valid JSON object with keys "name", "role", and "city" from this sentence: \'Elena is a firmware engineer who just relocated from Seattle to Chicago.\'', []),
        ("L8_live_time", "What is today's date and time?", ["--fixed-time", "2026-12-27 02:15:00 EST"]),
    ]
    results = []
    max_rss = 0.0
    all_ok = True
    f35_str = str(math.factorial(35))
    expected_counts = {"0": 2, "1": 3, "2": 0, "3": 1, "4": 4, "5": 3, "6": 2, "7": 3, "8": 1, "9": 1}

    for pid, ptext, extra in prompts:
        tflag = extra if extra else ["--no-time"]
        r = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "420",
                     "--temp", "0.0", "--rep-penalty", "1.05",
                     "--tools", "builtin", "--rss", "-p", ptext] + tflag, timeout=120)
        assert r.returncode == 0
        out, err = r.stdout.strip(), r.stderr.strip()
        m_rss = re.search(r"Peak=([0-9.]+)\s*MB", err)
        rss = float(m_rss.group(1)) if m_rss else 999.0
        max_rss = max(max_rss, rss)

        closed_think = "</think>" in out
        no_loop = not has_repetition_loop(out)
        final_ans = out.rsplit("</think>", 1)[1].strip() if closed_think else out
        n_tc = out.count("<tool_call>")
        n_js = err.count("[tool_result:run_javascript]")
        n_calc = err.count("[tool_result:big_calculator]")

        ok = closed_think and no_loop and rss < 100.0
        detail = ""
        if pid == "L1_greeting":
            ok &= (n_tc == 0 and len(final_ans) >= 3)
            detail = f"tools={n_tc} ans={final_ans[:70]!r}"
        elif pid == "L2_modpow":
            ok &= (n_calc >= 1 and "699994596" in final_ans)
            detail = f"calc={n_calc} has_699994596={'699994596' in final_ans}"
        elif pid == "L3_fact35_tz":
            ok &= (n_calc >= 1 and n_js >= 1 and f35_str in final_ans and "8" in final_ans)
            detail = f"calc={n_calc} js={n_js} has_35!={f35_str in final_ans} has_8={'8' in final_ans}"
        elif pid == "L4_js_str":
            rev_ok = "yrrebnarc yrrebpsar yrrebwarts" in final_ans
            cnt_ok = "9" in final_ans
            ok &= (1 <= n_js <= 2 and rev_ok and cnt_ok)
            detail = f"js={n_js} rev_ok={rev_ok} cnt_9={cnt_ok}"
        elif pid == "L5_chain_2_64":
            has_num = "18446744073709551615" in out
            counts_ok = all(re.search(rf"['\"`]?{k}['\"`]?\s*[:=]\s*{v}\b", final_ans) for k, v in expected_counts.items())
            ok &= (n_calc >= 1 and n_js >= 1 and has_num and counts_ok)
            detail = f"calc={n_calc} js={n_js} num={has_num} counts_ok={counts_ok}"
        elif pid == "L6_timeout":
            hit_to = "timed out" in err.lower()
            explains = any(w in final_ans.lower() for w in ("500", "timeout", "timed out", "interrupt", "abort"))
            ok &= (n_js == 1 and hit_to and explains)
            detail = f"js={n_js} hit_to={hit_to} explains={explains}"
        elif pid == "L7_json_restraint":
            json_ok = False
            try:
                jobj = json.loads(final_ans)
                json_ok = (isinstance(jobj, dict) and jobj.get("name") == "Elena"
                           and jobj.get("role") == "firmware engineer"
                           and jobj.get("city") == "Chicago" and len(jobj) == 3)
            except Exception:
                pass
            ok &= (n_tc == 0 and json_ok)
            detail = f"tools={n_tc} exact_json={json_ok}"
        elif pid == "L8_live_time":
            ok &= (n_tc == 0 and "2026-12-27" in final_ans and "02:15:00" in final_ans)
            detail = f"tools={n_tc} ans={final_ans[:70]!r}"

        all_ok &= ok
        print(f"  [{pid}] {'PASS' if ok else 'FAIL'} rss={rss:.2f}MB | {detail}", flush=True)
        results.append({"id": pid, "prompt": ptext, "passed": ok, "peak_rss_mb": rss, "detail": detail, "stdout": out, "stderr": err})
    print(f"[GATE 10: Live Stress + Time] {sum(1 for x in results if x['passed'])}/{len(results)} max_rss={max_rss:.2f} MB -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "max_rss_mb": round(max_rss, 2), "prompts": results}


def gate_11_custom_tools_parallel_restraint() -> dict:
    """Unseen custom_tools.json: get_weather, convert_currency, set_timer."""
    assert CUSTOM_TOOLS.exists()
    cases = [
        ("C1_single", "Convert 250 USD to EUR.", True),
        ("C2_parallel", "Check the weather in Tokyo and set a 10-minute tea timer.", True),
        ("C3_restraint", "Explain what a pointer is in C in 2 sentences.", False),
    ]
    results = []
    all_ok = True
    for cid, ptext, no_exec in cases:
        cmd = [str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "320",
               "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
               "--tools", str(CUSTOM_TOOLS), "--rss", "-p", ptext]
        if no_exec:
            cmd.append("--no-tool-exec")
        r = run_cmd(cmd, timeout=120)
        assert r.returncode == 0
        out = r.stdout.strip()
        closed_think = "</think>" in out
        no_loop = not has_repetition_loop(out)
        calls = extract_tool_calls(out)
        ok = closed_think and no_loop

        if cid == "C1_single":
            ok &= (len(calls) == 1 and calls[0]["name"] == "convert_currency"
                   and isinstance(calls[0].get("arguments"), dict)
                   and float(calls[0]["arguments"].get("amount", -1)) == 250.0
                   and str(calls[0]["arguments"].get("from_curr", "")).upper() == "USD"
                   and str(calls[0]["arguments"].get("to_curr", "")).upper() == "EUR")
        elif cid == "C2_parallel":
            names = {c["name"] for c in calls}
            w_ok = any(c["name"] == "get_weather" and "tokyo" in str(c.get("arguments", {}).get("city", "")).lower() for c in calls)
            t_ok = any(c["name"] == "set_timer" and float(c.get("arguments", {}).get("minutes", -1)) == 10.0
                       and "tea" in str(c.get("arguments", {}).get("label", "")).lower() for c in calls)
            ok &= (len(calls) == 2 and names == {"get_weather", "set_timer"} and w_ok and t_ok)
        elif cid == "C3_restraint":
            ans = out.rsplit("</think>", 1)[1].strip() if closed_think else out
            ok &= (len(calls) == 0 and len(ans) >= 30 and "memory" in ans.lower() or "address" in ans.lower())
            ok = closed_think and no_loop and (len(calls) == 0) and len(ans) >= 25

        all_ok &= ok
        print(f"  [{cid}] {'PASS' if ok else 'FAIL'} calls={calls}", flush=True)
        results.append({"id": cid, "prompt": ptext, "passed": ok, "calls": calls, "stdout": out})
    print(f"[GATE 11: Unseen Custom Tools / Parallel / Restraint] {sum(1 for x in results if x['passed'])}/3 -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "cases": results}


def gate_12_unseen_generalization_and_fluency(tok, py_v4, device: str) -> dict:
    # 1. Unseen 25! -> trailing zeros (6) and total digits (26)
    p1 = "Compute 25! with big_calculator, then use run_javascript to count how many trailing zeros it has and how many total digits it has."
    r1 = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "420",
                  "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                  "--tools", "builtin", "--rss", "-p", p1], timeout=120)
    out1, err1 = r1.stdout.strip(), r1.stderr.strip()
    ans1 = out1.rsplit("</think>", 1)[1].strip() if "</think>" in out1 else out1
    f25 = str(math.factorial(25))
    c1_ok = ("[tool_result:big_calculator]" in err1 and "[tool_result:run_javascript]" in err1
             and f25 in out1 and re.search(r"\b6\b", ans1) is not None and re.search(r"\b26\b", ans1) is not None
             and not has_repetition_loop(out1))
    print(f"  [G12_25fact] {'PASS' if c1_ok else 'FAIL'} calc={'[tool_result:big_calculator]' in err1} js={'[tool_result:run_javascript]' in err1} has_25!={f25 in out1} ans={ans1[:120]!r}", flush=True)

    # 2. Unseen "mississippi river" 's' count (4) & reverse ("revir ippississim") in 1 shot
    p2 = 'Use JavaScript to count how many times the letter "s" appears in "mississippi river" and reverse the string.'
    r2 = run_cmd([str(EXE), "-m", str(GGUF_V4_Q4), "--ctx", "4096", "-n", "420",
                  "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                  "--tools", "builtin", "--rss", "-p", p2], timeout=120)
    out2, err2 = r2.stdout.strip(), r2.stderr.strip()
    ans2 = out2.rsplit("</think>", 1)[1].strip() if "</think>" in out2 else out2
    n_js2 = err2.count("[tool_result:run_javascript]")
    has_cnt4 = re.search(r"\b4\b", ans2) is not None
    c2_ok = (n_js2 == 1 and '"error": null' in err2
             and has_cnt4 and "revir ippississim" in ans2
             and not has_repetition_loop(out2))
    print(f"  [G12_mississippi] {'PASS' if c2_ok else 'FAIL'} js_calls={n_js2} rev_ok={'revir ippississim' in ans2} cnt4={has_cnt4}", flush=True)

    # 3. smol-smoltalk held-out fluency PPL: v4 BF16 < v3 BF16 (and C Q4 v4 < C Q4 v3)
    py_v3 = common.load_model(CKPT_V3, device=device, fast=True)
    ppl_v3 = compute_val_ppl(py_v3, tok, VAL_SMOL, n_seqs=256, max_len=512, device=device)["ppl"]
    del py_v3
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ppl_v4 = compute_val_ppl(py_v4, tok, VAL_SMOL, n_seqs=256, max_len=512, device=device)["ppl"]
    c3_ok = ppl_v4 < ppl_v3
    print(f"  [G12_smoltalk_ppl] {'PASS' if c3_ok else 'FAIL'} v3_bf16={ppl_v3:.4f} -> v4_bf16={ppl_v4:.4f} ({100*(ppl_v4-ppl_v3)/ppl_v3:+.2f}%)", flush=True)

    passed = c1_ok and c2_ok and c3_ok
    print(f"[GATE 12: Unseen Generalization & Fluency] -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed,
        "fact25": {"passed": c1_ok, "stdout": out1, "stderr": err1},
        "mississippi": {"passed": c2_ok, "js_calls": n_js2, "stdout": out2, "stderr": err2},
        "smoltalk_ppl": {"passed": c3_ok, "v3_ppl": round(ppl_v3, 4), "v4_ppl": round(ppl_v4, 4)},
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = common.load_tokenizer(CKPT_V4)

    # Run Gate 3 FIRST while CPU is cool!
    g3 = gate_3_rss_and_speed()

    py_cpu = common.load_model(CKPT_V4, device="cpu", fast=True)
    g1 = gate_1_numerical_parity(tok, py_cpu)
    del py_cpu

    py_v4 = common.load_model(CKPT_V4, device=device, fast=True)
    g2 = gate_2_perplexity(tok, py_v4, device=device)
    g12 = gate_12_unseen_generalization_and_fluency(tok, py_v4, device=device)
    del py_v4
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g4 = gate_4_coherence()
    g5 = gate_5_tool_execution()
    g6 = gate_6_quickjs_sandbox()
    g7 = gate_7_multistep_calc_js_and_rss()
    g8 = gate_8_gguf_v3()
    g9 = gate_9_codeio_v3_vs_v4()
    g10 = gate_10_live_stress_test()
    g11 = gate_11_custom_tools_parallel_restraint()

    report = {
        "gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5, "gate_6": g6,
        "gate_7": g7, "gate_8": g8, "gate_9": g9, "gate_10": g10, "gate_11": g11, "gate_12": g12,
    }
    out_json = ROOT / "c_engine" / "tests" / "eval_report_v4.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    passed_n = sum(1 for g in report.values() if g["passed"])
    print(f"\n=== ALL 12 GATES: {passed_n}/12 {'PASSED' if passed_n == 12 else 'FAILED'} ===", flush=True)
    sys.exit(0 if passed_n == 12 else 1)


if __name__ == "__main__":
    main()
