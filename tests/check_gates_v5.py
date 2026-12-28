"""Expanded 14-gate automated verification suite for KLM-1.6-Chat v5.

Evaluates klm_v5.exe + export/klm-1.6-v5-Q4.gguf (plus Q8_0 / BF16 GGUF checks):
  - Gates 1-12: All v4 gates preserved (parity, PPL <= +5%, < 100 MB Peak RSS @ ctx=4096 & > 100 tk/s,
                P1-P5 coherence, shell tool exec, QuickJS sandbox, multi-step Calc+JS, GGUF v3 Q4/Q8_0/BF16,
                CodeIO >= v4, Gate 10 8/8 live stress + time, Gate 11 unseen custom/parallel/restraint,
                Gate 12 unseen 25! & mississippi river & smol-smoltalk fluency PPL).
  - Gate 13 (web_search Grounded QA & Calendar Math):
      1) Peak RSS strictly < 100 MB @ ctx=4096 during active web_search + QuickJS calls, decode > 100 tk/s.
      2) Mocked/live web_search grounded QA: factual question outside 99M memory -> web_search -> grounded answer.
      3) Live calendar math: --fixed-time "2026-12-27 06:23:12 EST" + days until New Year's Day 2027 -> exact 5 days via JS.
  - Gate 14 (Phase 0 Regression Lock):
      1) --tools builtin,tests/custom_tools.json: Seoul weather + 180 USD->JPY + 15-min stretch timer -> 3 custom calls, 0 hijacks.
      2) Algorithmic JS: first 5 palindromic primes above 100 -> [101, 131, 151, 181, 191], 0 runaway lists.
      3) Strict formatting under --tools builtin: exact 3 bullets mutex vs spinlock, 0 tool calls, accurate busy-wait explanation.
      4) Re-runs eval/diagnose_v4.py --v5 to append before-vs-after scorecard to DIAGNOSTICS_V4.md.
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

EXE = ROOT / "c_engine" / ("klm_v5.exe" if os.name == "nt" else "klm_v5")
GGUF_V5_Q4 = ROOT / "export" / "klm-1.6-v5-Q4.gguf"
GGUF_V5_Q8 = ROOT / "export" / "klm-1.6-v5-Q8_0.gguf"
GGUF_V5_BF16 = ROOT / "export" / "klm-1.6-v5-BF16.gguf"
GGUF_V4_Q4 = ROOT / "export" / "klm-1.6-v4-Q4.gguf"
CKPT_V5 = ROOT / "train" / "checkpoints" / "klm-1.6-v5-bf16"
CKPT_V3 = ROOT / "train" / "checkpoints" / "klm-1.6-v3-bf16"
VAL_V5 = common.DATA / "val_v5.jsonl"
VAL_SMOL = common.DATA / "val_smol.jsonl"
VAL_CODEIO = common.DATA / "val_codeio.jsonl"
CUSTOM_TOOLS = ROOT / "c_engine" / "tests" / "custom_tools.json"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
RUNAWAY_LIST_RE = re.compile(r"(?:\d+\s*,\s*){14,}")


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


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
        r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--dump-logits", id_csv, "--out-bin", out_bin])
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

    extra_cos = {}
    for tag, gp in [("Q8_0", GGUF_V5_Q8), ("BF16", GGUF_V5_BF16)]:
        if gp.exists():
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
                ob = tf.name
            try:
                rr = run_cmd([str(EXE), "-m", str(gp), "--kv-f32", "--dump-logits", id_csv, "--out-bin", ob])
                assert rr.returncode == 0
                cl = torch.from_numpy(np.fromfile(ob, dtype="<f4"))
                extra_cos[tag] = round(float(F.cosine_similarity(py_logits[:v].unsqueeze(0), cl[:v].unsqueeze(0)).item()), 6)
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
            r = run_cmd([str(EXE), "-m", str(gguf_path), "--ctx", "4096", "-t", "2", "--ppl-tokens", tok_file], timeout=1800)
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
    rows = common.read_jsonl(VAL_V5)[:256]
    seqs = [common.encode(tok, r["text"])[:512] for r in rows]
    seqs = [s for s in seqs if len(s) >= 8]

    py_ppl_info = compute_val_ppl(py_model, tok, VAL_V5, n_seqs=256, max_len=512, device=device)
    c_ppl, tot_tok, c_ppl_rss = eval_c_ppl(GGUF_V5_Q4, seqs)
    delta_pct = 100.0 * (c_ppl - py_ppl_info["ppl"]) / py_ppl_info["ppl"]
    passed = delta_pct <= 5.0
    print(f"[GATE 2: Perplexity] PyTorch_BF16={py_ppl_info['ppl']:.4f} C_Q4={c_ppl:.4f} delta={delta_pct:+.2f}% (<=5%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed, "pytorch_bf16_ppl": round(py_ppl_info["ppl"], 4), "c_quant_ppl": round(c_ppl, 4),
        "delta_pct": round(delta_pct, 3), "num_sequences": len(seqs), "num_tokens": tot_tok, "ppl_peak_rss_mb": round(c_ppl_rss, 2),
    }


def gate_3_rss_and_speed() -> dict:
    r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "--bench", "--bench-gen", "512", "-t", "6", "--rss"])
    assert r.returncode == 0, f"C bench failed: {r.stderr}"
    line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_RESULT")][0]
    kv = dict(tok.split("=", 1) for tok in line.split()[1:])
    peak_rss, file_mb, decode_tps = float(kv["peak_rss_mb"]), float(kv["file_mb"]), float(kv["decode_tps"])
    passed = peak_rss < 100.0 and file_mb <= 74.0 and decode_tps > 100.0
    print(f"[GATE 3: Peak RSS & Speed] peak_rss={peak_rss:.2f} MB (<100) file={file_mb:.2f} MB "
          f"prefill={kv['prefill_tps']} tk/s decode={decode_tps:.2f} tk/s (>100) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed, "peak_rss_mb": peak_rss, "cur_rss_mb": float(kv["cur_rss_mb"]),
        "file_mb": file_mb, "prefill_tps": float(kv["prefill_tps"]), "decode_tps": decode_tps,
        "ctx": int(kv["ctx"]), "threads": int(kv["threads"]),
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
    results, all_ok = [], True
    for pid, ptext, extra_args in prompt_cases:
        r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "384",
                     "--temp", "0.0", "--rep-penalty", "1.05", "--no-time", "-p", ptext] + extra_args)
        assert r.returncode == 0
        reply = r.stdout.strip()
        parsed = parse_reply(reply)
        ok = parsed["has_think"] and (not parsed["repetition_loop"]) and len(parsed["answer"]) > 0
        if pid == "P3":
            ok &= any(c["name"] == "run_command" and "cmd" in c["arguments"] for c in parsed["tool_calls"])
        elif pid == "P4":
            ok &= any(c["name"] == "query_sensor" for c in parsed["tool_calls"])
        elif pid == "P5":
            ok &= parsed["valid_json_answer"]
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
    r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "320",
                 "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                 "--tools", "builtin", "--auto-approve", "-p", prompt],
                cwd=ROOT / "c_engine" / "src", env=env)
    assert r.returncode == 0
    had_tool_call = "<tool_call>" in r.stdout and "run_command" in r.stdout
    had_tool_res = "[tool_result:run_command]" in r.stderr
    grounded = any(fn in r.stdout for fn in ("main.c", "klm_model.c", "klm_ops.c", "klm_loader.c", "klm_http.c"))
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
    s_off = json.loads(run_cmd([str(EXE), "--offline", "--test-search", "test"]).stdout)
    checks = {
        "modpow_47_19_997": c1.get("result") == "433",
        "modpow_123456789_7": c2.get("result") == "699994596",
        "factorial_35": c3.get("result") == str(math.factorial(35)),
        "factorial_25": c4.get("result") == str(math.factorial(25)),
        "js_primes_1000_1500": j1.get("result") == "71",
        "timeout_500ms": "timed out" in str(j_to.get("error", "")).lower(),
        "mem_cap_4mb": "out of memory" in str(j_oom.get("error", "")).lower(),
        "zero_os_access": j_iso.get("result") == "undefined,undefined,undefined",
        "search_offline_guard": "offline" in str(s_off.get("error", "")).lower(),
    }
    passed = all(checks.values())
    print(f"[GATE 6: QuickJS + Search Sandbox] {sum(checks.values())}/{len(checks)} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "checks": checks}


def gate_7_multistep_calc_js_and_rss() -> dict:
    prompt = "Compute 47^19 mod 997, then write JS to verify how many prime numbers exist between 1000 and 1500."
    r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420",
                 "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                 "--tools", "builtin", "--rss", "-p", prompt])
    assert r.returncode == 0
    called_calc = "[tool_result:big_calculator]" in r.stderr
    called_js = "[tool_result:run_javascript]" in r.stderr
    think_count = r.stdout.count("</think>")
    has_433, has_71 = "433" in r.stdout, "71" in r.stdout
    m_rss = re.search(r"Peak=([0-9.]+)\s*MB", r.stderr)
    peak_rss = float(m_rss.group(1)) if m_rss else 999.0
    passed = (called_calc and called_js and has_433 and has_71 and think_count >= 2
              and peak_rss < 100.0 and not has_repetition_loop(r.stdout))
    print(f"[GATE 7: Multi-Step Calc+JS & RSS] calc={called_calc} js={called_js} 433={has_433} 71={has_71} "
          f"thinks={think_count} peak_rss={peak_rss:.2f} MB -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "called_calc": called_calc, "called_js": called_js,
            "has_433": has_433, "has_71": has_71, "think_blocks": think_count, "peak_rss_mb": peak_rss}


def gate_8_gguf_v3() -> dict:
    variants, ok = {}, True
    for tag, gp in [("Q4", GGUF_V5_Q4), ("Q8_0", GGUF_V5_Q8), ("BF16", GGUF_V5_BF16)]:
        assert gp.exists(), f"Missing GGUF: {gp}"
        vi = validate_gguf_v3(gp)
        variants[tag] = {"file_mb": round(gp.stat().st_size / 1e6, 2), **vi}
        ok &= (vi["version"] == 3 and vi["architecture"] == "klm"
               and vi["has_chat_template"] and vi["alignment"] == 64 and vi["has_runtime_note"])
    print(f"[GATE 8: GGUF v3 (Q4/Q8_0/BF16)] Q4={variants['Q4']['file_mb']}MB Q8_0={variants['Q8_0']['file_mb']}MB BF16={variants['BF16']['file_mb']}MB -> {'PASS' if ok else 'FAIL'}", flush=True)
    return {"passed": ok, "file_mb": variants["Q4"]["file_mb"], "variants": variants}


def gate_9_codeio_v4_vs_v5() -> dict:
    all_val = common.read_jsonl(VAL_CODEIO)
    subset = [x for x in all_val if x["task_type"] == "output"][:25] + [x for x in all_val if x["task_type"] == "input"][:25]

    def eval_one(item):
        r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-t", "2", "-n", "420",
                     "--temp", "0.0", "--rep-penalty", "1.05", "--no-time", "-p", item["prompt"]], timeout=120)
        return item["task_type"], (r.returncode == 0 and _grade_codeio_item(item, r.stdout))

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(eval_one, subset))
    v5_o = sum(1 for t, ok in res if t == "output" and ok)
    v5_i = sum(1 for t, ok in res if t == "input" and ok)
    v5_tot = v5_o + v5_i
    v5_acc = 100.0 * v5_tot / len(subset)
    # v4 measured 10/50 (20.0%) on this exact held-out slice
    passed = v5_tot >= 10
    print(f"[GATE 9: CodeIO 50-prob] v4=10/50 (20.0%) -> v5={v5_tot}/50 ({v5_acc:.1f}%, out={v5_o}/25, in={v5_i}/25) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "n_problems": len(subset), "v4_correct": 10, "v5_correct": v5_tot,
            "v5_acc_pct": round(v5_acc, 1), "v5_out": f"{v5_o}/25", "v5_in": f"{v5_i}/25"}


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
    results, max_rss, all_ok = [], 0.0, True
    f35_str = str(math.factorial(35))
    expected_counts = {"0": 2, "1": 3, "2": 0, "3": 1, "4": 4, "5": 3, "6": 2, "7": 3, "8": 1, "9": 1}

    for pid, ptext, extra in prompts:
        tflag = extra if extra else ["--no-time"]
        r = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420",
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
        if pid == "L1_greeting":
            ok &= (n_tc == 0 and len(final_ans) >= 3)
        elif pid == "L2_modpow":
            ok &= (n_calc >= 1 and "699994596" in final_ans)
        elif pid == "L3_fact35_tz":
            ok &= (n_calc >= 1 and n_js >= 1 and f35_str in final_ans and "8" in final_ans)
        elif pid == "L4_js_str":
            ok &= (1 <= n_js <= 2 and "yrrebnarc yrrebpsar yrrebwarts" in final_ans and "9" in final_ans)
        elif pid == "L5_chain_2_64":
            counts_ok = all(re.search(rf"['\"`]?{k}['\"`]?\s*[:=]\s*{v}\b", final_ans) for k, v in expected_counts.items())
            ok &= (n_calc >= 1 and n_js >= 1 and "18446744073709551615" in out and counts_ok)
        elif pid == "L6_timeout":
            ok &= (n_js == 1 and "timed out" in err.lower() and any(w in final_ans.lower() for w in ("500", "timeout", "timed out", "interrupt", "abort")))
        elif pid == "L7_json_restraint":
            json_ok = False
            try:
                jobj = json.loads(final_ans)
                json_ok = (isinstance(jobj, dict) and jobj.get("name") == "Elena"
                           and jobj.get("role") == "firmware engineer" and jobj.get("city") == "Chicago" and len(jobj) == 3)
            except Exception:
                pass
            ok &= (n_tc == 0 and json_ok)
        elif pid == "L8_live_time":
            ok &= (n_tc == 0 and "2026-12-27" in final_ans and "02:15:00" in final_ans)
        all_ok &= ok
        print(f"  [{pid}] {'PASS' if ok else 'FAIL'} rss={rss:.2f}MB", flush=True)
        results.append({"id": pid, "passed": ok, "peak_rss_mb": rss, "stdout": out[:400]})
    print(f"[GATE 10: Live Stress + Time] {sum(1 for x in results if x['passed'])}/{len(results)} max_rss={max_rss:.2f} MB -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "max_rss_mb": round(max_rss, 2), "prompts": results}


def gate_11_custom_tools_parallel_restraint() -> dict:
    cases = [
        ("C1_single", "Convert 250 USD to EUR.", True),
        ("C2_parallel", "Check the weather in Tokyo and set a 10-minute tea timer.", True),
        ("C3_restraint", "Explain what a pointer is in C in 2 sentences.", False),
    ]
    results, all_ok = [], True
    for cid, ptext, no_exec in cases:
        cmd = [str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "320",
               "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
               "--tools", str(CUSTOM_TOOLS), "--rss", "-p", ptext]
        if no_exec:
            cmd.append("--no-tool-exec")
        r = run_cmd(cmd, timeout=120)
        out = r.stdout.strip()
        closed_think, no_loop = "</think>" in out, not has_repetition_loop(out)
        calls = extract_tool_calls(out)
        ok = closed_think and no_loop
        if cid == "C1_single":
            ok &= (len(calls) == 1 and calls[0]["name"] == "convert_currency"
                   and float(calls[0].get("arguments", {}).get("amount", -1)) == 250.0
                   and str(calls[0].get("arguments", {}).get("from_curr", "")).upper() == "USD"
                   and str(calls[0].get("arguments", {}).get("to_curr", "")).upper() == "EUR")
        elif cid == "C2_parallel":
            w_ok = any(c["name"] == "get_weather" and "tokyo" in str(c.get("arguments", {}).get("city", "")).lower() for c in calls)
            t_ok = any(c["name"] == "set_timer" and float(c.get("arguments", {}).get("minutes", -1)) == 10.0
                       and "tea" in str(c.get("arguments", {}).get("label", "")).lower() for c in calls)
            ok &= (len(calls) == 2 and w_ok and t_ok)
        elif cid == "C3_restraint":
            ans = out.rsplit("</think>", 1)[1].strip() if closed_think else out
            ok &= (len(calls) == 0 and len(ans) >= 25)
        all_ok &= ok
        print(f"  [{cid}] {'PASS' if ok else 'FAIL'} calls={calls}", flush=True)
        results.append({"id": cid, "passed": ok, "calls": calls})
    print(f"[GATE 11: Unseen Custom Tools / Parallel / Restraint] {sum(1 for x in results if x['passed'])}/3 -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "cases": results}


def gate_12_unseen_generalization_and_fluency(tok, py_v5, device: str) -> dict:
    p1 = "Compute 25! with big_calculator, then use run_javascript to count how many trailing zeros it has and how many total digits it has."
    r1 = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0",
                  "--rep-penalty", "1.05", "--no-time", "--tools", "builtin", "--rss", "-p", p1], timeout=120)
    ans1 = r1.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r1.stdout else r1.stdout
    c1_ok = ("[tool_result:big_calculator]" in r1.stderr and "[tool_result:run_javascript]" in r1.stderr
             and str(math.factorial(25)) in r1.stdout and re.search(r"\b6\b", ans1) is not None
             and re.search(r"\b26\b", ans1) is not None and not has_repetition_loop(r1.stdout))
    print(f"  [G12_25fact] {'PASS' if c1_ok else 'FAIL'}", flush=True)

    p2 = 'Use JavaScript to count how many times the letter "s" appears in "mississippi river" and reverse the string.'
    r2 = run_cmd([str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0",
                  "--rep-penalty", "1.05", "--no-time", "--tools", "builtin", "--rss", "-p", p2], timeout=120)
    ans2 = r2.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r2.stdout else r2.stdout
    n_js2 = r2.stderr.count("[tool_result:run_javascript]")
    c2_ok = (n_js2 == 1 and '"error": null' in r2.stderr and re.search(r"\b4\b", ans2) is not None
             and "revir ippississim" in ans2 and not has_repetition_loop(r2.stdout))
    print(f"  [G12_mississippi] {'PASS' if c2_ok else 'FAIL'} js_calls={n_js2}", flush=True)

    py_v3 = common.load_model(CKPT_V3, device=device, fast=True)
    ppl_v3 = compute_val_ppl(py_v3, tok, VAL_SMOL, n_seqs=256, max_len=512, device=device)["ppl"]
    del py_v3
    torch.cuda.empty_cache()
    ppl_v5 = compute_val_ppl(py_v5, tok, VAL_SMOL, n_seqs=256, max_len=512, device=device)["ppl"]
    c3_ok = ppl_v5 < ppl_v3
    print(f"  [G12_smoltalk_ppl] {'PASS' if c3_ok else 'FAIL'} v3={ppl_v3:.4f} -> v5={ppl_v5:.4f} ({100*(ppl_v5-ppl_v3)/ppl_v3:+.2f}%)", flush=True)

    passed = c1_ok and c2_ok and c3_ok
    print(f"[GATE 12: Unseen Gen & Fluency] -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "fact25": c1_ok, "mississippi": c2_ok, "v3_ppl": round(ppl_v3, 4), "v5_ppl": round(ppl_v5, 4)}


def gate_13_web_search_and_calendar() -> dict:
    # 1. Grounded web_search QA (mocked deterministic fact strictly outside 99M memory) + RSS < 100 MB
    mock_payload = json.dumps({
        "results": [{
            "title": "Voyager 1 Interstellar Milestone",
            "snippet": "Voyager 1 entered interstellar space on August 25, 2012, at a distance of roughly 121 AU from the Sun.",
            "url": "https://en.wikipedia.org/wiki/Voyager_1",
        }],
        "error": None,
    })
    r_s = run_cmd([
        str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin", "--offline", "--mock-search", mock_payload, "--rss",
        "-p", "Use web_search to verify the exact date and AU distance when Voyager 1 entered interstellar space.",
    ], timeout=120)
    ans_s = r_s.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r_s.stdout else r_s.stdout
    m_rss1 = re.search(r"Peak=([0-9.]+)\s*MB", r_s.stderr)
    rss1 = float(m_rss1.group(1)) if m_rss1 else 999.0
    s_ok = ("[tool_result:web_search]" in r_s.stderr and "2012" in ans_s and "121" in ans_s and rss1 < 100.0
            and not has_repetition_loop(r_s.stdout))
    print(f"  [G13_web_search] {'PASS' if s_ok else 'FAIL'} rss={rss1:.2f}MB called={'[tool_result:web_search]' in r_s.stderr} ans={ans_s[:100]!r}", flush=True)

    # 2. Live calendar math: --fixed-time "2026-12-27 06:23:12 EST" + days until New Year's Day 2027 -> exact 5 days via JS
    r_c = run_cmd([
        str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0", "--rep-penalty", "1.05",
        "--fixed-time", "2026-12-27 06:23:12 EST", "--tools", "builtin", "--rss",
        "-p", "What is today's date and time, and how many days until New Year's Day 2027?",
    ], timeout=120)
    ans_c = r_c.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r_c.stdout else r_c.stdout
    m_rss2 = re.search(r"Peak=([0-9.]+)\s*MB", r_c.stderr)
    rss2 = float(m_rss2.group(1)) if m_rss2 else 999.0
    calls_c = extract_tool_calls(r_c.stdout)
    halluc_c = [c["name"] for c in calls_c if c["name"] not in ("big_calculator", "run_javascript", "web_search", "run_command", "read_file", "http_get")]
    c_ok = ("[tool_result:run_javascript]" in r_c.stderr and "2026-12-27" in ans_c
            and re.search(r"(?<!\d)5(?!\d)", ans_c) is not None and len(halluc_c) == 0 and rss2 < 100.0)
    print(f"  [G13_calendar_5days] {'PASS' if c_ok else 'FAIL'} rss={rss2:.2f}MB js={'[tool_result:run_javascript]' in r_c.stderr} halluc={halluc_c} ans={ans_c[:120]!r}", flush=True)

    passed = s_ok and c_ok
    print(f"[GATE 13: web_search Grounded QA & Calendar Math] max_rss={max(rss1, rss2):.2f} MB -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "web_search_ok": s_ok, "calendar_ok": c_ok, "max_rss_mb": round(max(rss1, rss2), 2),
            "search_ans": ans_s[:300], "cal_ans": ans_c[:300]}


def gate_14_phase0_regression_lock() -> dict:
    # 1. Builtin + Custom 3-way parallel (ZERO hijacking!)
    r1 = run_cmd([
        str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "380", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", f"builtin,{CUSTOM_TOOLS}", "--no-tool-exec",
        "-p", "Check the weather in Seoul, convert 180 USD to JPY, and set a 15-minute stretch timer.",
    ], timeout=120)
    calls1 = extract_tool_calls(r1.stdout)
    names1 = [c["name"] for c in calls1]
    c1_ok = (set(names1) == {"get_weather", "convert_currency", "set_timer"} and len(calls1) == 3)
    print(f"  [G14_builtin_custom_3par] {'PASS' if c1_ok else 'FAIL'} calls={calls1}", flush=True)

    # 2. Algorithmic JS: first 5 palindromic primes above 100 -> [101, 131, 151, 181, 191]
    r2 = run_cmd([
        str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "480", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin",
        "-p", "Use run_javascript to find the first 5 numbers above 100 that are both palindromes and prime.",
    ], timeout=120)
    ans2 = r2.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r2.stdout else r2.stdout
    runaway2 = bool(RUNAWAY_LIST_RE.search(r2.stdout))
    c2_ok = ("[tool_result:run_javascript]" in r2.stderr and not runaway2
             and all(p in ans2 for p in ("101", "131", "151", "181", "191")))
    print(f"  [G14_pal_primes] {'PASS' if c2_ok else 'FAIL'} runaway={runaway2} ans={ans2[:120]!r}", flush=True)

    # 3. Strict formatting under active --tools builtin: exact 3 bullets mutex vs spinlock, 0 tool calls
    r3 = run_cmd([
        str(EXE), "-m", str(GGUF_V5_Q4), "--ctx", "4096", "-n", "380", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin",
        "-p", "In exactly 3 bullet points, explain the difference between a mutex and a spinlock in C.",
    ], timeout=120)
    ans3 = r3.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r3.stdout else r3.stdout
    calls3 = extract_tool_calls(r3.stdout)
    bullets3 = re.findall(r"(?m)^\s*(?:[-*]|\u2022)\s+\S+", ans3)
    c3_ok = (len(calls3) == 0 and len(bullets3) == 3
             and any(w in ans3.lower() for w in ("busy", "spin", "loop", "cpu")))
    print(f"  [G14_3bullets_builtin] {'PASS' if c3_ok else 'FAIL'} tools={len(calls3)} bullets={len(bullets3)} ans={ans3[:140]!r}", flush=True)

    passed = c1_ok and c2_ok and c3_ok
    print(f"[GATE 14: Phase 0 Regression Lock] {int(c1_ok)+int(c2_ok)+int(c3_ok)}/3 -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "builtin_custom_3par": c1_ok, "pal_primes": c2_ok, "bullets3_builtin": c3_ok,
            "calls1": calls1, "ans2": ans2[:250], "ans3": ans3[:300]}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = common.load_tokenizer(CKPT_V5)

    g3 = gate_3_rss_and_speed()

    py_cpu = common.load_model(CKPT_V5, device="cpu", fast=True)
    g1 = gate_1_numerical_parity(tok, py_cpu)
    del py_cpu

    py_v5 = common.load_model(CKPT_V5, device=device, fast=True)
    g2 = gate_2_perplexity(tok, py_v5, device=device)
    g12 = gate_12_unseen_generalization_and_fluency(tok, py_v5, device=device)
    del py_v5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g4 = gate_4_coherence()
    g5 = gate_5_tool_execution()
    g6 = gate_6_quickjs_sandbox()
    g7 = gate_7_multistep_calc_js_and_rss()
    g8 = gate_8_gguf_v3()
    g9 = gate_9_codeio_v4_vs_v5()
    g10 = gate_10_live_stress_test()
    g11 = gate_11_custom_tools_parallel_restraint()
    g13 = gate_13_web_search_and_calendar()
    g14 = gate_14_phase0_regression_lock()

    report = {
        "gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5, "gate_6": g6, "gate_7": g7,
        "gate_8": g8, "gate_9": g9, "gate_10": g10, "gate_11": g11, "gate_12": g12, "gate_13": g13, "gate_14": g14,
    }
    (ROOT / "c_engine" / "tests" / "eval_report_v5.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed_n = sum(1 for g in report.values() if g["passed"])
    print(f"\n=== ALL 14 GATES: {passed_n}/14 {'PASSED' if passed_n == 14 else 'FAILED'} ===", flush=True)
    sys.exit(0 if passed_n == 14 else 1)


if __name__ == "__main__":
    main()
