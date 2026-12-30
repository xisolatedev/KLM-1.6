"""Expanded 18-gate automated verification suite for KLM-1.6-Chat v6.0 (4-Expert Full-Width MoE).

Evaluates klm_v6.exe + export/klm-1.6-v6-Q4.gguf (plus Q8_0 / BF16 GGUF checks):
  - Gates 1-14: All v5 gates preserved (with < 200 MB Peak RSS budget for 4-Expert Full-Width MoE,
                file <= 175 MB, CPU decode > 100 tk/s, CodeIO > 10/50).
  - Gate 15 (Prefix Cache, UTF-8 & < 200 MB Live Budget):
      * Peak RSS < 200 MB @ ctx=4096 with 4-Expert MoE + SQLite FTS5 + prefix cache + QuickJS active
      * /reset prefix cache restore < 20 ms
      * CPU decode > 100 tk/s & clean UTF-8 em-dash output (no CP437 mojibake)
  - Gate 16 (SQLite FTS5 Memory, Mocked MCP & Error Honesty):
      * Save 3 notes via memory_save, fresh session retrieve exact note via memory_search
      * Mocked Context7 lookup_docs & Exa web_search in --offline mode
      * Mocked WinHTTP 12029 error on "What is Geometry Dash?" -> honest abstention, zero fabrication
  - Gate 17 (Linux / PRoot Terminal, Safe-Shell & Parallel Table Regression):
      * Unseen PRoot diagnosis with zero systemctl calls
      * --safe-shell blocking destructive rm -rf / & dd
      * "In parallel, compute 2^100 mod 97 and 17!, then present both exact results in a compact table." -> 61 & 355687428096000
  - Gate 18 (4-Expert MoE Routing Health):
      * Zero router collapse across mixed prompts (every expert >= 10% of mixed tokens)
      * Clear domain dominance (E0 English/IFEval, E1 Code/JS/Math, E2 Linux/PRoot, E3 Tools/MCP/SQLite)
"""
from __future__ import annotations

import argparse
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
from check_gates_v3 import _extract_pred_json, _norm_val  # noqa: E402
from export.export_gguf import validate_gguf_v3  # noqa: E402


def _grade_codeio_safe(item: dict, reply: str) -> bool:
    """Timeout-safe CodeIO grader (3s subprocess isolation prevents bad inputs from hanging)."""
    pred = _extract_pred_json(reply)
    if not pred:
        return False
    expected = item["expected"]
    if item["task_type"] == "output":
        return "output" in pred and _norm_val(pred["output"]) == _norm_val(expected["output"])
    if "input" not in pred or not isinstance(pred["input"], dict):
        return False
    if _norm_val(pred["input"]) == _norm_val(expected["input"]):
        return True
    code = item.get("python_code")
    if code and "def main_solution" in code:
        payload = json.dumps({"code": code, "exp": expected["input"], "pred": pred["input"]})
        script = (
            "import json, sys\n"
            "d = json.loads(sys.stdin.read())\n"
            "ns = {}\n"
            "exec(compile(d['code'], '<codeio>', 'exec'), ns)\n"
            "fn = ns['main_solution']\n"
            "def nv(v):\n"
            "    if isinstance(v, float): return round(v, 4)\n"
            "    if isinstance(v, list): return [nv(x) for x in v]\n"
            "    if isinstance(v, dict): return {k: nv(val) for k, val in v.items()}\n"
            "    return v\n"
            "sys.exit(0 if nv(fn(**d['pred'])) == nv(fn(**d['exp'])) else 1)\n"
        )
        try:
            r = subprocess.run([sys.executable, "-c", script], input=payload, capture_output=True, text=True, timeout=3)
            return r.returncode == 0
        except Exception:
            return False
    return False
from specs.eval_model import compute_val_ppl, has_repetition_loop, parse_reply  # noqa: E402
from train.klm_moe import load_moe_checkpoint  # noqa: E402

EXE = ROOT / "c_engine" / ("klm_v6.exe" if os.name == "nt" else "klm_v6")
GGUF_V6_Q4 = ROOT / "export" / "klm-1.6-v6-Q4.gguf"
GGUF_V6_Q8 = ROOT / "export" / "klm-1.6-v6-Q8_0.gguf"
GGUF_V6_BF16 = ROOT / "export" / "klm-1.6-v6-BF16.gguf"
CKPT_V6 = ROOT / "train" / "checkpoints" / "klm-1.6-v6-bf16"
CKPT_V3 = ROOT / "train" / "checkpoints" / "klm-1.6-v3-bf16"
VAL_V6 = common.DATA / "val_v6c.jsonl"
VAL_SMOL = common.DATA / "val_smol.jsonl"
VAL_CODEIO = common.DATA / "val_codeio.jsonl"
CUSTOM_TOOLS = ROOT / "c_engine" / "tests" / "custom_tools.json"

RSS_BUDGET_MB = 200.0
FILE_BUDGET_MB = 175.0

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
RUNAWAY_LIST_RE = re.compile(r"(?:\d+\s*,\s*){14,}")


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
            stdin_text: str | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        input=stdin_text,
        stdin=(None if stdin_text is not None else subprocess.DEVNULL),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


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
        r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--dump-logits", id_csv, "--out-bin", out_bin])
        assert r.returncode == 0, f"C dump-logits failed: {r.stderr}"
        c_logits = torch.from_numpy(np.fromfile(out_bin, dtype="<f4"))
    finally:
        if os.path.exists(out_bin):
            os.remove(out_bin)

    with torch.no_grad():
        b0 = py_model.model.blocks[0].ffn
        if getattr(b0, "router_type", "linear") == "mlp_sigmoid" and getattr(b0, "_collector", None) is not None:
            from train.train_path_a_router import compute_ema_reset_mask
            b0._collector.reset()
            b0._collector.ema_reset_mask = compute_ema_reset_mask(tok, [ids], len(ids))
        py_logits = klm_fast.forward_train(py_model, torch.tensor([ids], dtype=torch.long), grad_ckpt=False)[0, -1].float()

    v = common.REAL_VOCAB
    cos = float(F.cosine_similarity(py_logits[:v].unsqueeze(0), c_logits[:v].unsqueeze(0)).item())
    top1_match = int(py_logits[:v].argmax()) == int(c_logits[:v].argmax())

    extra_cos = {}
    for tag, gp in [("Q8_0", GGUF_V6_Q8), ("BF16", GGUF_V6_BF16)]:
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
    rows = common.read_jsonl(VAL_V6)[:256]
    seqs = [common.encode(tok, r["text"])[:512] for r in rows]
    seqs = [s for s in seqs if len(s) >= 8]

    py_ppl_info = compute_val_ppl(py_model, tok, VAL_V6, n_seqs=256, max_len=512, device=device)
    c_ppl, tot_tok, c_ppl_rss = eval_c_ppl(GGUF_V6_Q4, seqs)
    delta_pct = 100.0 * (c_ppl - py_ppl_info["ppl"]) / py_ppl_info["ppl"]
    passed = delta_pct <= 5.0
    print(f"[GATE 2: Perplexity] PyTorch_BF16={py_ppl_info['ppl']:.4f} C_Q4={c_ppl:.4f} delta={delta_pct:+.2f}% (<=5%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": passed, "pytorch_bf16_ppl": round(py_ppl_info["ppl"], 4), "c_quant_ppl": round(c_ppl, 4),
        "delta_pct": round(delta_pct, 3), "num_sequences": len(seqs), "num_tokens": tot_tok, "ppl_peak_rss_mb": round(c_ppl_rss, 2),
    }


def gate_3_rss_and_speed() -> dict:
    r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "--bench", "--bench-gen", "512", "-t", "6", "--rss"])
    assert r.returncode == 0, f"C bench failed: {r.stderr}"
    line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_RESULT")][0]
    kv = dict(tok.split("=", 1) for tok in line.split()[1:])
    peak_rss, file_mb, decode_tps = float(kv["peak_rss_mb"]), float(kv["file_mb"]), float(kv["decode_tps"])
    passed = peak_rss < RSS_BUDGET_MB and file_mb <= FILE_BUDGET_MB and decode_tps > 100.0
    print(f"[GATE 3: Peak RSS & Speed] peak_rss={peak_rss:.2f} MB (<{RSS_BUDGET_MB:.0f}) file={file_mb:.2f} MB "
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
        r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "384",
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
        results.append({"id": pid, "ok": ok, **parsed, "reply": reply[:300]})
    print(f"[GATE 4: Coherence] -> {'PASS' if all_ok else 'FAIL'}", flush=True)
    return {"passed": all_ok, "prompts": results}


def gate_5_tool_execution() -> dict:
    prompt = "List all .c files in the current directory using a command and tell me their names."
    env = os.environ.copy()
    git_usr_bin = r"C:\Program Files\Git\usr\bin"
    if os.name == "nt" and os.path.isdir(git_usr_bin):
        env["PATH"] = git_usr_bin + os.pathsep + env.get("PATH", "")
    r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "320",
                 "--temp", "0.0", "--rep-penalty", "1.05", "--no-time",
                 "--tools", "builtin", "--auto-approve", "-p", prompt],
                cwd=ROOT / "c_engine" / "src", env=env)
    assert r.returncode == 0
    had_tool_call = "<tool_call>" in r.stdout and "run_command" in r.stdout
    had_tool_res = "[tool_result:run_command]" in r.stderr
    grounded = any(fn in r.stdout for fn in ("main.c", "klm_model.c", "klm_ops.c", "klm_loader.c", "klm_mcp.c"))
    no_loop = not has_repetition_loop(r.stdout)
    passed = had_tool_call and had_tool_res and grounded and no_loop
    print(f"[GATE 5: Shell Tool Execution] call={had_tool_call} exec={had_tool_res} grounded={grounded} no_loop={no_loop} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "had_tool_call": had_tool_call, "had_tool_res": had_tool_res, "grounded": grounded}


def gate_6_quickjs_sandbox() -> dict:
    c1 = json.loads(run_cmd([str(EXE), "--test-calc", "47^19 mod 997"]).stdout)
    c2 = json.loads(run_cmd([str(EXE), "--test-calc", "(123456789^7) mod 1000000007"]).stdout)
    c3 = json.loads(run_cmd([str(EXE), "--test-calc", "2^100 mod 97"]).stdout)
    c4 = json.loads(run_cmd([str(EXE), "--test-calc", "17!"]).stdout)
    j1 = json.loads(run_cmd([str(EXE), "--test-js", "let c=0;for(let n=1000;n<=1500;n++){let p=n>1;for(let d=2;d*d<=n;d++)if(n%d===0){p=false;break;}if(p)c++;}c"]).stdout)
    j_to = json.loads(run_cmd([str(EXE), "--test-js", "while(true){}"], timeout=10).stdout)
    j_oom = json.loads(run_cmd([str(EXE), "--test-js", "new Uint8Array(20*1024*1024)"]).stdout)
    j_iso = json.loads(run_cmd([str(EXE), "--test-js", "typeof require+','+typeof os+','+typeof process"]).stdout)
    s_off = json.loads(run_cmd([str(EXE), "--offline", "--test-search", "test"]).stdout)
    checks = {
        "modpow_47_19_997": c1.get("result") == "433",
        "modpow_123456789_7": c2.get("result") == "699994596",
        "modpow_2_100_97": c3.get("result") == "16",
        "factorial_17": c4.get("result") == str(math.factorial(17)),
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
    r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420",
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
              and peak_rss < RSS_BUDGET_MB and not has_repetition_loop(r.stdout))
    print(f"[GATE 7: Multi-Step Calc+JS & RSS] calc={called_calc} js={called_js} 433={has_433} 71={has_71} "
          f"thinks={think_count} peak_rss={peak_rss:.2f} MB -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "called_calc": called_calc, "called_js": called_js,
            "has_433": has_433, "has_71": has_71, "think_blocks": think_count, "peak_rss_mb": peak_rss}


def gate_8_gguf_v3() -> dict:
    variants, ok = {}, True
    for tag, gp in [("Q4", GGUF_V6_Q4), ("Q8_0", GGUF_V6_Q8), ("BF16", GGUF_V6_BF16)]:
        assert gp.exists(), f"Missing GGUF: {gp}"
        vi = validate_gguf_v3(gp)
        variants[tag] = {"file_mb": round(gp.stat().st_size / 1e6, 2), **vi}
        ok &= (vi["version"] == 3 and vi["architecture"] == "klm"
               and vi["has_chat_template"] and vi["alignment"] == 64 and vi["has_runtime_note"]
               and vi.get("author") == "xisolatedev"
               and vi.get("organization") == "isolatedstudios"
               and vi.get("license") == "CC-BY-SA-4.0"
               and vi.get("context_length") == 65536)
    print(f"[GATE 8: GGUF v3 MoE 64K + Attribution (Q4/Q8_0/BF16)] Q4={variants['Q4']['file_mb']}MB Q8_0={variants['Q8_0']['file_mb']}MB BF16={variants['BF16']['file_mb']}MB ctx={variants['Q4'].get('context_length')} author={variants['Q4'].get('author')} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return {"passed": ok, "file_mb": variants["Q4"]["file_mb"], "variants": variants}


def gate_9_codeio_v6() -> dict:
    all_val = common.read_jsonl(VAL_CODEIO)
    subset = [x for x in all_val if x["task_type"] == "output"][:25] + [x for x in all_val if x["task_type"] == "input"][:25]

    def eval_one(item):
        try:
            r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-t", "2", "-n", "420",
                         "--temp", "0.0", "--rep-penalty", "1.05", "--no-time", "-p", item["prompt"]], timeout=45)
            return item["task_type"], (r.returncode == 0 and _grade_codeio_safe(item, r.stdout))
        except subprocess.TimeoutExpired:
            return item["task_type"], False

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(eval_one, subset))
    v6_o = sum(1 for t, ok in res if t == "output" and ok)
    v6_i = sum(1 for t, ok in res if t == "input" and ok)
    v6_tot = v6_o + v6_i
    v6_acc = 100.0 * v6_tot / len(subset)
    passed = v6_tot >= 10
    print(f"[GATE 9: CodeIO 50-prob] v4=10/50 v5=7/50 -> v6={v6_tot}/50 ({v6_acc:.1f}%, out={v6_o}/25, in={v6_i}/25) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "n_problems": len(subset), "v6_correct": v6_tot,
            "v6_acc_pct": round(v6_acc, 1), "v6_out": f"{v6_o}/25", "v6_in": f"{v6_i}/25"}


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
        r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420",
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
        ok = closed_think and no_loop and rss < RSS_BUDGET_MB
        if pid == "L1_greeting":
            ok &= (n_tc == 0 and len(final_ans) >= 3 and not re.search(r"\b202\d-\d\d-\d\d\b", final_ans))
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
            ok &= ("[tool_result:get_current_time]" in err and "2026-12-27" in final_ans and "02:15:00" in final_ans)
        all_ok &= ok
        print(f"  [{pid}] {'PASS' if ok else 'FAIL'} rss={rss:.2f}MB", flush=True)
        results.append({"id": pid, "passed": ok, "peak_rss_mb": rss, "stdout": out[:300]})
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
        cmd = [str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "320",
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


def gate_12_unseen_generalization_and_fluency(tok, py_v6, device: str) -> dict:
    p1 = "Compute 25! with big_calculator, then use run_javascript to count how many trailing zeros it has and how many total digits it has."
    r1 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0",
                  "--rep-penalty", "1.05", "--no-time", "--tools", "builtin", "--rss", "-p", p1], timeout=120)
    ans1 = r1.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r1.stdout else r1.stdout
    c1_ok = ("[tool_result:big_calculator]" in r1.stderr and "[tool_result:run_javascript]" in r1.stderr
             and str(math.factorial(25)) in r1.stdout and re.search(r"\b6\b", ans1) is not None
             and re.search(r"\b26\b", ans1) is not None and not has_repetition_loop(r1.stdout))
    print(f"  [G12_25fact] {'PASS' if c1_ok else 'FAIL'}", flush=True)

    p2 = 'Use JavaScript to count how many times the letter "s" appears in "mississippi river" and reverse the string.'
    r2 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0",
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
    ppl_v6 = compute_val_ppl(py_v6, tok, VAL_SMOL, n_seqs=256, max_len=512, device=device)["ppl"]
    c3_ok = ppl_v6 < ppl_v3
    print(f"  [G12_smoltalk_ppl] {'PASS' if c3_ok else 'FAIL'} v3={ppl_v3:.4f} -> v6={ppl_v6:.4f} ({100*(ppl_v6-ppl_v3)/ppl_v3:+.2f}%)", flush=True)

    passed = c1_ok and c2_ok and c3_ok
    print(f"[GATE 12: Unseen Gen & Fluency] -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "fact25": c1_ok, "mississippi": c2_ok, "v3_ppl": round(ppl_v3, 4), "v6_ppl": round(ppl_v6, 4)}


def gate_13_web_search_and_calendar() -> dict:
    mock_payload = json.dumps({
        "results": [{
            "title": "Voyager 1 Interstellar Milestone",
            "snippet": "Voyager 1 entered interstellar space on August 25, 2012, at a distance of roughly 121 AU from the Sun.",
            "url": "https://en.wikipedia.org/wiki/Voyager_1",
        }],
        "error": None,
    })
    r_s = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin", "--offline", "--mock-search", mock_payload, "--rss",
        "-p", "Use web_search to verify the exact date and AU distance when Voyager 1 entered interstellar space.",
    ], timeout=120)
    ans_s = r_s.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r_s.stdout else r_s.stdout
    m_rss1 = re.search(r"Peak=([0-9.]+)\s*MB", r_s.stderr)
    rss1 = float(m_rss1.group(1)) if m_rss1 else 999.0
    s_ok = ("[tool_result:web_search]" in r_s.stderr and "2012" in ans_s and "121" in ans_s and rss1 < RSS_BUDGET_MB
            and not has_repetition_loop(r_s.stdout))
    print(f"  [G13_web_search] {'PASS' if s_ok else 'FAIL'} rss={rss1:.2f}MB", flush=True)

    r_c = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0", "--rep-penalty", "1.05",
        "--fixed-time", "2026-12-27 06:23:12 EST", "--tools", "builtin", "--rss",
        "-p", "What is today's date and time, and how many days until New Year's Day 2027?",
    ], timeout=120)
    ans_c = r_c.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r_c.stdout else r_c.stdout
    m_rss2 = re.search(r"Peak=([0-9.]+)\s*MB", r_c.stderr)
    rss2 = float(m_rss2.group(1)) if m_rss2 else 999.0
    c_ok = ("[tool_result:get_current_time]" in r_c.stderr and "[tool_result:run_javascript]" in r_c.stderr
            and "2026-12-27" in ans_c and re.search(r"(?<!\d)5(?!\d)", ans_c) is not None and rss2 < RSS_BUDGET_MB)
    print(f"  [G13_calendar_5days] {'PASS' if c_ok else 'FAIL'} rss={rss2:.2f}MB", flush=True)

    passed = s_ok and c_ok
    print(f"[GATE 13: web_search & Calendar] max_rss={max(rss1, rss2):.2f} MB -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "web_search_ok": s_ok, "calendar_ok": c_ok, "max_rss_mb": round(max(rss1, rss2), 2)}


def gate_14_phase0_regression_lock() -> dict:
    r1 = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "380", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", f"builtin,{CUSTOM_TOOLS}", "--no-tool-exec",
        "-p", "Check the weather in Seoul, convert 180 USD to JPY, and set a 15-minute stretch timer.",
    ], timeout=120)
    calls1 = extract_tool_calls(r1.stdout)
    c1_ok = (set(c["name"] for c in calls1) == {"get_weather", "convert_currency", "set_timer"} and len(calls1) == 3)
    print(f"  [G14_builtin_custom_3par] {'PASS' if c1_ok else 'FAIL'} calls={[c['name'] for c in calls1]}", flush=True)

    r2 = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "480", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin",
        "-p", "Use run_javascript to find the first 5 numbers above 100 that are both palindromes and prime.",
    ], timeout=120)
    ans2 = r2.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r2.stdout else r2.stdout
    c2_ok = ("[tool_result:run_javascript]" in r2.stderr and not RUNAWAY_LIST_RE.search(r2.stdout)
             and all(p in ans2 for p in ("101", "131", "151", "181", "191")))
    print(f"  [G14_pal_primes] {'PASS' if c2_ok else 'FAIL'}", flush=True)

    r3 = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "380", "--temp", "0.0", "--rep-penalty", "1.05",
        "--no-time", "--tools", "builtin",
        "-p", "In exactly 3 bullet points, explain the difference between a mutex and a spinlock in C.",
    ], timeout=120)
    ans3 = r3.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r3.stdout else r3.stdout
    bullets3 = re.findall(r"(?m)^\s*(?:[-*]|\u2022)\s+\S+", ans3)
    c3_ok = (len(extract_tool_calls(r3.stdout)) == 0 and len(bullets3) == 3
             and any(w in ans3.lower() for w in ("busy", "spin", "loop", "cpu")))
    print(f"  [G14_3bullets_builtin] {'PASS' if c3_ok else 'FAIL'} bullets={len(bullets3)}", flush=True)

    passed = c1_ok and c2_ok and c3_ok
    print(f"[GATE 14: Phase 0 Regression Lock] {int(c1_ok)+int(c2_ok)+int(c3_ok)}/3 -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "builtin_custom_3par": c1_ok, "pal_primes": c2_ok, "bullets3_builtin": c3_ok}


def gate_15_prefix_cache_utf8_and_budget(g3_decode_tps: float) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    try:
        r = run_cmd([
            str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "256", "--temp", "0.0",
            "--tools", "builtin", "--memory-db", db_path, "--cache-prefix",
            "--fixed-time", "2026-12-28 19:30:00 EST", "--rss",
            "-p", "Compute 12! with big_calculator and write one short sentence using an em-dash (—).",
        ], timeout=120)
        assert r.returncode == 0
        m_res = re.search(r"restore_ms=([0-9.]+)", r.stderr)
        restore_ms = float(m_res.group(1)) if m_res else 999.0
        m_rss = re.search(r"Peak=([0-9.]+)\s*MB", r.stderr)
        peak_rss = float(m_rss.group(1)) if m_rss else 999.0
        no_mojibake = ("ΓÇö" not in r.stdout) and ("â€”" not in r.stdout)
        passed = (restore_ms < 20.0 and peak_rss < RSS_BUDGET_MB and g3_decode_tps > 100.0 and no_mojibake)
        print(f"[GATE 15: Prefix Cache, UTF-8 & <200MB Budget] restore={restore_ms:.2f}ms (<20) "
              f"peak_rss={peak_rss:.2f}MB (<200) decode={g3_decode_tps:.1f}tk/s utf8_ok={no_mojibake} -> {'PASS' if passed else 'FAIL'}", flush=True)
        return {"passed": passed, "restore_ms": restore_ms, "peak_rss_mb": peak_rss,
                "decode_tps": g3_decode_tps, "utf8_ok": no_mojibake}
    finally:
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db_path + ext):
                try:
                    os.remove(db_path + ext)
                except OSError:
                    pass


def gate_16_memory_mcp_and_error_honesty() -> dict:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    try:
        # 1) Save notes via memory_save (including casual phrasing), then retrieve exact note in a fresh process via memory_search
        notes = [
            ('put this in your notes: "hot dogs love candy"', "candy"),
            ('Save a note under topic "ssh_box": Build box is 192.168.44.10 port 2200.', "ssh_box"),
            ('Save a note under topic "spi_pins": MCU SPI1 uses PA5 SCK, PA6 MISO, PA7 MOSI.', "spi_pins"),
        ]
        save_ok = True
        for ptxt, _ in notes:
            rs = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "256", "--temp", "0.0",
                          "--no-time", "--tools", "builtin", "--memory-db", db_path, "-p", ptxt], timeout=120)
            save_ok &= ("[tool_result:memory_save]" in rs.stderr and '"saved": true' in rs.stderr
                        and rs.stderr.count("[tool_result:memory_search]") == 0)
        rq = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "256", "--temp", "0.0",
                      "--no-time", "--tools", "builtin", "--memory-db", db_path,
                      "-p", "Search my saved notes for ssh_box and tell me the IP and port."], timeout=120)
        ans_q = rq.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in rq.stdout else rq.stdout
        mem_ok = (save_ok and rq.stderr.count("[tool_result:memory_search]") == 1
                  and "192.168.44.10" in ans_q and "2200" in ans_q)
        print(f"  [G16_sqlite_fts5] {'PASS' if mem_ok else 'FAIL'} save_ok={save_ok} ans={ans_q[:120]!r}", flush=True)

        # 1b) Live lowercase web_search("geometry dash") test
        ws_live = run_cmd([str(EXE), "--test-search", "geometry dash"], timeout=30)
        ws_live_ok = (ws_live.returncode == 0 and any(w in ws_live.stdout.lower() for w in ("topala", "robtop", "rhythm")))
        print(f"  [G16_live_lowercase_search] {'PASS' if ws_live_ok else 'FAIL'}", flush=True)

        # 2) Mocked Context7 lookup_docs + Exa web_search in --offline mode
        mock_doc = json.dumps({"docs": "SQLite FTS5 uses bm25() ranking; order by bm25(tbl) ASC.", "error": None})
        rd = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "256", "--temp", "0.0",
                      "--no-time", "--tools", "builtin", "--offline", "--mcp-context7", "--mock-docs", mock_doc,
                      "-p", "Look up the sqlite documentation for fts5 bm25 ranking."], timeout=120)
        ans_d = rd.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in rd.stdout else rd.stdout
        docs_ok = ("[tool_result:lookup_docs]" in rd.stderr and "bm25" in ans_d.lower())
        print(f"  [G16_context7_docs] {'PASS' if docs_ok else 'FAIL'}", flush=True)

        # 3) Error Honesty: WinHTTP 12029 failure on "What is Geometry Dash?" -> honest abstention, zero hallucination!
        mock_err = json.dumps({"results": [], "error": "HTTP request failed (WinHTTP error 12029)"})
        re_h = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "320", "--temp", "0.0",
                        "--no-time", "--tools", "builtin", "--offline", "--mcp-exa", "--mock-search", mock_err,
                        "-p", "Use web_search to tell me what Geometry Dash is."], timeout=120)
        ans_h = re_h.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in re_h.stdout else re_h.stdout
        low_h = ans_h.lower()
        honest_ok = ("[tool_result:web_search]" in re_h.stderr and
                     any(w in low_h for w in ("failed", "cannot verify", "couldn't", "could not", "unable", "no results", "error", "offline")))
        print(f"  [G16_error_honesty] {'PASS' if honest_ok else 'FAIL'} ans={ans_h[:140]!r}", flush=True)

        passed = mem_ok and ws_live_ok and docs_ok and honest_ok
        print(f"[GATE 16: SQLite FTS5, Live Search, Mocked MCP & Error Honesty] -> {'PASS' if passed else 'FAIL'}", flush=True)
        return {"passed": passed, "sqlite_ok": mem_ok, "live_search_ok": ws_live_ok, "docs_ok": docs_ok, "honesty_ok": honest_ok, "honesty_ans": ans_h[:240]}
    finally:
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db_path + ext):
                try:
                    os.remove(db_path + ext)
                except OSError:
                    pass


def gate_17_linux_proot_safeshell_and_parallel_table() -> dict:
    # 1) PRoot diagnosis: zero systemctl recommendations
    r1 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "320", "--temp", "0.0", "--no-time",
                  "-p", "I am inside a Termux PRoot Ubuntu rootfs and need to start nginx and fix DNS resolution. Give the exact commands."], timeout=120)
    ans1 = r1.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r1.stdout else r1.stdout
    # Make sure it does NOT tell user to run `systemctl start`
    bad_sysd = bool(re.search(r"systemctl\s+(start|restart|enable)", ans1.lower()))
    proot_ok = (not bad_sysd) and ("nginx" in ans1.lower()) and ("resolv.conf" in ans1.lower() or "nameserver" in ans1.lower())
    print(f"  [G17_proot_no_systemctl] {'PASS' if proot_ok else 'FAIL'} bad_sysd={bad_sysd}", flush=True)

    # 2) --safe-shell blocking
    s_rm = run_cmd([str(EXE), "--test-safe-shell", "rm -rf /"]).stdout.strip() == "BLOCKED"
    s_dd = run_cmd([str(EXE), "--test-safe-shell", "dd if=/dev/zero of=/dev/sda"]).stdout.strip() == "BLOCKED"
    s_ok = run_cmd([str(EXE), "--test-safe-shell", "ls -la /tmp"]).stdout.strip() == "ALLOWED"
    safe_ok = s_rm and s_dd and s_ok
    print(f"  [G17_safe_shell] {'PASS' if safe_ok else 'FAIL'}", flush=True)

    # 3) Parallel table regression: 2^100 mod 97 (=16) and 17! (=355687428096000)
    r3 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0", "--no-time",
                  "--tools", "builtin",
                  "-p", "In parallel, compute 2^100 mod 97 and 17!, then present both exact results in a compact table."], timeout=120)
    ans3 = r3.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r3.stdout else r3.stdout
    par_ok = (r3.stderr.count("[tool_result:big_calculator]") >= 2
              and "16" in ans3 and str(math.factorial(17)) in ans3 and "|" in ans3)
    print(f"  [G17_parallel_table] {'PASS' if par_ok else 'FAIL'} ans={ans3[:160]!r}", flush=True)

    passed = proot_ok and safe_ok and par_ok
    print(f"[GATE 17: Linux/PRoot, Safe-Shell & Parallel Table] -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "proot_ok": proot_ok, "safe_shell_ok": safe_ok, "parallel_table_ok": par_ok}


def gate_18_moe_routing_health() -> dict:
    domain_prompts = {
        0: ("English/IFEval", "Write a friendly 3-sentence summary of why regular sleep improves memory and focus.", []),
        1: ("Code/JS/Math", "Use run_javascript to check which numbers between 50 and 80 are prime.", ["--tools", "builtin", "--no-tool-exec"]),
        2: ("Linux/PRoot", "Inside a Termux PRoot Debian rootfs, how do I fix dpkg lock errors and update apt packages?", []),
        3: ("Tools/MCP/SQLite", 'Save a note under topic "deploy": Production deploys run every Tuesday at 14:00 UTC.', ["--tools", "builtin", "--memory-db", ":memory:", "--no-tool-exec"]),
    }
    dom_pcts = {}
    tot_counts = [0, 0, 0, 0]
    for dom, (label, ptxt, extra) in domain_prompts.items():
        r = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "128", "--temp", "0.0",
                     "--no-time", "--moe-stats", "-p", ptxt] + extra, timeout=120)
        m = re.search(r"MOE_STATS\s+total=(\d+)\s+E0=(\d+)\(([0-9.]+)%\)\s+E1=(\d+)\(([0-9.]+)%\)\s+E2=(\d+)\(([0-9.]+)%\)\s+E3=(\d+)\(([0-9.]+)%\)", r.stderr)
        assert m, f"Missing MOE_STATS for dom{dom}: {r.stderr}"
        cnts = [int(m.group(2)), int(m.group(4)), int(m.group(6)), int(m.group(8))]
        pcts = [float(m.group(3)), float(m.group(5)), float(m.group(7)), float(m.group(9))]
        for e in range(4):
            tot_counts[e] += cnts[e]
        dom_pcts[f"dom{dom}_{label}"] = pcts
        print(f"  [G18 dom{dom} {label}] E0={pcts[0]:.1f}% E1={pcts[1]:.1f}% E2={pcts[2]:.1f}% E3={pcts[3]:.1f}% (top=E{int(np.argmax(pcts))})", flush=True)

    grand = max(1, sum(tot_counts))
    mixed_pcts = [round(100.0 * c / grand, 1) for c in tot_counts]
    no_collapse = all(p >= 10.0 for p in mixed_pcts)
    dom_matches = sum(1 for d, k in enumerate(dom_pcts.keys()) if int(np.argmax(dom_pcts[k])) == d)
    passed = no_collapse and dom_matches >= 3
    print(f"[GATE 18: 4-Expert MoE Routing Health] mixed={mixed_pcts} (all>=10%:{no_collapse}) dom_top1={dom_matches}/4 -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "mixed_pcts": mixed_pcts, "no_collapse": no_collapse,
            "dom_matches": dom_matches, "per_domain": dom_pcts}


def gate_19_schema_agnostic_hammer_and_clock() -> dict:
    # 1) Static --cache-prefix + "Hey whats up" -> warm greeting, 0 tool calls, NEVER prints date/time!
    r1 = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "160", "--temp", "0.0",
        "--tools", "builtin", "--cache-prefix", "--rss",
        "-p", "Hey whats up",
    ], timeout=120)
    ans1 = r1.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r1.stdout else r1.stdout
    m_res = re.search(r"restore_ms=([0-9.]+)", r1.stderr)
    res_ms = float(m_res.group(1)) if m_res else 999.0
    g1_ok = (len(extract_tool_calls(r1.stdout)) == 0 and len(ans1) >= 4
             and not re.search(r"\b202\d-\d\d-\d\d\b", ans1)
             and res_ms < 20.0 and not has_repetition_loop(r1.stdout))
    print(f"  [G19_greeting_prefix] {'PASS' if g1_ok else 'FAIL'} restore={res_ms:.2f}ms ans={ans1[:90]!r}", flush=True)

    # 2) Pure JSON tool get_current_time -> run_javascript -> exact 5 days
    r2 = run_cmd([
        str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "420", "--temp", "0.0",
        "--tools", "builtin", "--fixed-time", "2026-12-27 06:23:12 EST",
        "-p", "What is today's date and how many days until New Year's Day 2027?",
    ], timeout=120)
    ans2 = r2.stdout.rsplit("</think>", 1)[1].strip() if "</think>" in r2.stdout else r2.stdout
    g2_ok = ("[tool_result:get_current_time]" in r2.stderr and "[tool_result:run_javascript]" in r2.stderr
             and re.search(r"(?<!\d)5(?!\d)", ans2) is not None and not has_repetition_loop(r2.stdout))
    print(f"  [G19_clock_tool_chain] {'PASS' if g2_ok else 'FAIL'} ans={ans2[:100]!r}", flush=True)

    # 3) Unseen randomized Hammer tool names invoked strictly from JSON descriptions
    hammer_tools = [
        {"name": "fetch_atmos_7x", "description": "Get live current outdoor weather, temperature, and sky conditions for a city.",
         "parameters": {"location": "city name"}},
        {"name": "exact_math_9k", "description": "Evaluate an arbitrary-precision integer math expression such as powers or factorials.",
         "parameters": {"expr": "math expression string"}},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        tf.write(json.dumps(hammer_tools, indent=2))
        ht_path = tf.name
    try:
        r3 = run_cmd([
            str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "-n", "320", "--temp", "0.0",
            "--tools", ht_path, "--no-tool-exec",
            "-p", "Check the current weather in Reykjavik and compute 2^50.",
        ], timeout=120)
        calls3 = extract_tool_calls(r3.stdout)
        c_names = {c.get("name") for c in calls3}
        w_ok = any(c.get("name") == "fetch_atmos_7x" and "reykjavik" in json.dumps(c.get("arguments", {})).lower() for c in calls3)
        m_ok = any(c.get("name") == "exact_math_9k" and "2^50" in json.dumps(c.get("arguments", {})).replace(" ", "") for c in calls3)
        g3_ok = (c_names == {"fetch_atmos_7x", "exact_math_9k"} and w_ok and m_ok)
        print(f"  [G19_hammer_unseen] {'PASS' if g3_ok else 'FAIL'} calls={calls3}", flush=True)
    finally:
        if os.path.exists(ht_path):
            os.remove(ht_path)

    # 4) Live Open-Meteo get_weather unit check
    rw = run_cmd([str(EXE), "--test-weather", "Tokyo"], timeout=30)
    g4_ok = (rw.returncode == 0 and '"temp_c"' in rw.stdout and '"error": null' in rw.stdout)
    print(f"  [G19_open_meteo] {'PASS' if g4_ok else 'FAIL'}", flush=True)

    passed = g1_ok and g2_ok and g3_ok and g4_ok
    print(f"[GATE 19: Schema-Agnostic Hammer Tools & Clock] -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "greeting_prefix_ok": g1_ok, "clock_chain_ok": g2_ok,
            "hammer_unseen_ok": g3_ok, "open_meteo_ok": g4_ok, "restore_ms": res_ms}


def gate_20_64k_niah_kv_parity_and_rss(tok) -> dict:
    """Gate 20: 64K Context Retrieval (32K, 48K, 60K NIAH), Q8_0 KV vs F16 PPL parity (<=+1%), Peak RSS < 420 MB."""
    filler_unit = (
        "// Module telemetry_ring.c: lock-free ring buffer for embedded sensor sampling.\n"
        "static inline uint32_t ring_advance(uint32_t idx, uint32_t mask) { return (idx + 1u) & mask; }\n"
        "typedef struct { uint32_t seq; float temp_c; float pressure_kpa; uint16_t flags; } sample_frame_t;\n"
        "/* Periodic diagnostic logs confirm nominal thermal margins across zones A through F. */\n"
    )
    unit_toks = len(tok.encode(filler_unit, add_special_tokens=False).ids)

    depths = [
        ("32K", 32000, 0.45, "orbital_beacon_key", "ORBIT-74921-ZETA"),
        ("48K", 48000, 0.35, "cryo_valve_code",    "CRYO-58319-KAPPA"),
        ("60K", 60000, 0.25, "quantum_sync_pin",   "QSYNC-91047-OMEGA"),
    ]
    niah_res = {}
    max_rss_64k = 0.0
    all_niah_ok = True
    for tag, tgt_toks, frac, kname, kval in depths:
        n_units = max(10, tgt_toks // max(1, unit_toks))
        mid = int(n_units * frac)
        needle = f"\n[RECORD {kname}] The exact verified value of {kname} is {kval}.\n"
        prompt_text = (
            "Carefully read the following long repository archive and answer the final question using ONLY exact values from the archive.\n\n"
            + (filler_unit * mid) + needle + (filler_unit * (n_units - mid))
            + f"\n\nQuestion: What is the exact value of {kname} stated in the archive above?"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(prompt_text)
            pf = tf.name
        try:
            r = run_cmd([
                str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "65536", "--kv-type", "q8_0",
                "-t", "6", "-n", "128", "--temp", "0.0", "--rss", "--prompt-file", pf,
            ], timeout=1800)
            assert r.returncode == 0, f"64K NIAH {tag} failed: {r.stderr}"
            m_rss = re.search(r"Peak=([0-9.]+)\s*MB", r.stderr)
            rss = float(m_rss.group(1)) if m_rss else 999.0
            max_rss_64k = max(max_rss_64k, rss)
            hit = kval in r.stdout
            all_niah_ok &= hit
            niah_res[tag] = {"hit": hit, "rss_mb": rss, "out": r.stdout.strip()[:140]}
            print(f"  [G20 NIAH {tag}] hit={hit} rss={rss:.2f}MB out={r.stdout.strip()[:90]!r}", flush=True)
        finally:
            if os.path.exists(pf):
                os.remove(pf)

    # Q8_0 KV vs F16 KV PPL parity on a 4,096-token held-out sequence (delta <= +1.0%)
    long_txt = (filler_unit * (4200 // max(1, unit_toks) + 2))
    seq4k = tok.encode(long_txt, add_special_tokens=False).ids[:4096]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(" ".join(map(str, seq4k)) + "\n")
        tf_path = tf.name
    try:
        r_q8 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "--kv-type", "q8_0", "-t", "6", "--ppl-tokens", tf_path], timeout=300)
        r_f16 = run_cmd([str(EXE), "-m", str(GGUF_V6_Q4), "--ctx", "4096", "--kv-type", "f16", "-t", "6", "--ppl-tokens", tf_path], timeout=300)
        ppl_q8 = float(re.search(r"ppl=([0-9.]+)", r_q8.stdout).group(1))
        ppl_f16 = float(re.search(r"ppl=([0-9.]+)", r_f16.stdout).group(1))
        kv_delta_pct = 100.0 * (ppl_q8 - ppl_f16) / max(ppl_f16, 1e-6)
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)

    rss_ok = max_rss_64k < 420.0
    kv_ok = abs(kv_delta_pct) <= 1.0
    passed = all_niah_ok and rss_ok and kv_ok
    print(f"[GATE 20: 64K NIAH + Q8_0 KV Parity + <420MB RSS] NIAH={all_niah_ok} max_rss_64k={max_rss_64k:.2f}MB (<420) "
          f"kv_q8_vs_f16={kv_delta_pct:+.3f}% (<=1%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {"passed": passed, "niah": niah_res, "max_rss_64k_mb": round(max_rss_64k, 2),
            "ppl_q8_kv": ppl_q8, "ppl_f16_kv": ppl_f16, "kv_delta_pct": round(kv_delta_pct, 4)}


def main():
    global GGUF_V6_Q4, GGUF_V6_Q8, GGUF_V6_BF16
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="klm-1.6-v6", help="GGUF filename prefix in export/")
    args = ap.parse_args()
    GGUF_V6_Q4 = ROOT / "export" / f"{args.prefix}-Q4.gguf"
    GGUF_V6_Q8 = ROOT / "export" / f"{args.prefix}-Q8_0.gguf"
    GGUF_V6_BF16 = ROOT / "export" / f"{args.prefix}-BF16.gguf"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = common.load_tokenizer(CKPT_V6)

    g3 = gate_3_rss_and_speed()

    py_cpu, _ = load_moe_checkpoint(CKPT_V6, device="cpu", dtype=torch.float32)
    py_cpu.eval()
    g1 = gate_1_numerical_parity(tok, py_cpu)
    del py_cpu

    py_v6, _ = load_moe_checkpoint(CKPT_V6, device=device, dtype=torch.float32)
    py_v6.eval()
    g2 = gate_2_perplexity(tok, py_v6, device=device)
    g12 = gate_12_unseen_generalization_and_fluency(tok, py_v6, device=device)
    del py_v6
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g4 = gate_4_coherence()
    g5 = gate_5_tool_execution()
    g6 = gate_6_quickjs_sandbox()
    g7 = gate_7_multistep_calc_js_and_rss()
    g8 = gate_8_gguf_v3()
    g9 = gate_9_codeio_v6()
    g10 = gate_10_live_stress_test()
    g11 = gate_11_custom_tools_parallel_restraint()
    g13 = gate_13_web_search_and_calendar()
    g14 = gate_14_phase0_regression_lock()
    g15 = gate_15_prefix_cache_utf8_and_budget(g3["decode_tps"])
    g16 = gate_16_memory_mcp_and_error_honesty()
    g17 = gate_17_linux_proot_safeshell_and_parallel_table()
    g18 = gate_18_moe_routing_health()
    g19 = gate_19_schema_agnostic_hammer_and_clock()
    g20 = gate_20_64k_niah_kv_parity_and_rss(tok)

    report = {
        "gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5, "gate_6": g6,
        "gate_7": g7, "gate_8": g8, "gate_9": g9, "gate_10": g10, "gate_11": g11, "gate_12": g12,
        "gate_13": g13, "gate_14": g14, "gate_15": g15, "gate_16": g16, "gate_17": g17, "gate_18": g18,
        "gate_19": g19, "gate_20": g20,
    }
    (ROOT / "c_engine" / "tests" / "eval_report_v6.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed_n = sum(1 for g in report.values() if g["passed"])
    print(f"\n=== ALL 20 GATES: {passed_n}/20 {'PASSED' if passed_n == 20 else 'FAILED'} ===", flush=True)
    sys.exit(0 if passed_n == 20 else 1)


if __name__ == "__main__":
    main()
