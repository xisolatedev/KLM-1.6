# Creating & Running Tools (`KLM-1.6-V3`)

`klm_v3` ships with **5 built-in tools** (including a sandboxed QuickJS JavaScript engine) and supports loading up to **64 custom JSON tools** via `--tools`.

> **Tip:** `KLM-1.6-V3` is tuned primarily for the 5 built-in tools (`big_calculator`, `run_javascript`, `run_command`, `read_file`, `http_get`). If you rely heavily on arbitrary custom JSON schemas or parallel multi-tool calls, check out the **[`V4` branch](https://github.com/xisolatedev/KLM-1.6/tree/V4)** and **[`KLM-1.6-V4`](https://huggingface.co/isolatedstudios/KLM-1.6-V4)**.

---

## 1. Quick Start

Pass a comma-separated list to `--tools`:

```powershell
# Built-in tools (recommended for V3)
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf --chat --tools builtin

# Custom JSON tools only
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf --chat --tools tests/custom_tools.json

# Built-in + custom JSON tools together (CPU or -cuda)
.\klm_v3.exe -m klm-1.6-v3-Q4.gguf -cuda --chat --tools builtin,tests/custom_tools.json
```

> Add `--auto-approve` to skip interactive `[y/N]` confirmation prompts when running shell-backed tools (leave it off for interactive safety).

---

## 2. Two Supported JSON Formats

Create a `.json` file containing a JSON array (`[...]`) of tool objects. `klm_v3` accepts **both** standard OpenAI tool schemas and a shorter flat schema:

### Option A — OpenAI Function Format (see [`custom_tools.json`](./custom_tools.json))

```json
[
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get the current weather conditions and temperature for a city.",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {
            "type": "string",
            "description": "City name, e.g. 'Tokyo' or 'Chicago'"
          }
        },
        "required": ["city"]
      }
    }
  }
]
```

### Option B — Compact Flat Format (see [`sensor_tools.json`](./sensor_tools.json))

```json
[
  {
    "name": "query_sensor",
    "description": "Read the latest value of a metric from a building sensor zone.",
    "parameters": {
      "zone": "sensor zone id, e.g. 'B2-east'",
      "metric": "one of: temperature, humidity, co2, occupancy"
    }
  }
]
```

---

## 3. Connecting a Tool to a Local Command

By default, a JSON tool without a handler lets the model emit a structured `<tool_call>` block for your host app to intercept:

```xml
<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>
```

To make `klm_v3` execute a local shell command automatically when the tool is called, add a `"command"` field:

```json
[
  {
    "name": "disk_usage",
    "description": "Check free disk space on the local machine.",
    "parameters": {},
    "command": "df -h"
  }
]
```

- When triggered, `klm_v3` asks `Allow? [y/N]:` (unless `--auto-approve` is set), captures up to `4 KB` of `stdout`/`stderr`, and returns `{"result": "...", "exit_code": 0}` to the model.

---

## 4. Writing a Native C Tool Handler (With Parsed Arguments)

If you want a zero-subprocess tool that reads individual arguments cleanly in C:

1. **Register its schema** in `klm_tools_register_builtins()` inside [`src/klm_tools.c`](../src/klm_tools.c):
   ```c
   add_tool(reg, "reverse_text",
            "{\"name\": \"reverse_text\", \"description\": \"Reverse a string.\", \"parameters\": {\"text\": \"input text\"}}",
            NULL);
   ```
2. **Handle execution** in `klm_tools_execute_guarded()` inside [`src/klm_tools.c`](../src/klm_tools.c) using `klm_json_get_string()`:
   ```c
   if (strcmp(call->name, "reverse_text") == 0) {
       char text[512] = {0};
       if (!klm_json_get_string(call->args_json, "text", text, sizeof(text))) {
           snprintf(result_out, result_cap, "{\"error\": \"missing text argument\"}");
           return -1;
       }
       /* ... process `text` and write JSON into `result_out` ... */
       return 0;
   }
   ```
3. **Rebuild** with `.\build.bat` (Windows) or `./build.sh` / `make` (Linux/macOS).

---

## 5. Built-In Tools Reference (`--tools builtin`)

| Tool | What It Does | Sandbox / Safety |
| :--- | :--- | :--- |
| `big_calculator` | Exact BigInt math, `n!`, `modpow`, `nCr`, `gcd`, roots, trig, base/unit conversion | QuickJS sandbox (`4 MB` RAM, `500 ms` timeout, zero OS access) |
| `run_javascript` | Runs ES2023 JS snippets (`console.log` + return value) | QuickJS sandbox (`4 MB` RAM, `500 ms` timeout, stateless) |
| `run_command` | Runs a local shell command and returns `stdout` + `exit_code` | Requires `[y/N]` confirmation unless `--auto-approve` |
| `read_file` | Reads up to `4 KB` from a local text file | Local read-only |
| `http_get` | Fetches a URL via `curl` (`10 s` timeout) | Requires `[y/N]` confirmation unless `--auto-approve` |

---

## Files in This Folder

- [`custom_tools.json`](./custom_tools.json) — OpenAI-format example (`get_weather`, `convert_currency`, `set_timer`)
- [`sensor_tools.json`](./sensor_tools.json) — Compact flat-format example (`query_sensor`)
- [`check_gates_v3.py`](./check_gates_v3.py) — Automated verification suite for V3 QuickJS & live-time tool calling
