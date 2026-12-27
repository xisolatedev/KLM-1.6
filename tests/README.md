# Creating & Running Tools (`KLM-1.6-V4`)

`klm_v4` supports up to **64 registered tools** and up to **8 parallel tool calls** per turn. You can use the 5 built-in tools, load your own JSON tool definitions with `--tools`, or combine both.

---

## 1. Quick Start

Pass a comma-separated list to `--tools`:

```powershell
# Built-in tools only (big_calculator, run_javascript, run_command, read_file, http_get)
.\klm_v4.exe -m klm-1.6-v4-Q4.gguf --chat --tools builtin

# Custom tools only (OpenAI or flat JSON format)
.\klm_v4.exe -m klm-1.6-v4-Q4.gguf --chat --tools tests/custom_tools.json

# Built-in + multiple custom JSON files together (CPU or -cuda)
.\klm_v4.exe -m klm-1.6-v4-Q4.gguf -cuda --chat --tools builtin,tests/custom_tools.json,tests/sensor_tools.json
```

> Add `--auto-approve` to skip interactive `[y/N]` confirmation prompts when running shell-backed tools (leave it off for interactive safety).

---

## 2. Two Supported JSON Formats

Create a `.json` file containing a JSON array (`[...]`) of tool objects. `klm_v4` accepts **both** standard OpenAI tool schemas and a shorter flat schema:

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

> **Tip:** The compact format uses fewer prompt tokens while still giving `KLM-1.6-V4` clear parameter names and example values.

---

## 3. Connecting a Tool to a Local Command

By default, a JSON tool without a handler tells the model to emit a structured `<tool_call>` block (ideal for testing schemas or handling tool calls in your own app/orchestrator):

```xml
<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>
```

To make `klm_v4` run a local shell command automatically when the tool is called, add a `"command"` field:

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

- When triggered, `klm_v4` asks `Allow? [y/N]:` (unless `--auto-approve` is set), captures up to `4 KB` of `stdout`/`stderr`, and feeds `{"result": "...", "exit_code": 0}` back to the model.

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

## 6. Best Practices for Custom Tool Schemas

- **Use clear verb-noun names:** `get_weather`, `convert_currency`, `query_sensor` work better than vague names like `do_thing`.
- **Include 1–2 concrete examples in parameter descriptions:** e.g. `"3-letter currency code, e.g. 'USD'"` or `"one of: temperature, humidity, co2"`.
- **Keep tool outputs compact JSON:** Short key-value JSON results (e.g. `{"temp_c": 22, "condition": "sunny"}`) give the best reasoning accuracy in `KLM-1.6-V4`.

## Files in This Folder

- [`custom_tools.json`](./custom_tools.json) — OpenAI-format example (`get_weather`, `convert_currency`, `set_timer`)
- [`sensor_tools.json`](./sensor_tools.json) — Compact flat-format example (`query_sensor`)
- [`check_gates_v4.py`](./check_gates_v4.py) — Automated verification suite for V4 tool calling, parallel calls, and restraint
