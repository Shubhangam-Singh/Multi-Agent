from src.llm import ask, ask_json, extract_code
from src.executor import run_code

# 1. LLM text call
print("1.", ask("You are terse.", "Reply with exactly: LLM OK"))

# 2. LLM JSON call
out = ask_json("You output JSON.", 'Return {"status": "JSON OK"}')
print("2.", out)

# 3. Code extraction
code = extract_code("Here you go:\n```python\nprint('hi')\n```")
print("3. extracted:", repr(code))

# 4. Executor success
r = run_code("print(2 + 2)", "workspace")
print("4.", r)

# 5. Executor blocks danger
r = run_code("import os; os.system('ls')", "workspace")
print("5.", r)

# 6. Hardening check: even if the blocklist is bypassed via obfuscation,
# secrets are not present in the subprocess environment at all (defense
# in depth on top of the spec's blocklist-only approach — see NOTES.md).
obfuscated = (
    "import os\n"
    "mod = os\n"
    "d = getattr(mod, 'envi' + 'ron')\n"
    "print('GEMINI_API_KEY_present:', 'GEMINI_API_KEY' in d)\n"
)
r = run_code(obfuscated, "workspace")
print("6.", r)
