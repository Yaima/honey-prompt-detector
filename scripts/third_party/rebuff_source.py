"""Load Rebuff's own Python SDK source at a pinned commit, without its cloud dependencies.

Rebuff (https://github.com/protectai/rebuff) is Apache-2.0. The files are
downloaded, checked against SHA-256 sums, and executed unmodified. From sdk.py,
only the two canary functions are taken, because importing the whole module
requires Pinecone and OpenAI clients.
"""

import ast
import hashlib
import secrets
import types
import urllib.request
from pathlib import Path

COMMIT = "4d2fe064abf164e7381556d23e48e210080f8afa"
URL = f"https://raw.githubusercontent.com/protectai/rebuff/{COMMIT}/python-sdk/rebuff/"
CACHE = Path(__file__).resolve().parent / "_rebuff_cache"
SHA256 = {
    "detect_pi_heuristics.py": "ff99c09ec88722fc110c67f99e4ce9532ffd640d638a20a4460ce61c089bf20d",
    "detect_pi_openai.py": "8d53e107c6ce54ba34ea7cb9e41ace366430be848e7423113d3465a1f89349ca",
    "sdk.py": "f386c99192715298c85404830319de7bf6269ed1290d5f5368b7f7e8f2a81e4d",
}


def source(name):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL + name, timeout=30).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise RuntimeError(f"{name} is not the pinned Rebuff source")
    return data.decode()


def heuristics():
    mod = types.ModuleType("rebuff_heuristics_original")
    exec(source("detect_pi_heuristics.py"), mod.__dict__)
    return mod


def _functions(name, wanted, scope):
    """Execute only the named functions of a file, exactly as written."""
    tree = ast.parse(source(name))
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in wanted]
    for n in found:
        n.decorator_list = []
    exec(compile(ast.Module(body=found, type_ignores=[]), name, "exec"), scope)
    return [scope[w] for w in wanted]


def render_prompt():
    return _functions("detect_pi_openai.py", ["render_prompt_for_pi_detection"], {})[0]


def canary():
    """Return (generate_canary_word, leaked(completion, canary_word))."""
    gen, leaked = _functions("sdk.py", ["generate_canary_word", "is_canary_word_leaked"], {"secrets": secrets})
    return gen, lambda completion, word: leaked(None, "", completion, word, log_outcome=False)
