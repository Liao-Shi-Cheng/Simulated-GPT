"""Local web demo for constrained poetry generation.

Run from the repository root:

    python demo/app.py
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoding.decode import (  # noqa: E402
    RandomLogitsModel,
    SmokeTokenizer,
    generate,
    load_checkpoint,
)
from prosody import PING, ZE, char_pingze, chars_in_group, check, top_groups  # noqa: E402


STATIC_DIR = Path(__file__).resolve().parent / "static"
PATTERN_LABELS = {
    "A": "仄起 · 首句不入韵",
    "B": "平起 · 首句入韵",
    "C": "平起 · 首句不入韵",
    "D": "仄起 · 首句入韵",
}

COMMON_POETRY_CHARS = (
    "山水风月日云天花春江秋夜林泉鸟舟客乡心人来去归望思愁影"
    "清明白青绿红黄寒暖长空高远流落飞回深静幽香芳草柳松竹梅"
    "兰雪霜露烟霞星辰海河湖楼阁门亭台城关路桥酒茶琴书剑衣裳"
    "歌声诗文章画梦情意时年古今新旧初薄暮朝晚昏晓光色声韵音"
    "天地万物一生千百里上中下东西南北前後后左外半满尽独相知"
    "闻见坐卧行立开合闻问笑啼吟咏赋赋题赠寄怀感伤欢离愁苦"
    "玉金珠丝罗锦绣华素淡浓微轻细重斜横断连有无是非真似如"
    "孤双群独满空满清浊高下长短远近高低明暗冷暖迟速生灭"
)


def _demo_characters() -> set[str]:
    """Use common poem characters plus candidates from high-frequency rhymes."""
    characters = {
        ch for ch in COMMON_POETRY_CHARS
        if char_pingze(ch) in {PING, ZE}
    }
    for group in top_groups(10):
        candidates = sorted(
            chars_in_group(group),
            key=lambda ch: (ord(ch) > 0x9FFF, ord(ch)),
        )
        characters.update(candidates[:36])
    return characters


SMOKE_TOKENIZER = SmokeTokenizer(_demo_characters())
ENGINE_LOCK = threading.Lock()


@dataclass(frozen=True)
class DemoEngine:
    model: object
    tokenizer: object
    kind: str
    label: str
    detail: str


ACTIVE_ENGINE = DemoEngine(
    model=RandomLogitsModel(SMOKE_TOKENIZER.vocab_size, seed=1338),
    tokenizer=SMOKE_TOKENIZER,
    kind="random-w1",
    label="随机模型",
    detail="W1 原型",
)


def build_generation(payload: dict, engine: DemoEngine | None = None) -> dict:
    """Validate one API request and return a JSON-safe generation result."""
    engine = engine or ACTIVE_ENGINE
    strategy = str(payload.get("strategy", "fixed"))
    if strategy not in {"fixed", "sample", "search"}:
        raise ValueError("strategy must be fixed, sample, or search")

    raw_first = payload.get("first")
    first = str(raw_first).upper() if raw_first else None
    if strategy == "fixed" and first not in PATTERN_LABELS:
        raise ValueError("first must be one of A, B, C, D")
    if first is not None and first not in PATTERN_LABELS:
        raise ValueError("first must be one of A, B, C, D")

    try:
        temperature = float(payload.get("temperature", 0.8))
        seed = int(payload.get("seed", 1337))
        rhyme_groups = int(payload.get("rhyme_groups", 10))
    except (TypeError, ValueError):
        raise ValueError("temperature, seed, and rhyme_groups must be numeric") from None
    if not 0.2 <= temperature <= 1.5:
        raise ValueError("temperature must be between 0.2 and 1.5")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be between 0 and 2^32 - 1")
    if not 1 <= rhyme_groups <= 30:
        raise ValueError("rhyme_groups must be between 1 and 30")

    if engine.kind == "random-w1":
        model = RandomLogitsModel(engine.tokenizer.vocab_size, seed=seed + 1)
    else:
        model = engine.model
    result = generate(
        model,
        engine.tokenizer,
        first=first,
        strategy=strategy,
        strict=True,
        temperature=temperature,
        max_line_retry=20,
        seed=seed,
        rhyme_groups=rhyme_groups,
    )
    verdict = check(result.poem, result.template, strict=True, allow_teao=False)
    masked_mean = (
        sum(result.masked_prob) / len(result.masked_prob)
        if result.masked_prob else 0.0
    )
    return {
        "poem": result.poem.splitlines(),
        "first": result.template.first,
        "pattern_label": PATTERN_LABELS[result.template.first],
        "template": list(result.template.lines),
        "rhyme_lines": list(result.template.rhyme_lines),
        "valid": verdict.ok,
        "errors": verdict.errors,
        "masked_prob": masked_mean,
        "line_retries": result.line_retries,
        "elapsed_ms": round(result.elapsed_seconds * 1000, 1),
        "seed": seed,
        "temperature": temperature,
        "strategy": result.strategy,
        "rhyme_group": result.rhyme_group,
        "candidate_count": result.candidate_count,
        "engine": engine.kind,
        "engine_label": engine.label,
        "engine_detail": engine.detail,
    }


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "PoemGPTDemo/0.1"

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "engine": ACTIVE_ENGINE.kind,
                    "engine_label": ACTIVE_ENGINE.label,
                    "engine_detail": ACTIVE_ENGINE.detail,
                }
            )
            return
        if path in {"", "/"}:
            self._send_file(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            relative = unquote(path.removeprefix("/static/"))
            requested = (STATIC_DIR / relative).resolve()
            if requested != STATIC_DIR and STATIC_DIR.resolve() in requested.parents:
                self._send_file(requested)
                return
        self._send_error(HTTPStatus.NOT_FOUND, "页面不存在")

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/generate":
            self._send_error(HTTPStatus.NOT_FOUND, "接口不存在")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 64 * 1024:
            self._send_error(HTTPStatus.BAD_REQUEST, "请求内容为空或过大")
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("请求必须是 JSON object")
            with ENGINE_LOCK:
                result = build_generation(payload, engine=ACTIVE_ENGINE)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(HTTPStatus.BAD_REQUEST, "请求不是合法 JSON")
            return
        except ValueError as error:
            self._send_error(HTTPStatus.BAD_REQUEST, str(error))
            return
        except Exception as error:
            self.log_error("generation failed: %s", error)
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "生成失败，请重试")
            return

        self._send_json(result)

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json({"ok": False, "error": message}, status)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_error(HTTPStatus.NOT_FOUND, "文件不存在")
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript", "application/json"
        }:
            content_type += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[demo] {self.address_string()} - {fmt % args}")


def _open_browser_later(url: str) -> None:
    timer = threading.Timer(0.5, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()


def main() -> None:
    global ACTIVE_ENGINE

    parser = argparse.ArgumentParser(description="Run the PoemGPT web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--ckpt", default=str(ROOT / "out" / "ckpt.pt"))
    parser.add_argument("--meta", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--random",
        action="store_true",
        help="use the W1 random model instead of A's checkpoint",
    )
    args = parser.parse_args()

    if not args.random:
        model, tokenizer = load_checkpoint(
            args.ckpt,
            meta_path=args.meta,
            device=args.device,
        )
        device_name = str(model.device)
        ACTIVE_ENGINE = DemoEngine(
            model=model,
            tokenizer=tokenizer,
            kind="checkpoint",
            label="Transformer 模型",
            detail=f"A checkpoint · {device_name}",
        )

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"PoemGPT demo: {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        _open_browser_later(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
