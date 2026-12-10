"""Parent-side sandbox: spawn the child REPL, exec cells, broker RPCs (§4).

The child never touches the network; tool stubs there RPC up to this
process, which owns provider traffic and the §7 concurrency semaphore via
the registered handlers. Wall-clock is enforced here with SIGKILL — a hung
cell kills the child, and the loop sees a SandboxError.

The child is spawned with a scrubbed environment (see _child_env): it
inherits only what the interpreter needs to start, so provider keys are
absent from the process that runs model-written code even before the
rnsr.env.fsguard audit hook denies it the filesystem.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sqlite3
import struct
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from rnsr.errors import PermanentProviderError, SandboxError

if TYPE_CHECKING:
    from pathlib import Path

    from rnsr.db.artifact import CorpusDB
    from rnsr.env.calculations import CalculationRegistry
    from rnsr.env.verify import Verifier

_PDFIUM_LOCK = threading.Lock()
_PAGE_EMBED_LOCKS: dict[str, threading.Lock] = {}
_PAGE_EMBED_LOCKS_GUARD = threading.Lock()

# op payload -> response body; e.g. {"op": "llm_batch", ...} -> {"results": [...]}
RpcHandler = Callable[[dict], Awaitable[dict]]

# Names the child interpreter needs to start and locate its packages.
# Everything else — API keys above all — is dropped: the child brokers
# every provider call through the parent and has no use for credentials.
_ENV_PASSTHROUGH = (
    "PATH", "VIRTUAL_ENV",
    "LANG", "LC_ALL", "LC_CTYPE",
    "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC",
)


def _child_env(scratch: str | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ENV_PASSTHROUGH}
    import rnsr

    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(rnsr.__file__))
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"   # no ~/.local packages on the import path
    if scratch:
        # The guard allows writes under the child's own temp dir, so that
        # dir must be exclusively the child's: pointing TMPDIR at a private
        # scratch keeps SQLite's journals working without also handing the
        # cell read access to every other process's temp files.
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = env["HOME"] = scratch
    return env


def _document_generation(conn, check=None) -> tuple:
    rows = []
    for row in conn.execute(
            "SELECT doc_id,sha256,content_sha256,ingested_at FROM documents ORDER BY doc_id"):
        if check is not None:
            check()
        rows.append(tuple(row))
    if check is not None:
        check()
    return tuple(rows)


@dataclass
class CellResult:
    ok: bool
    stdout: str = ""
    error: str | None = None
    final: dict | None = None       # {"value", "encoding", "is_var"} on FINAL/FINAL_VAR
    rpc_count: int = 0


@dataclass
class SandboxedRepl:
    """One persistent sandboxed Python session (namespace survives cells)."""

    rpc_handlers: dict[str, RpcHandler] = field(default_factory=dict)
    cpu_s: int = 300
    mem_bytes: int = 4 << 30
    fs_guard: bool = True
    _proc: asyncio.subprocess.Process | None = None
    _scratch: str | None = None
    _corpus: CorpusDB | None = None
    _verifier: Verifier | None = None
    _calculations: CalculationRegistry | None = None
    _page_views: dict[str, dict] = field(default_factory=dict)
    _init_options: dict = field(default_factory=dict)
    _source_generation: tuple = ()
    _source_identity: tuple = ()

    async def start(self, *, mode: str, context: str | None = None,
                    corpus_db: str | None = None, init_extra: dict | None = None,
                    files: dict[str, str] | None = None) -> None:
        if self._proc is not None:
            if self._proc.returncode is None:
                raise SandboxError("sandbox session is already running")
            await self.close()
            self._proc = None
        try:
            self._init_options = dict(init_extra or {})
            self._page_views = {}
            if mode != "docdb" and self._init_options.get("metric_contract") is not None:
                raise ValueError("metric contracts require a docdb session")
            if mode == "docdb":
                from pathlib import Path

                from rnsr.db.artifact import CorpusDB
                from rnsr.db.schema import validate_frozen
                from rnsr.env.calculations import CalculationRegistry
                from rnsr.env.lazydoc import LazyDoc
                from rnsr.env.verify import Verifier

                if not corpus_db:
                    raise ValueError("docdb mode requires corpus_db")
                corpus_db = str(Path(corpus_db).resolve())
                self._corpus = CorpusDB(corpus_db, mode="ro")
                validate_frozen(self._corpus.conn)
                self._verifier = Verifier(LazyDoc(self._corpus.conn))
                self._source_generation = _document_generation(self._corpus.conn)
                stat = self._corpus.path.stat()
                self._source_identity = (stat.st_dev, stat.st_ino)
                limits = self._init_options.get("calc_limits") or {}
                self._calculations = CalculationRegistry(
                    self._corpus.conn, metric_contract=self._init_options.get("metric_contract"),
                    **{k: int(v) for k, v in limits.items() if k in ("max_records", "max_operands", "max_sources")})
            if self._scratch is None:
                self._scratch = os.path.realpath(tempfile.mkdtemp(prefix="rnsr-sandbox-"))
            from rnsr.env.osguard import launch_command

            self._proc = await asyncio.create_subprocess_exec(
                *launch_command(self._scratch, corpus_db),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=_child_env(self._scratch),
                start_new_session=True,
            )
            init = {"op": "init", "mode": mode, "context": context, "corpus_db": corpus_db,
                    "files": files, "cpu_s": self.cpu_s, "mem_bytes": self.mem_bytes,
                    "fs_guard": self.fs_guard, **(init_extra or {})}
            result = await self._roundtrip(init, timeout=60.0)
            if not result.get("ok"):
                raise SandboxError(f"sandbox init failed: {result.get('error')}")
        except BaseException:
            await self.close()
            raise

    # --- protocol ----------------------------------------------------------

    def _send(self, msg: dict) -> None:
        assert self._proc and self._proc.stdin
        data = json.dumps(msg).encode()
        self._proc.stdin.write(struct.pack(">I", len(data)) + data)

    async def _recv(self) -> dict:
        assert self._proc and self._proc.stdout
        head = await self._proc.stdout.readexactly(4)
        (n,) = struct.unpack(">I", head)
        if n > 16 * 1024 * 1024:
            await self.kill()
            raise SandboxError("sandbox protocol frame exceeds 16 MiB")
        reply = json.loads((await self._proc.stdout.readexactly(n)).decode())
        if not isinstance(reply, dict):
            await self.kill()
            raise SandboxError("sandbox protocol frame must be an object")
        return reply

    async def _roundtrip(self, msg: dict, timeout: float, *, deadline: float | None = None,
                         pause_provider_rpc_timeout: bool = False) -> dict:
        """Serve a cell, bounding local work separately from provider waits.

        Uncapped queries may suspend the cell watchdog while a trusted
        provider/annotation handler runs. Those handlers must bound each
        provider request and propagate cancellation. Calculations and all
        other RPCs continue to share the local cell deadline.
        """
        deadline = time.monotonic() + timeout if deadline is None else deadline
        rpc_count = 0
        try:
            async with asyncio.timeout(max(0, deadline - time.monotonic())) as watchdog:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                self._send(msg)
                while True:
                    reply = await self._recv()
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    if reply.get("kind") == "rpc":
                        rpc_count += 1
                        if (pause_provider_rpc_timeout
                                and reply.get("op") in {"llm_batch", "annotate", "classify", "semantic_search", "page_vision", "page_vision_batch", "page_vision_region", "page_vision_compare", "search_pages"}):
                            remaining_local_s = deadline - time.monotonic()
                            if remaining_local_s <= 0:
                                raise TimeoutError
                            watchdog.reschedule(None)
                            await self._serve_rpc(reply)
                            # Provider wait does not consume local execution
                            # time, but a cheap/empty RPC must not replenish it.
                            deadline = time.monotonic() + remaining_local_s
                            watchdog.reschedule(
                                asyncio.get_running_loop().time() + remaining_local_s)
                        else:
                            await self._serve_rpc(reply, deadline=deadline)
                        continue
                    reply["_rpc_count"] = rpc_count
                    # Always replace any child-supplied value. Parent final
                    # verification shares the actual remaining local window.
                    reply["_deadline"] = deadline
                    return reply
        except (asyncio.CancelledError, PermanentProviderError):
            await self.kill()
            raise
        except TimeoutError:
            await self.kill()
            raise SandboxError(
                f"cell exceeded wall-clock limit ({timeout}s); sandbox killed"
            ) from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            await self.kill()
            raise SandboxError("sandbox sent an invalid protocol frame") from exc
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError) as e:
            await self.kill()
            raise SandboxError(f"sandbox died: {type(e).__name__}") from e

    async def _serve_rpc(self, request: dict, *, deadline: float | None = None) -> None:
        op = request.get("op", "")
        try:
            if op in {"annotate", "classify", "classification_counts"}:
                body = await self._annotate(request)
            elif op == "classification_final":
                body = await self._classification(request, deadline=deadline)
            elif op == "calculation":
                body = await self._calculation(request, deadline=deadline)
            elif op == "semantic_search":
                body = await self._semantic_search(request)
            elif op == "page_vision":
                body = await self._page_vision(request)
            elif op == "page_vision_batch":
                body = await self._page_vision_batch(request)
            elif op == "page_vision_region":
                body = await self._page_vision_region(request)
            elif op == "page_vision_compare":
                body = await self._page_vision_compare(request)
            elif op == "search_pages":
                body = await self._search_pages(request)
            else:
                handler = self.rpc_handlers.get(op)
                if handler is None:
                    self._send({"error": f"no handler for rpc op {op!r}"})
                    return
                body = await handler(request)
            self._send({"error": None, **body})
        except PermanentProviderError:
            # Authentication/configuration failures cannot be repaired by
            # model-written code; preserve them for the query's terminal error.
            raise
        except Exception as e:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("RPC exceeded cell wall-clock deadline") from e
            self._send({"error": f"{type(e).__name__}: {e}"})

    async def _page_vision(self, request: dict) -> dict:
        """Parent-rendered page-image inspection for charts, figures, diagrams,
        logos, and visual layouts. Keeps filesystem/network isolated from child."""
        if self._corpus is None:
            raise ValueError("view_page requires a docdb session")
        vision_handler = self.rpc_handlers.get("vision")
        if vision_handler is None:
            raise RuntimeError("no vision handler configured for view_page")
        doc_id = request.get("doc_id")
        page = request.get("page")
        prompt = request.get("prompt")
        detail = request.get("detail") or "auto"
        if detail not in ("auto", "fast", "high"):
            raise ValueError("view_page detail must be 'auto', 'fast', or 'high'")
        default_dpi = 220 if detail == "high" else 110 if detail == "fast" else 180
        dpi = default_dpi if request.get("dpi") is None else request.get("dpi")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("view_page requires a doc_id string")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError("view_page requires a positive 1-indexed page integer")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError("view_page requires a non-empty prompt (<= 2000 chars)")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not 72 <= dpi <= 250:
            raise ValueError("view_page dpi must be an integer between 72 and 250")
        if len(self._page_views) >= 64:
            raise ValueError("view_page session limit (64 page renders) reached")

        row = self._corpus.conn.execute(
            "SELECT source_path, n_pages FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown doc_id: {doc_id!r}")
        source_path_str, n_pages = row[0], int(row[1] or 0)
        if n_pages and page > n_pages:
            raise ValueError(f"page {page} exceeds document page count ({n_pages})")

        import base64
        import hashlib
        import io
        from pathlib import Path

        src = Path(source_path_str)
        if not src.exists():
            raise FileNotFoundError(f"source file for {doc_id!r} is unavailable on disk")

        def render_png() -> bytes:
            ext = src.suffix.lower()
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"):
                from PIL import Image

                img = Image.open(src).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return buf.getvalue()
            import pypdfium2 as pdfium

            # PDFium is not thread-safe; serialize C++ rendering while keeping
            # network vision calls fully parallel across pages and queries.
            with _PDFIUM_LOCK:
                pdf = pdfium.PdfDocument(str(src))
                try:
                    if page > len(pdf):
                        raise ValueError(f"page {page} exceeds PDF page count ({len(pdf)})")
                    bitmap = pdf[page - 1].render(scale=dpi / 72.0)
                    pil = bitmap.to_pil()
                finally:
                    pdf.close()
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            return buf.getvalue()

        png_bytes = await asyncio.to_thread(render_png)
        png_sha256 = hashlib.sha256(png_bytes).hexdigest()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        resp = await vision_handler({
            "op": "vision",
            "doc_id": doc_id,
            "page": page,
            "detail": detail,
            "png_sha256": png_sha256,
            "prompt": prompt.strip(),
            "image_png_b64": b64,
        })
        view_id = f"view_{len(self._page_views) + 1}"
        record = {
            "id": view_id,
            "doc_id": doc_id,
            "page": page,
            "dpi": dpi,
            "detail": detail,
            "png_sha256": png_sha256,
            "prompt": prompt.strip(),
            "observation": str(resp.get("observation") or ""),
            "model": str(resp.get("model") or ""),
        }
        self._page_views[view_id] = record
        return {"result": dict(record)}

    async def _page_vision_batch(self, request: dict) -> dict:
        """Parallel batched page vision over up to 24 pages of one document."""
        pages = request.get("pages")
        if (not isinstance(pages, list) or not 1 <= len(pages) <= 24
                or any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in pages)):
            raise ValueError("view_pages requires a list of 1-24 positive 1-indexed page numbers")
        if len(self._page_views) + len(pages) > 64:
            raise ValueError("view_pages would exceed the 64-page session render limit")
        sem = asyncio.Semaphore(6)

        async def one(p: int) -> dict:
            async with sem:
                res = await self._page_vision({
                    "doc_id": request.get("doc_id"),
                    "page": p,
                    "prompt": request.get("prompt"),
                    "dpi": request.get("dpi"),
                    "detail": request.get("detail") or "fast",
                })
                return res["result"]

        results = await asyncio.gather(*(one(p) for p in pages))
        return {"result": list(results)}

    def _lookup_figure_bbox(self, doc_id: str, page: int, fig_idx: int) -> tuple[float, float, float, float]:
        assert self._corpus is not None
        has_figs = bool(self._corpus.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='figures'"
        ).fetchone())
        if not has_figs:
            raise ValueError("this corpus has no extracted figures table; pass bbox=(x0,y0,x1,y1) instead")
        row = self._corpus.conn.execute(
            "SELECT x0, y0, x1, y1 FROM figures WHERE doc_id = ? AND page = ? AND fig_idx = ?",
            (doc_id, page, fig_idx),
        ).fetchone()
        if row is None:
            raise KeyError(f"no figure fig_idx={fig_idx} on {doc_id!r} page {page}")
        return (float(row[0]), float(row[1]), float(row[2]), float(row[3]))

    def _lookup_doc_source(self, doc_id: str, page: int) -> Path:
        assert self._corpus is not None
        from pathlib import Path

        row = self._corpus.conn.execute(
            "SELECT source_path, n_pages FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown doc_id: {doc_id!r}")
        source_path_str, n_pages = row[0], int(row[1] or 0)
        if n_pages and page > n_pages:
            raise ValueError(f"page {page} exceeds document page count ({n_pages})")
        src = Path(source_path_str)
        if not src.exists():
            raise FileNotFoundError(f"source file for {doc_id!r} is unavailable on disk")
        return src

    @staticmethod
    def _render_crop_png(
        src: Path,
        page: int,
        *,
        dpi: int,
        bbox: tuple[float, float, float, float] | None = None,
        pad: float = 0.03,
        grid: bool = False,
    ) -> bytes:
        import io

        ext = src.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"):
            from PIL import Image

            pil = Image.open(src).convert("RGB")
        else:
            import pypdfium2 as pdfium

            with _PDFIUM_LOCK:
                pdf = pdfium.PdfDocument(str(src))
                try:
                    if page > len(pdf):
                        raise ValueError(f"page {page} exceeds PDF page count ({len(pdf)})")
                    pil = pdf[page - 1].render(scale=dpi / 72.0).to_pil().convert("RGB")
                finally:
                    pdf.close()

        if bbox is not None:
            x0, y0, x1, y1 = bbox
            w, h = pil.size
            px0 = max(0, int(round(max(0.0, x0 - pad) * w)))
            py0 = max(0, int(round(max(0.0, y0 - pad) * h)))
            px1 = min(w, int(round(min(1.0, x1 + pad) * w)))
            py1 = min(h, int(round(min(1.0, y1 + pad) * h)))
            if px1 - px0 < 16 or py1 - py0 < 16:
                raise ValueError("requested crop region is too small")
            pil = pil.crop((px0, py0, px1, py1))

        if grid:
            from PIL import ImageDraw

            overlay = pil.convert("RGBA")
            draw = ImageDraw.Draw(overlay)
            gw, gh = overlay.size
            for step in range(1, 10):
                gx = int(round(gw * step / 10))
                gy = int(round(gh * step / 10))
                draw.line([(gx, 0), (gx, gh)], fill=(30, 144, 255, 75), width=1)
                draw.line([(0, gy), (gw, gy)], fill=(30, 144, 255, 75), width=1)
            pil = overlay.convert("RGB")

        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()

    async def _page_vision_region(self, request: dict) -> dict:
        """High-DPI cropped region inspection (from normalized bbox or figures fig_idx)."""
        if self._corpus is None:
            raise ValueError("view_region requires a docdb session")
        vision_handler = self.rpc_handlers.get("vision")
        if vision_handler is None:
            raise RuntimeError("no vision handler configured for view_region")
        doc_id = request.get("doc_id")
        page = request.get("page")
        prompt = request.get("prompt")
        bbox = request.get("bbox")
        fig_idx = request.get("fig_idx")
        detail = request.get("detail") or "high"
        dpi = 300 if request.get("dpi") is None else request.get("dpi")
        grid = bool(request.get("grid", False))
        pad_raw = request.get("pad")
        pad = 0.03 if pad_raw is None else float(pad_raw)
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("view_region requires a doc_id string")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError("view_region requires a positive 1-indexed page integer")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError("view_region requires a non-empty prompt (<= 2000 chars)")
        if detail not in ("auto", "fast", "high"):
            raise ValueError("view_region detail must be 'auto', 'fast', or 'high'")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not 100 <= dpi <= 360:
            raise ValueError("view_region dpi must be an integer between 100 and 360")
        if not 0.0 <= pad <= 0.15:
            raise ValueError("view_region pad must be between 0.0 and 0.15")
        if len(self._page_views) >= 64:
            raise ValueError("view_page session limit (64 page renders) reached")

        norm_bbox: tuple[float, float, float, float]
        if fig_idx is not None:
            if isinstance(fig_idx, bool) or not isinstance(fig_idx, int) or fig_idx < 1:
                raise ValueError("view_region fig_idx must be a positive integer")
            norm_bbox = self._lookup_figure_bbox(doc_id, page, fig_idx)
        elif bbox is not None:
            if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox)):
                raise ValueError("view_region bbox must be a 4-tuple (x0, y0, x1, y1) in [0, 1]")
            x0, y0, x1, y1 = (float(v) for v in bbox)
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError("view_region bbox coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
            norm_bbox = (x0, y0, x1, y1)
        else:
            raise ValueError("view_region requires either bbox=(x0,y0,x1,y1) or fig_idx=N")

        import base64
        import hashlib

        src = self._lookup_doc_source(doc_id, page)
        png_bytes = await asyncio.to_thread(
            self._render_crop_png, src, page, dpi=dpi, bbox=norm_bbox, pad=pad, grid=grid
        )
        png_sha256 = hashlib.sha256(png_bytes).hexdigest()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        resp = await vision_handler({
            "op": "vision",
            "doc_id": doc_id,
            "page": page,
            "detail": detail,
            "png_sha256": png_sha256,
            "prompt": prompt.strip(),
            "image_png_b64": b64,
        })
        view_id = f"view_{len(self._page_views) + 1}"
        record = {
            "id": view_id,
            "doc_id": doc_id,
            "page": page,
            "bbox": list(norm_bbox),
            "fig_idx": fig_idx,
            "dpi": dpi,
            "grid": grid,
            "detail": detail,
            "png_sha256": png_sha256,
            "prompt": prompt.strip(),
            "observation": str(resp.get("observation") or ""),
            "model": str(resp.get("model") or ""),
        }
        self._page_views[view_id] = record
        return {"result": dict(record)}

    async def _page_vision_compare(self, request: dict) -> dict:
        """Multi-image side-by-side vision over 2-6 pages or cropped regions."""
        if self._corpus is None:
            raise ValueError("compare_pages requires a docdb session")
        vision_many_handler = self.rpc_handlers.get("vision_many")
        if vision_many_handler is None:
            raise RuntimeError("no vision_many handler configured for compare_pages")
        items = request.get("items")
        prompt = request.get("prompt")
        detail = request.get("detail") or "high"
        dpi = 180 if request.get("dpi") is None else request.get("dpi")
        if not isinstance(items, list) or not 2 <= len(items) <= 6:
            raise ValueError("compare_pages requires 2-6 items")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError("compare_pages requires a non-empty prompt (<= 2000 chars)")
        if detail not in ("auto", "fast", "high"):
            raise ValueError("compare_pages detail must be 'auto', 'fast', or 'high'")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not 72 <= dpi <= 300:
            raise ValueError("compare_pages dpi must be an integer between 72 and 300")
        if len(self._page_views) >= 64:
            raise ValueError("view_page session limit (64 page renders) reached")

        import base64
        import hashlib

        specs: list[tuple[str, int, tuple[float, float, float, float] | None, str]] = []
        for idx, raw in enumerate(items, 1):
            if isinstance(raw, (list, tuple)) and len(raw) == 2:
                did, pg, bbox, fig_idx = raw[0], raw[1], None, None
            elif isinstance(raw, dict):
                did, pg = raw.get("doc_id"), raw.get("page")
                bbox, fig_idx = raw.get("bbox"), raw.get("fig_idx")
            else:
                raise ValueError("each compare_pages item must be (doc_id, page) or {doc_id, page[, bbox|fig_idx]}")
            if not isinstance(did, str) or not did or isinstance(pg, bool) or not isinstance(pg, int) or pg < 1:
                raise ValueError("invalid doc_id or page in compare_pages item")
            norm_bbox = None
            if fig_idx is not None:
                norm_bbox = self._lookup_figure_bbox(did, pg, int(fig_idx))
            elif bbox is not None:
                x0, y0, x1, y1 = (float(v) for v in bbox)
                if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                    raise ValueError("invalid bbox in compare_pages item")
                norm_bbox = (x0, y0, x1, y1)
            label = f"[Image {idx}: doc={did}, page={pg}" + (f", fig={fig_idx}]" if fig_idx else "]")
            specs.append((did, pg, norm_bbox, label))

        pngs = []
        digests = []
        for did, pg, norm_bbox, _label in specs:
            src = self._lookup_doc_source(did, pg)
            png = await asyncio.to_thread(
                self._render_crop_png, src, pg, dpi=dpi, bbox=norm_bbox, pad=0.03, grid=False
            )
            pngs.append(png)
            digests.append(hashlib.sha256(png).hexdigest())

        combined_sha = hashlib.sha256(":".join(digests).encode()).hexdigest()
        labels = [s[3] for s in specs]
        resp = await vision_many_handler({
            "op": "vision_many",
            "detail": detail,
            "labels": labels,
            "png_sha256": combined_sha,
            "prompt": prompt.strip(),
            "images_png_b64": [base64.b64encode(p).decode("ascii") for p in pngs],
        })
        view_id = f"view_{len(self._page_views) + 1}"
        record = {
            "id": view_id,
            "doc_id": specs[0][0],
            "page": specs[0][1],
            "pages": [{"doc_id": s[0], "page": s[1]} for s in specs],
            "dpi": dpi,
            "detail": detail,
            "png_sha256": combined_sha,
            "prompt": prompt.strip(),
            "observation": str(resp.get("observation") or ""),
            "model": str(resp.get("model") or ""),
        }
        self._page_views[view_id] = record
        return {"result": dict(record)}

    async def _search_pages(self, request: dict) -> dict:
        """Multimodal visual page retrieval backed by ``<corpus>.vec.db``."""
        if self._corpus is None:
            raise ValueError("search_pages requires a docdb session")
        embed_handler = self.rpc_handlers.get("embed")
        embed_img_handler = self.rpc_handlers.get("embed_images")
        if embed_handler is None or embed_img_handler is None:
            raise RuntimeError("search_pages requires a multimodal embed provider (e.g. gemini-embedding-2)")
        query = request.get("query")
        doc_id = request.get("doc_id")
        k = request.get("k", 5)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search_pages requires non-empty query text")
        if doc_id is not None and (not isinstance(doc_id, str) or not doc_id):
            raise ValueError("search_pages doc_id must be a non-empty string or None")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
            raise ValueError("search_pages k must be an integer between 1 and 50")

        import base64
        import concurrent.futures

        from rnsr.db.artifact import CorpusDB
        from rnsr.env.page_embeddings import PageEmbeddingStore

        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        corpus_path = self._corpus.path
        vec_path = corpus_path.with_suffix(".vec.db")
        model = str(self._init_options.get("embed_model") or "role:embed")

        def call_parent(payload: dict) -> dict:
            handler = embed_img_handler if payload["op"] == "embed_images" else embed_handler
            if cancelled.is_set():
                raise RuntimeError("search_pages cancelled")
            future: concurrent.futures.Future[dict[str, Any]] = asyncio.run_coroutine_threadsafe(
                cast(Any, handler(payload)), loop
            )
            while not cancelled.is_set():
                try:
                    return future.result(timeout=0.1)
                except concurrent.futures.TimeoutError:
                    pass
            future.cancel()
            raise RuntimeError("search_pages cancelled")

        def embed_images_sync(pngs: list[bytes]) -> list[list[float]]:
            b64s = [base64.b64encode(b).decode("ascii") for b in pngs]
            return call_parent({"op": "embed_images", "images_b64": b64s})["vectors"]

        def run():
            with _PAGE_EMBED_LOCKS_GUARD:
                vec_lock = _PAGE_EMBED_LOCKS.setdefault(str(vec_path), threading.Lock())
            with vec_lock, CorpusDB(corpus_path, mode="ro") as corpus:
                vec_conn = sqlite3.connect(str(vec_path))
                try:
                    vec_conn.execute("PRAGMA busy_timeout=30000")
                    vec_conn.execute("PRAGMA journal_mode=WAL")
                    store = PageEmbeddingStore(corpus.conn, vec_conn)
                    stats = store.ensure(
                        embed_images_sync, model, doc_id=doc_id, render_lock=_PDFIUM_LOCK
                    )
                    qvec = call_parent({"op": "embed", "texts": [query.strip()]})["vectors"][0]
                    hits = store.search(qvec, model=model, doc_id=doc_id, k=k)
                    return {"result": hits, "stats": stats}
                finally:
                    vec_conn.close()

        try:
            return await asyncio.to_thread(run)
        except BaseException:
            cancelled.set()
            raise

    async def _semantic_search(self, request: dict) -> dict:
        """Parent-owned rung-4 vector search backed by a persistent ``<corpus>.vec.db`` sidecar."""
        if self._corpus is None:
            raise ValueError("semantic search requires a docdb session")
        embed_handler = self.rpc_handlers.get("embed")
        if embed_handler is None:
            raise RuntimeError("no embed handler configured (rung 4 dormant)")
        query = request.get("query")
        k = request.get("k", 10)
        if not isinstance(query, str) or isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 1000:
            raise ValueError("semantic_search requires query text and 1 <= k <= 1000")

        import concurrent.futures
        import threading

        from rnsr.db.artifact import CorpusDB
        from rnsr.env.embeddings import EmbeddingStore

        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        corpus_path = self._corpus.path
        vec_path = corpus_path.with_suffix(".vec.db")
        model = str(self._init_options.get("embed_model") or "role:embed")
        rescore_pool = int(self._init_options.get("rescore_candidates") or 4000)

        def embed_sync(texts: list[str]) -> list[list[float]]:
            if cancelled.is_set():
                raise RuntimeError("semantic search cancelled")
            coro = cast(Any, embed_handler({"op": "embed", "texts": texts}))
            future: concurrent.futures.Future[dict[str, Any]] = asyncio.run_coroutine_threadsafe(
                coro, loop
            )
            while not cancelled.is_set():
                try:
                    return future.result(timeout=0.1)["vectors"]
                except concurrent.futures.TimeoutError:
                    pass
            future.cancel()
            raise RuntimeError("semantic search cancelled")

        def run():
            with CorpusDB(corpus_path, mode="ro") as corpus:
                vec_conn = sqlite3.connect(str(vec_path))
                try:
                    vec_conn.execute("PRAGMA busy_timeout=30000")
                    vec_conn.execute("PRAGMA journal_mode=WAL")
                    store = EmbeddingStore(corpus.conn, cache_conn=vec_conn,
                                           rescore_pool=rescore_pool)
                    stats = store.ensure(embed_sync, model=model)
                    qvec = embed_sync([query])[0]
                    scored = store.knn(qvec, k)
                    return {"scored": [[cid, score] for cid, score in scored], "stats": stats}
                finally:
                    vec_conn.close()

        try:
            return await asyncio.to_thread(run)
        except BaseException:
            cancelled.set()
            raise

    async def _annotate(self, request: dict) -> dict:
        """Trusted narrow writer; the child never receives a writable handle."""
        if self._corpus is None:
            raise ValueError("annotation requires a docdb session")
        import concurrent.futures
        import threading

        from rnsr.db.artifact import CorpusDB
        from rnsr.env.annotate import Annotator

        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        corpus_path = self._corpus.path

        def rpc(payload):
            handler = self.rpc_handlers.get(payload.get("op"))
            if handler is None:
                raise ValueError("annotation requires a configured llm_batch handler")
            if cancelled.is_set():
                raise RuntimeError("annotation cancelled")
            future: concurrent.futures.Future[dict[str, Any]] = asyncio.run_coroutine_threadsafe(
                cast(Any, handler(payload)), loop
            )
            while not cancelled.is_set():
                try:
                    return future.result(timeout=0.1)
                except concurrent.futures.TimeoutError:
                    pass
            future.cancel()
            raise RuntimeError("annotation cancelled")

        def apply():
            with CorpusDB(corpus_path, mode="rw") as corpus:
                corpus.conn.set_progress_handler(lambda: int(cancelled.is_set()), 1000)
                annotator = Annotator(
                    corpus.conn, rpc,
                    char_budget=self._init_options.get("sub_call_char_budget", 200_000),
                    default_batch_size=self._init_options.get("annotate_batch_size", 40),
                    model_identities=self._init_options.get('model_identities'),
                    cancelled=cancelled.is_set)
                if request.get('op') == 'classification_counts':
                    result = annotator.classification_counts(
                        request.get('table'), request.get('column'),
                        annotation_version=request.get('annotation_version'))
                else:
                    classify = request.get('op') == 'classify'
                    method = annotator.classify if classify else annotator.annotate
                    keys = ("table", "new_col", "prompt", "where", "batch_size",
                            "model", "force", "votes", "allowed_labels")
                    if classify:
                        keys += ('expected_count',)
                    result = method(**{key: request[key] for key in keys if key in request})
                return {"result": result}

        try:
            return await asyncio.to_thread(apply)
        except BaseException:
            cancelled.set()
            raise

    def _check_source(self) -> None:
        assert self._corpus is not None and self._calculations is not None
        stat = self._corpus.path.stat()
        if ((stat.st_dev, stat.st_ino) != self._source_identity or
                _document_generation(self._corpus.conn, self._calculations._check_deadline)
                != self._source_generation):
            raise ValueError("source changed; restart the sandbox session")

    async def _classification(self, request: dict, *, deadline: float | None = None) -> dict:
        if self._corpus is None or self._calculations is None:
            raise ValueError('classification aggregates require a docdb session')
        from rnsr.env.classification import classification_final

        if request.keys() - {'kind', 'op', 'table', 'column', 'operation', 'labels', 'annotation_version'}:
            raise ValueError('unsupported classification arguments; counts cannot be supplied')
        try:
            with self._calculations.deadline(deadline):
                self._corpus.conn.execute('BEGIN')
                self._check_source()
                answer, report = classification_final(self._corpus.conn, **{
                    key: request[key] for key in ('table', 'column', 'operation', 'labels', 'annotation_version')
                    if key in request},
                    cancelled=lambda: deadline is not None and time.monotonic() >= deadline)
                self._calculations._check_deadline()
                return {'result': {'answer': answer, 'verification': report}}
        finally:
            self._corpus.conn.rollback()

    async def _calculation(self, request: dict, *, deadline: float | None = None) -> dict:
        if self._corpus is None or self._calculations is None:
            raise ValueError("source calculations require a docdb session")
        action = request.get('action')
        actions: dict[str, tuple[Any, set[str]]] = {
            'source': (self._calculations.source_number,
                       {'table', 'rowid', 'column', 'unit_span', 'period_span'}),
            'source_text': (self._calculations.source_text_number,
                            {'doc_id', 'char_start', 'char_end', 'unit_span', 'period_span'}),
            'financial': (self._calculations.calculate_financial, {'metric', 'inputs', 'convention'}),
            'render': (self._calculations.resolve_finals, {'template', 'results', 'decimals'}),
            'compute': (self._calculations.calculate, {'operation', 'operand_ids'}),
            'scale_10': (self._calculations.scale_10, {'operand_id', 'power'}),
            'aggregate': (self._calculations.aggregate,
                          {'operation', 'rows', 'selection', 'selection_sql', 'column', 'text_spans'}),
            'get': (self._calculations.get, {'record_id'}),
            'metric': (self._calculations.calculate_metric, set()),
        }
        if not isinstance(action, str) or action not in actions:
            raise ValueError("unknown calculation action")
        fn, allowed = actions[action]
        arguments = {k: v for k, v in request.items() if k not in {'kind', 'op', 'action'}}
        if arguments.keys() - allowed:
            raise ValueError("unsupported calculation arguments; values cannot be supplied")
        try:
            with self._calculations.deadline(deadline):
                self._corpus.conn.execute('BEGIN')
                self._check_source()
                return {'result': fn(**arguments)}
        finally:
            # The progress handler is reset before rollback, even on timeout.
            self._corpus.conn.rollback()

    # --- public API ----------------------------------------------------------

    async def exec_cell(self, code: str, *, timeout: float = 120.0,
                        pause_provider_rpc_timeout: bool = False) -> CellResult:
        deadline = time.monotonic() + timeout
        reply = await self._roundtrip(
            {"op": "exec", "code": code}, timeout, deadline=deadline,
            pause_provider_rpc_timeout=pause_provider_rpc_timeout)
        deadline = reply.get("_deadline", deadline)
        final = reply.get("final")
        if final is not None and self._verifier is not None:
            assert self._corpus is not None and self._calculations is not None
            from rnsr.env.finalize import submitted_quotes, validate_final

            self._verifier.set_deadline(deadline)
            try:
                # Keep source generation and all reads on one SQLite snapshot;
                # trusted concurrent ingest must not invalidate cached evidence.
                with self._calculations.deadline(deadline):
                    self._corpus.conn.execute("BEGIN")
                    self._check_source()
                    value = final["value"]
                    report = final.get('verification')
                    if isinstance(report, dict) and report.get('check') == 'source_bound_calculation':
                        value, report = self._calculations.resolve_final(str(report.get('calculation_id') or ''), value)
                        final['value'], final['verification'] = value, report
                    elif isinstance(report, dict) and report.get('check') == 'source_bound_calculations':
                        actual, proof = self._calculations.resolve_finals(
                            cast(str, report.get('template')), cast(dict[str, str], report.get('results')),
                            decimals=report.get('decimals'))
                        if value != actual:
                            raise ValueError('answer differs from parent-rendered calculation values')
                        final['verification'] = proof
                    elif isinstance(report, dict) and report.get('check') == 'page_vision':
                        self._calculations.validate_legacy_final(value)
                        view_ids = report.get('view_ids')
                        if not isinstance(view_ids, list) or not 1 <= len(view_ids) <= 6:
                            raise ValueError('FINAL(views=...) requires 1-6 parent view_page ids')
                        verified_views = []
                        for vid in view_ids:
                            if not isinstance(vid, str) or vid not in self._page_views:
                                raise ValueError(f'unknown page vision id: {vid!r}')
                            verified_views.append(dict(self._page_views[vid]))
                        raw_quotes = report.get('quotes') or []
                        quote_results: list[dict] = []
                        if raw_quotes:
                            qrep = validate_final(value, raw_quotes, self._verifier)
                            quote_results = qrep.get('quotes') or []
                        final['verification'] = {
                            'passed': True,
                            'check': 'lexical_and_vision' if quote_results else 'page_vision',
                            'answer': str(value),
                            'quotes': quote_results,
                            'views': verified_views,
                        }
                    elif isinstance(report, dict) and report.get('check') == 'classification_aggregate':
                        from rnsr.env.classification import classification_final

                        self._calculations.validate_legacy_final(value)
                        actual, proof = classification_final(self._corpus.conn,
                            cast(str, report.get('table')), cast(str, report.get('column')),
                            cast(str, report.get('operation')),
                            report.get('labels'),
                            annotation_version=report.get('annotation_version'),
                            cancelled=lambda: time.monotonic() >= deadline)
                        if report.get('annotation_version') != proof['classification']['annotation_version']:
                            raise ValueError('classification annotation changed after the draft was computed')
                        if value != actual:
                            raise ValueError('answer differs from parent classification aggregate')
                        final['verification'] = proof
                    else:
                        batch = isinstance(value, dict)
                        abstention = self._calculations.validate_legacy_final(value)
                        calc_fields = {}
                        cls_fields = {}
                        if batch and isinstance(report, dict):
                            # Fields bound to a certificate or classification aggregate are
                            # resolved by the parent; only handles are taken from the child.
                            calc_fields = {q: item for q, item in report.items()
                                           if isinstance(item, dict) and (
                                               (item.get('check') == 'source_bound_calculation'
                                                and isinstance(item.get('calculation_id'), str))
                                               or (item.get('check') == 'source_bound_calculations'
                                                   and isinstance(item.get('template'), str)))}
                            cls_fields = {q: item for q, item in report.items()
                                          if isinstance(item, dict)
                                          and item.get('check') == 'classification_aggregate'}
                        quoted_value = ({q: v for q, v in value.items()
                                         if q not in calc_fields and q not in cls_fields}
                                        if batch else value)
                        if abstention is not None:
                            final["verification"] = abstention
                        else:
                            final["verification"] = (validate_final(
                                quoted_value, submitted_quotes(report, batch=True), self._verifier, batch=True)
                                if batch and quoted_value else {} if batch else validate_final(
                                    value, submitted_quotes(report), self._verifier))
                            for q, spec in calc_fields.items():
                                if spec.get('check') == 'source_bound_calculation':
                                    result = self._calculations.get(spec['calculation_id'])
                                    actual, proof = self._calculations.resolve_final(spec['calculation_id'], result['value'])
                                else:
                                    actual, proof = self._calculations.resolve_finals(
                                        spec['template'], cast(dict[str, str], spec.get('results')),
                                        decimals=spec.get('decimals'))
                                value[q] = actual
                                final["verification"][q] = proof
                            if cls_fields:
                                from rnsr.env.classification import classification_final

                                for q, spec in cls_fields.items():
                                    actual, proof = classification_final(
                                        self._corpus.conn,
                                        cast(str, spec.get('table')), cast(str, spec.get('column')),
                                        cast(str, spec.get('operation')), spec.get('labels'),
                                        annotation_version=spec.get('annotation_version'),
                                        cancelled=lambda: time.monotonic() >= deadline,
                                    )
                                    value[q] = actual
                                    final["verification"][q] = proof
                            if batch:
                                final["value"] = value
                    from rnsr.env.evidence import bind_table_evidence

                    final["verification"] = bind_table_evidence(
                        self._corpus.conn, final["verification"],
                        batch=isinstance(final["value"], dict),
                        check=self._calculations._check_deadline)
            except (TimeoutError, sqlite3.OperationalError) as exc:
                if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                    await self.kill()
                    raise SandboxError("source verification exceeded cell wall-clock deadline") from exc
                raise
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                return CellResult(ok=False, stdout=reply.get("stdout", ""),
                                  error=f"Parent final verification rejected: {exc}",
                                  rpc_count=reply.get("_rpc_count", 0))
            finally:
                self._corpus.conn.rollback()
                self._verifier.set_deadline(None)
        return CellResult(
            ok=reply.get("ok", False),
            stdout=reply.get("stdout", ""),
            error=reply.get("error"),
            final=final,
            rpc_count=reply.get("_rpc_count", 0),
        )

    async def vars(self) -> dict[str, dict]:
        reply = await self._roundtrip({"op": "vars"}, timeout=30.0)
        return reply.get("vars", {})

    async def kill(self) -> None:
        if self._proc and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._proc.pid, signal.SIGKILL)
            await self._proc.wait()

    async def close(self) -> None:
        self._calculations = None
        if self._proc and self._proc.returncode is None:
            try:
                self._send({"op": "shutdown"})
                async with asyncio.timeout(5):
                    await self._proc.wait()
            except Exception:
                await self.kill()
        if self._verifier is not None:
            self._verifier.close()
            self._verifier = None
        if self._corpus is not None:
            self._corpus.close()
            self._corpus = None
        if self._scratch:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    async def __aenter__(self) -> SandboxedRepl:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
