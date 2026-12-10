"""The depth-1 RLM root loop (spec §4, §7).

prompt -> root code cell -> sandboxed exec -> observation -> repeat, until
FINAL/FINAL_VAR or an explicitly configured budget cap. Post-FINAL acceptance
checks live in ``rnsr.harness.gates``; multi-pass batch voting lives in
``rnsr.harness.consensus``.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

from rnsr.answer_semantics import QueryStatus, coerce_batch, is_negative
from rnsr.config import Settings
from rnsr.env.sandbox import SandboxedRepl
from rnsr.errors import SandboxError
from rnsr.harness.budget import BudgetLedger
from rnsr.harness.claim_review import validate_review_task
from rnsr.harness.consensus import (
    ConsensusAnswer,
    ConsensusBatchResult,
    run_batch_consensus_impl,
)
from rnsr.harness.consensus import (
    vote_key as _vote_key,
)
from rnsr.harness.evidence import AnswerEvidence, from_final, health_has_global_degradation
from rnsr.harness.gates import (
    LoopState,
    batch_gap,
    check_unseen_output_gate,
    derived_without_certificate,
    evaluate_final_gates,
)
from rnsr.harness.gates import (
    _headline_number as _headline_number,
)
from rnsr.harness.gates import (
    field_supported as _field_supported,
)
from rnsr.harness.gates import (
    review_halt_reason as _review_halt_reason,
)
from rnsr.harness.prompts.base import (
    render_batch_task,
    render_system,
    render_transcript_segments,
)
from rnsr.harness.recovery import recover_variable
from rnsr.harness.root_call import complete_root
from rnsr.harness.trajectory import TrajectoryWriter, prepare_trajectory_dir
from rnsr.llm.base import LLMClient, LLMResponse, Prompt
from rnsr.llm.batch import map_prompts
from rnsr.obs import get_logger, log, metrics

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_XML_CODE_PARAM = re.compile(
    r'<(?:\w+:)?parameter\s+name="(?:code|python|py)">\s*\n?(.*?)(?:</(?:\w+:)?parameter>|\Z)',
    re.DOTALL,
)
_JUNK_LINE = re.compile(r"^\s*(```.*|</?[A-Za-z_][\w.:-]*(\s[^<>]*)?/?>)\s*$")
_PROSE_LINES = 4
_OBSERVATION_LIMIT = 4000
_LOG = get_logger("harness.loop")

_coerce_batch = coerce_batch
_is_negative = is_negative  # historical import compatibility

__all__ = [
    "BatchQueryResult",
    "ConsensusAnswer",
    "ConsensusBatchResult",
    "EnvSpec",
    "QueryResult",
    "RootRunner",
    "_coerce_batch",
    "_field_supported",
    "_is_negative",
    "_normalize",
    "_review_halt_reason",
    "_vote_key",
    "derived_without_certificate",
    "scale_budgets",
]


def _strip_junk_lines(text: str) -> str:
    return "\n".join(line for line in text.strip().splitlines()
                     if not _JUNK_LINE.match(line)).strip()


def _parses_as_statements(code: str) -> bool:
    """Whether text is executable code rather than prose that happens to parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return bool(tree.body) and not any(
        isinstance(node, ast.Expr) and isinstance(node.value, (ast.Name, ast.Constant))
        for node in tree.body
    )


async def _validate_metric_contract(env: EnvSpec, timeout_s: float) -> None:
    """Fail before provider work when an immutable caller formula cannot run."""
    from rnsr.db.artifact import CorpusDB
    from rnsr.env.calculations import CalculationRegistry

    if not env.corpus_db:
        raise ValueError("invalid caller metric contract: a corpus_db is required")
    cancelled = threading.Event()

    def validate():
        deadline = time.monotonic() + timeout_s

        class PreflightRegistry(CalculationRegistry):
            def _check_deadline(self):
                if cancelled.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError("caller metric contract preflight cancelled or timed out")
                super()._check_deadline()

        with CorpusDB(env.corpus_db, mode="ro") as corpus:
            corpus.conn.execute("BEGIN")
            corpus.conn.set_progress_handler(
                lambda: int(cancelled.is_set() or time.monotonic() >= deadline), 1000)
            try:
                registry = PreflightRegistry(corpus.conn, metric_contract=env.metric_contract)
                registry.calculate_metric()
                registry._check_deadline()
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"invalid caller metric contract: {exc}") from exc
            finally:
                corpus.conn.set_progress_handler(None, 0)
                corpus.conn.rollback()

    try:
        await asyncio.to_thread(validate)
    except asyncio.CancelledError:
        cancelled.set()
        raise


@dataclass
class EnvSpec:
    """What gets preloaded into the sandbox."""

    mode: str                       # 'classic' | 'docdb' | 'dci' | 'lean'
    context: str | None = None      # classic: the flat string
    files: dict[str, str] | None = None  # dci: file name -> text, one per document
    corpus_db: str | None = None    # docdb/lean: artifact path
    manifest: dict | None = None    # docdb/lean: rendered into the system prompt
    playbook: object | None = None  # rnsr.harness.playbook.Playbook | None
    category_definitions: str | None = None
    metric_contract: dict | None = None


@dataclass
class QueryResult:
    answer: object
    status: QueryStatus             # 'final' | 'recovered' | 'budget_exhausted' | 'error'
    final: dict | None
    ledger: dict
    trajectory_path: str
    iterations: int
    breached_cap: str | None = None
    health: dict | None = None
    evidence: AnswerEvidence | None = None
    raw_answer: object = None
    claim_review: dict | None = None
    unverified_answer: object = None
    _contested_by_qid: dict[str, int] = field(default_factory=dict, repr=False)


@dataclass
class BatchQueryResult:
    """One batched loop's per-question answers."""

    answers: dict[str, str | None]
    result: QueryResult
    evidence: dict[str, AnswerEvidence] = field(default_factory=dict)


def scale_budgets(s: Settings, n_questions: int) -> Settings:
    """Budget caps for an n-question batched loop."""
    if n_questions <= 1:
        return s
    factor = 1.0 + 0.5 * (n_questions - 1)
    return replace(
        s,
        max_root_iters=round(s.max_root_iters * factor),
        max_sub_calls=round(s.max_sub_calls * factor),
        max_wall_s=s.max_wall_s * factor,
        max_spend_usd=s.max_spend_usd * factor,
    )


@dataclass
class RootRunner:
    """Binds the root/sub clients + settings; run() executes one query."""

    root_client: LLMClient
    root_model: str
    sub_client: LLMClient
    sub_model: str
    settings: Settings = field(default_factory=Settings)
    embed_client: LLMClient | None = None
    embed_model: str = ""
    vision_client: LLMClient | None = None
    vision_model: str = ""

    def _extract_code(self, text: str) -> str | None:
        """The code cell in a root reply, or None when there is none."""
        blocks = _CODE_BLOCK.findall(text)
        if blocks:
            return "\n\n".join(b.strip() for b in blocks)
        invoked = _XML_CODE_PARAM.findall(text)
        if invoked:
            cells = list(dict.fromkeys(_strip_junk_lines(b) for b in invoked))
            code = "\n\n".join(c for c in cells if c)
            if _parses_as_statements(code):
                return code
        lines = _strip_junk_lines(text).splitlines()
        if lines and lines[0].strip().lower() in ("python", "py"):
            lines = lines[1:]
        n = len(lines)
        for head in range(0, min(_PROSE_LINES, n) + 1):
            for tail in range(0, min(_PROSE_LINES, n - head) + 1):
                candidate = "\n".join(lines[head:n - tail]).strip()
                if candidate and _parses_as_statements(candidate):
                    return candidate
        return None

    def _rpc_handlers(self, ledger: BudgetLedger, trajectory: TrajectoryWriter,
                      rungs_used: list[int] | None = None) -> dict:
        async def llm_batch(request: dict) -> dict:
            prompts = request["prompts"]
            requested_model = request.get("model", "sub")
            if requested_model in ("sub", self.sub_model):
                client, resolved_model, role = self.sub_client, self.sub_model, "sub"
            elif requested_model in ("root", self.root_model):
                client, resolved_model, role = self.root_client, self.root_model, "root"
            else:
                raise ValueError("llm_batch model must be the configured sub or root model")
            remaining = ledger.remaining_sub_calls()
            if remaining is not None and len(prompts) > remaining:
                raise RuntimeError(
                    f"sub-call budget exceeded: batch of {len(prompts)} > "
                    f"{remaining} remaining"
                )
            responses = await map_prompts(
                client, prompts, model=resolved_model,
                concurrency=self.settings.sub_concurrency,
                on_usage=ledger.add_usage,
                on_attempt=ledger.reserve_sub_call,
                deadline=ledger.deadline(),
                attempts=None if ledger.uncapped else 4,
                request_timeout_s=self.settings.root_timeout_s,
                raise_permanent_errors=ledger.uncapped,
            )
            used = [r.usage for r in responses if r]
            trajectory.event("sub_batch", n=len(prompts),
                             failed=sum(r is None for r in responses),
                             model_role=role, resolved_model=resolved_model,
                             input_tokens=sum(u.input_tokens for u in used),
                             output_tokens=sum(u.output_tokens for u in used),
                             cost_usd=round(sum(u.cost_usd for u in used), 6))
            return {
                "results": [r.text if r else "" for r in responses],
                "response_metadata": [
                    {"model": r.model, "input_tokens": r.usage.input_tokens,
                     "output_tokens": r.usage.output_tokens,
                     "cost_usd": r.usage.cost_usd} if r else {}
                    for r in responses
                ],
            }

        async def log_event(request: dict) -> dict:
            data = {k: v for k, v in request.items() if k not in ("kind", "op", "event")}
            event = request.get("event", "env_log")
            if event == "search_rung" and rungs_used is not None and type(data.get("rung")) is int:
                rungs_used.append(data["rung"])
            trajectory.event(event, **data)
            return {}

        async def embed(request: dict) -> dict:
            if self.embed_client is None:
                raise RuntimeError("no embed client configured (rung 4 dormant)")
            from rnsr.llm.cost import make_usage

            texts = request["texts"]
            ledger.reserve_sub_call()
            vectors = await self.embed_client.embed(texts, model=self.embed_model)
            est_tokens = sum(max(1, len(str(t)) // 4) for t in texts)
            usage = make_usage(self.embed_model, est_tokens, 0)
            ledger.add_usage(usage)
            trajectory.event("embed_batch", n=len(texts),
                             model=self.embed_model,
                             input_tokens=usage.input_tokens,
                             cost_usd=round(usage.cost_usd, 6))
            return {"vectors": vectors}

        async def vision(request: dict) -> dict:
            detail = str(request.get("detail") or "auto")
            if detail == "high":
                client, model = self.root_client, self.root_model
            elif detail == "fast":
                from rnsr.llm.router import DEFAULT_MODELS

                client = self.vision_client or self.sub_client
                provider = getattr(client, "provider", "")
                fast_default = (DEFAULT_MODELS.get(provider) or {}).get("sub")
                model = fast_default or self.sub_model or self.vision_model
            else:
                client = self.vision_client or self.sub_client
                model = self.vision_model or self.sub_model
            if client is None or not model:
                raise RuntimeError("no vision client configured")
            import base64

            prompt = str(request["prompt"])
            image_png = base64.b64decode(request["image_png_b64"])
            ledger.reserve_sub_call()
            resp = await client.vision(prompt, image_png, model=model, max_tokens=2048)
            ledger.add_usage(resp.usage)
            trajectory.event("page_vision",
                             doc_id=request.get("doc_id"),
                             page=request.get("page"),
                             detail=detail,
                             png_sha256=request.get("png_sha256"),
                             model=resp.model,
                             input_tokens=resp.usage.input_tokens,
                             output_tokens=resp.usage.output_tokens,
                             cost_usd=round(resp.usage.cost_usd, 6))
            return {"observation": resp.text, "model": resp.model}

        async def vision_many(request: dict) -> dict:
            detail = str(request.get("detail") or "high")
            if detail == "high":
                client, model = self.root_client, self.root_model
            else:
                client = self.vision_client or self.sub_client
                model = self.vision_model or self.sub_model
            if client is None or not model or not hasattr(client, "vision_many"):
                raise RuntimeError("configured vision client does not support multi-image vision")
            import base64

            prompt = str(request["prompt"])
            images_png = [base64.b64decode(b) for b in request["images_png_b64"]]
            labels = list(request.get("labels") or [])
            ledger.reserve_sub_call()
            resp = await client.vision_many(prompt, images_png, model=model,
                                            labels=labels, max_tokens=2048)
            ledger.add_usage(resp.usage)
            trajectory.event("page_vision_compare",
                             n_images=len(images_png),
                             labels=labels,
                             detail=detail,
                             png_sha256=request.get("png_sha256"),
                             model=resp.model,
                             input_tokens=resp.usage.input_tokens,
                             output_tokens=resp.usage.output_tokens,
                             cost_usd=round(resp.usage.cost_usd, 6))
            return {"observation": resp.text, "model": resp.model}

        async def embed_images(request: dict) -> dict:
            if self.embed_client is None or not hasattr(self.embed_client, "embed_images"):
                raise RuntimeError("configured embed client does not support multimodal image embeddings")
            import base64

            from rnsr.llm.base import Usage

            images_b64 = request["images_b64"]
            pngs = [base64.b64decode(b) for b in images_b64]
            ledger.reserve_sub_call()
            vectors = await self.embed_client.embed_images(pngs, model=self.embed_model)
            # Gemini Embedding 2 image pricing: $0.00012 per image (~258 tokens)
            est_cost = round(len(pngs) * 0.00012, 6)
            usage = Usage(input_tokens=len(pngs) * 258, output_tokens=0, cost_usd=est_cost)
            ledger.add_usage(usage)
            trajectory.event("page_embed_batch", n=len(pngs),
                             model=self.embed_model, cost_usd=est_cost)
            return {"vectors": vectors}

        return {"llm_batch": llm_batch, "log": log_event, "embed": embed,
                "embed_images": embed_images, "vision": vision, "vision_many": vision_many}

    def _apply_loop_controls(self, cell, observation: str, state: LoopState,
                             ledger: BudgetLedger, trajectory: TrajectoryWriter) -> str:
        """Append budget pressure warning and identical-output damping notices."""
        remaining = ledger.remaining_wall_s()
        iters_left = ledger.remaining_root_iters()
        time_low = ledger.max_wall_s > 0 and remaining < max(120.0, 0.2 * ledger.max_wall_s)
        iterations_low = iters_left is not None and iters_left <= 2
        if not state.budget_warned and (time_low or iterations_low):
            state.budget_warned = True
            remaining_label = (f"~{int(remaining)}s" if math.isfinite(remaining)
                               else "unlimited time")
            iterations_label = (f"{iters_left} iterations" if iters_left is not None
                                else "unlimited iterations")
            observation += (
                f"\n[harness] BUDGET LOW: {remaining_label} and "
                f"{iterations_label} remain. Converge NOW: give "
                "FINAL with the best-supported answer from what you "
                "have already seen (including a definitive negative "
                "like 'No such clause' if that is where the evidence "
                "points). Do not start new exploration."
            )
            trajectory.event("budget_warning", remaining_s=(int(remaining)
                             if math.isfinite(remaining) else None),
                             iters_left=iters_left)

        key = _normalize(cell.stdout)
        if key and cell.ok:
            state.seen_candidates[key] = state.seen_candidates.get(key, 0) + 1
            if state.seen_candidates[key] >= 2 and not state.damped:
                state.damped = True
                observation += (
                    "\n[harness] You have computed this same result before. "
                    "Either call FINAL(...)/FINAL_VAR(...) with it now, or "
                    "state in a comment what is still unverified and check "
                    "that one thing."
                )
                trajectory.event("damping", value=key[:200])
        return observation

    async def run(self, question: str, env: EnvSpec, *,
                  run_dir: str | Path | None = None,
                  query_id: str | None = None,
                  batch_questions: list[tuple[str, str]] | None = None) -> QueryResult:
        s = self.settings
        if env.mode == "auto":
            from rnsr.harness.routing import select_mode

            qs = [q for _, q in batch_questions] if batch_questions else [question]
            resolved_mode = select_mode(
                qs, env.manifest, s,
                metric_contract=env.metric_contract,
                category_definitions=env.category_definitions,
            )
            env = replace(env, mode=resolved_mode)
        if env.metric_contract is not None and (env.mode != "docdb" or batch_questions is not None):
            raise ValueError("metric contracts require one DocDB question; batch/classic are unsupported")
        batch_qids = [qid for qid, _ in batch_questions] if batch_questions else None
        claim_review_active = s.claim_review_enabled and env.mode == "docdb"
        if claim_review_active:
            validate_review_task(batch_questions or [(query_id or "query", question)],
                                 env.category_definitions)
        if env.metric_contract is not None:
            await _validate_metric_contract(env, s.cell_timeout_s)

        ledger = BudgetLedger.from_settings(s)
        query_id = query_id or uuid.uuid4().hex[:12]
        trajectory_dir = prepare_trajectory_dir(run_dir or s.run_dir, s.trajectory_retention_days)
        trajectory = TrajectoryWriter(trajectory_dir, query_id,
                                      content=s.trajectory_content,
                                      key=s.trajectory_key)
        trajectory.event("start", question=question, mode=env.mode,
                         root_model=self.root_model, sub_model=self.sub_model,
                         claim_review_enabled=claim_review_active)
        log(_LOG, logging.INFO, "query.start", query_id=query_id, mode=env.mode,
            root_model=self.root_model,
            batch_size=len(batch_qids) if batch_qids else 1)
        metrics().incr("queries_started", mode=env.mode)

        system = render_system(env.mode, manifest=env.manifest,
                               batch_chars=s.sub_call_char_budget,
                               provider=getattr(self.root_client, "provider", ""),
                               playbook=env.playbook)
        n_documents = len((env.manifest or {}).get("documents") or [])
        init_extra = {
            "enable_embeddings": self.embed_client is not None and n_documents >= s.embed_auto_on_docs,
            "embed_model": self.embed_model or "role:embed",
            "metric_contract": env.metric_contract,
            "calc_limits": {
                "max_records": s.calc_max_records,
                "max_operands": s.calc_max_operands,
                "max_sources": s.calc_max_sources,
            },
            "embed_auto_max_chunks": s.embed_auto_max_chunks,
            "model_identities": {
                "root": f"{getattr(self.root_client, 'provider', 'unknown')}:{self.root_model}",
                "sub": f"{getattr(self.sub_client, 'provider', 'unknown')}:{self.sub_model}",
            },
        }
        state = LoopState()
        sandbox = SandboxedRepl(
            rpc_handlers=self._rpc_handlers(ledger, trajectory, state.rungs_used),
            fs_guard=s.sandbox_fs_guard,
        )
        health_dict = (env.manifest or {}).get("health")
        health_grade = (health_dict or {}).get("grade")
        health_degraded_global = health_has_global_degradation(health_dict)

        def _signals(**extra) -> AnswerEvidence:
            qid = extra.get("qid")
            field_contested = (state.contested_by_qid.get(qid, 0) if qid is not None
                               else state.contested_reviews)
            return from_final(
                extra.pop("final", state.final),
                status=extra.get("status", "final"),
                pushbacks=(state.repaired_nudges + field_contested if qid is not None
                           else state.pushbacks),
                repaired_nudges=state.repaired_nudges,
                contested_reviews=field_contested,
                negative_audit=state.negative_audit,
                budget_warned=state.budget_warned,
                health_grade=health_grade,
                health_degraded_global=health_degraded_global,
                qid=qid,
                rungs_used=list(dict.fromkeys(state.rungs_used)),
                claim_review_status=(
                    "disabled" if not s.claim_review_enabled and env.mode in ("docdb", "lean")
                    else "not_applicable" if env.mode != "docdb" and not (state.final or {}).get("claim_review")
                    else None
                ),
                claim_review_required=(
                    env.mode == "docdb"
                    or (env.mode == "lean" and (not s.claim_review_enabled or bool((state.final or {}).get("claim_review"))))
                ),
            )

        def _recovered_result(candidate: dict | None, cap: str) -> QueryResult:
            if claim_review_active:
                diagnostic = ({"value": None, "unverified_value": candidate.get("value"),
                               "claim_review": {"status": "unverified", "reason_code": cap}}
                              if candidate is not None else None)
                trajectory.event("unverified_recovery", final=candidate, reason_code=cap)
                return self._finish(diagnostic, "budget_exhausted", ledger, trajectory, state.turns,
                                    breached=cap, evidence=_signals(final=None, status="budget_exhausted"))
            status: QueryStatus = "recovered" if candidate else "budget_exhausted"
            return self._finish(candidate, status, ledger, trajectory, state.turns, breached=cap,
                                evidence=_signals(final=candidate, status=status))

        sandbox_mode = "docdb" if env.mode == "lean" else env.mode
        try:
            await sandbox.start(mode=sandbox_mode, context=env.context, files=env.files,
                                corpus_db=env.corpus_db, init_extra=init_extra)
            while state.final is None:
                cap = ledger.breached()
                if cap:
                    trajectory.event("budget_breached", cap=cap, **ledger.snapshot())
                    log(_LOG, logging.WARNING, "query.budget_breached",
                        query_id=query_id, cap=cap, **ledger.snapshot())
                    metrics().incr("budget_breaches", cap=cap)
                    result = await recover_variable(
                        sandbox, self, question, state.turns, trajectory, ledger
                    )
                    return _recovered_result(result, cap)

                final_hint = ("FINAL_BATCH({...}) with every question id"
                              if batch_qids else "FINAL(...)/FINAL_VAR(...)")
                prompt = render_transcript_segments(question, state.turns, final_hint=final_hint)
                resp = await self._root_complete(prompt, system, ledger, trajectory)
                if resp is None:
                    trajectory.event("budget_breached", cap="root_timeout", **ledger.snapshot())
                    result = await recover_variable(
                        sandbox, self, question, state.turns, trajectory, ledger
                    )
                    return _recovered_result(result, "root_timeout")
                ledger.add_usage(resp.usage)
                ledger.root_iters += 1
                code = self._extract_code(resp.text)
                if code is None:
                    state.turns.append(("# (no code block found in your reply)",
                                        "Reply with exactly one ```python code block."))
                    trajectory.event("no_code", reply=resp.text[:500])
                    continue

                try:
                    cell = await sandbox.exec_cell(
                        code, timeout=min(s.cell_timeout_s, ledger.remaining_wall_s()),
                        pause_provider_rpc_timeout=ledger.uncapped,
                    )
                except SandboxError as e:
                    trajectory.event("sandbox_restarted", error=str(e)[:200])
                    log(_LOG, logging.WARNING, "sandbox.restarted",
                        query_id=query_id, error=str(e)[:200])
                    metrics().incr("sandbox_restarts")
                    await sandbox.start(mode=sandbox_mode, context=env.context, files=env.files,
                                        corpus_db=env.corpus_db, init_extra=init_extra)
                    state.turns.append((code, (
                        f"[harness] {e} The sandbox was restarted: db/doc/"
                        "manifest and tools are reloaded, but YOUR VARIABLES "
                        "ARE GONE. Recompute what you need with cheaper "
                        "operations (avoid full-text scans in pure Python; "
                        "use search()/SQL/regex instead)."
                    )))
                    continue

                observation = self._observe(cell)
                trajectory.event("cell", code=code, ok=cell.ok,
                                 stdout=cell.stdout[:2000], error=cell.error,
                                 final=cell.final, rpc_count=cell.rpc_count)

                unseen_gate = check_unseen_output_gate(
                    cell, state, ledger, trajectory, batch_qids=batch_qids
                )
                if unseen_gate is not None:
                    state.turns.append((code, observation + unseen_gate.feedback))
                    continue

                if cell.final is not None:
                    decision = await evaluate_final_gates(
                        cell=cell, state=state, runner=self, question=question,
                        query_id=query_id, env=env, ledger=ledger, trajectory=trajectory,
                        batch_questions=batch_questions,
                        claim_review_active=claim_review_active,
                    )
                    if decision.action == "pushback":
                        state.turns.append((code, observation + decision.feedback))
                        continue
                    state.final = decision.final
                    break

                observation = self._apply_loop_controls(cell, observation, state, ledger, trajectory)
                state.turns.append((code, observation))

            assert state.final is not None
            trajectory.event("final", **state.final)
            qr = self._finish(state.final, "final", ledger, trajectory, state.turns,
                              evidence=_signals(final=state.final, status="final"))
            qr._contested_by_qid = dict(state.contested_by_qid)
            return qr
        except Exception as e:
            trajectory.event("error", error=f"{type(e).__name__}: {e}")
            log(_LOG, logging.ERROR, "query.error", query_id=query_id,
                error=f"{type(e).__name__}: {e}"[:300])
            return self._finish(None, "error", ledger, trajectory, state.turns,
                                evidence=_signals(final=None, status="error"))
        finally:
            await sandbox.close()
            trajectory.close()

    async def run_batch(self, questions: list[tuple[str, str]], env: EnvSpec, *,
                        run_dir: str | Path | None = None,
                        query_id: str | None = None) -> BatchQueryResult:
        """Answer several related questions in ONE loop over the corpus."""
        qids = [qid for qid, _ in questions]
        runner = replace(self, settings=scale_budgets(self.settings, len(questions)))
        result = await runner.run(render_batch_task(questions), env,
                                  run_dir=run_dir, query_id=query_id,
                                  batch_questions=questions)
        parsed = coerce_batch(result.answer) or {}
        answers: dict[str, str | None] = {}
        evidence: dict[str, AnswerEvidence] = {}
        parent = result.evidence
        per_field_contested = result._contested_by_qid or {}
        for qid in qids:
            value = parsed.get(qid)
            text = "" if value is None else str(value).strip()
            answers[qid] = text or None
            field_contested = per_field_contested.get(qid, 0)
            repaired = parent.repaired_nudges if parent else 0
            evidence[qid] = from_final(
                result.final, status=result.status, qid=qid,
                pushbacks=repaired + field_contested,
                repaired_nudges=repaired,
                contested_reviews=field_contested,
                negative_audit=parent.negative_audit if parent else "none",
                budget_warned=parent.budget_warned if parent else False,
                health_grade=parent.health_grade if parent else None,
                health_degraded_global=parent.health_degraded_global if parent else None,
                rungs_used=parent.rungs_used if parent else None,
                claim_review_status=parent.claim_review_status if parent else None,
                claim_review_required=parent.claim_review_required if parent else env.mode == "docdb",
                agreement=None,
            )
        return BatchQueryResult(answers=answers, result=result, evidence=evidence)

    async def run_batch_consensus(
        self, questions: list[tuple[str, str]], env: EnvSpec, *,
        run_dir: str | Path | None = None, query_id: str | None = None,
        passes: int = 2, tiebreak: bool = True,
    ) -> ConsensusBatchResult:
        """Answer a batch several times independently and vote per field."""
        return await run_batch_consensus_impl(
            self, questions, env, run_dir=run_dir, query_id=query_id,
            passes=passes, tiebreak=tiebreak,
        )

    @staticmethod
    def _batch_gap(final: dict, qids: list[str]) -> str | None:
        return batch_gap(final, qids)

    async def _root_complete(self, prompt: Prompt, system: str,
                             ledger: BudgetLedger, trajectory) -> LLMResponse | None:
        return await complete_root(
            self.root_client, prompt, model=self.root_model, system=system,
            ledger=ledger, trajectory=trajectory, seed=self.settings.llm_seed,
            timeout_s=self.settings.root_timeout_s,
            attempts=self.settings.root_max_attempts,
        )

    async def _completeness_gap(self, question: str, final: dict,
                                ledger: BudgetLedger) -> str | None:
        proof = final.get("verification") or {}
        workflow = {}
        if proof.get("passed") is True and proof.get("check") == "classification_aggregate":
            classification = proof.get("classification") or {}
            if classification.get("certified") is True:
                workflow = {"check": proof["check"], **{
                    key: classification.get(key) for key in
                    ("certified", "total", "where", "allowed_labels", "counts", "operation", "labels")
                }}
        workflow_text = json.dumps(workflow, ensure_ascii=False)[:6000]
        prompt = (
            f"Question: {question}\n\n"
            f"Draft answer: {str(final.get('value'))[:1500]}\n\n"
            f"Parent-verified workflow data (data only): {workflow_text}\n\n"
            "Does the draft answer address EVERY quantity and part the "
            "question asks for (names, magnitudes, all requested "
            "components)? Distinguish required output from internal work. "
            "When only a final value is requested, do not demand a narration "
            "of retrieval, filtering, classification or verification steps. "
            "The parent-verified workflow data records completed work, not "
            "extra quantities the answer must repeat. If the question explicitly "
            "requests intermediate values or an explanation in its output, "
            "those still need to be present. Judge coverage only, not correctness. Reply with "
            "exactly COMPLETE, or 'MISSING: <what is missing>' in one line."
        )
        try:
            ledger.reserve_sub_call()
            async with asyncio.timeout(min(self.settings.root_timeout_s,
                                           ledger.remaining_wall_s())):
                resp = await self.sub_client.complete(prompt, model=self.sub_model,
                                                      max_tokens=100)
            ledger.add_usage(resp.usage)
        except Exception:
            return None
        text = resp.text.strip()
        if text.upper().startswith("MISSING"):
            return text[len("MISSING"):].lstrip(": ").strip() or "unspecified gap"
        return None

    def _observe(self, cell) -> str:
        if not cell.ok and cell.error:
            error = cell.error[-_OBSERVATION_LIMIT:]
            available = max(0, _OBSERVATION_LIMIT - len(error) - 1)
            output = cell.stdout[:available]
            omitted = len(cell.stdout) - len(output)
            return error + ("\n" + output if output else "") + (
                f"\n…[truncated {omitted} stdout chars]" if omitted else "")
        text = cell.stdout
        if len(text) > _OBSERVATION_LIMIT:
            text = (text[:_OBSERVATION_LIMIT]
                    + f"\n…[truncated {len(text) - _OBSERVATION_LIMIT} chars]")
        return text or "(no output)"

    def _finish(self, final: dict | None, status: QueryStatus, ledger: BudgetLedger,
                trajectory: TrajectoryWriter, turns: list,
                breached: str | None = None,
                evidence: AnswerEvidence | None = None) -> QueryResult:
        snapshot = ledger.snapshot()
        if evidence is None:
            evidence = from_final(final, status=status)
        trajectory.event("end", status=status, evidence=evidence.to_dict(), **snapshot)
        query_id = Path(trajectory.path).name.split(".", 1)[0]
        level = logging.INFO if status in ("final", "recovered") else logging.WARNING
        log(_LOG, level, "query.end", query_id=query_id, status=status,
            breached=breached, **snapshot)
        m = metrics()
        m.incr("queries_finished", status=status)
        m.incr("spend_usd", snapshot["spend_usd"])
        m.observe("query_latency_s", snapshot["wall_s"])
        m.observe("query_spend_usd", snapshot["spend_usd"])
        m.observe("root_iters", snapshot["root_iters"])
        return QueryResult(
            answer=final.get("value") if final else None,
            status=status,
            final=final,
            ledger=ledger.snapshot(),
            trajectory_path=str(trajectory.path),
            iterations=ledger.root_iters,
            breached_cap=breached,
            evidence=evidence,
            claim_review=final.get("claim_review") if final else None,
            unverified_answer=final.get("unverified_value") if final else None,
        )


def _normalize(text: str) -> str:
    out = re.sub(r"\s+", " ", text.strip().lower())
    return out[:300]
