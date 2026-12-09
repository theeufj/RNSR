"""Configuration for rnsr.

Validation thresholds trace to the design spec (docdb-rlm-design-spec.md)
§3.3, chunking to §3.4, coercion to §3.2, batching to §4.1, and search-ladder
bounds to §5. Query and run budgets are bounded by default; set a cap to 0
or select ``Settings.research()`` / ``RNSR_PROFILE=research`` for unlimited
research runs.

Environment variables (see .env.example) override defaults via
``Settings.from_env()``. Model roles resolve per provider in
``rnsr.llm.router``.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, get_type_hints

from dotenv import load_dotenv
from pydantic import TypeAdapter

_ENV_PREFIX = "RNSR_"


@dataclass
class Settings:
    # --- model roles (resolved to (provider, model) by rnsr.llm.router) ---
    provider: Literal["openai", "anthropic", "gemini", "auto"] = "auto"
    root_model: str = ""            # empty -> provider default
    sub_model: str = ""
    embed_model: str = ""
    vision_model: str = ""          # empty -> same as sub_model's provider default

    # --- query budgets (bounded by default; 0 disables a limit) ---
    max_root_iters: int = 32
    max_sub_calls: int = 128
    max_wall_s: float = 600.0
    max_spend_usd: float = 2.0
    sub_concurrency: int = 16
    cell_timeout_s: float = 120.0   # local cell work; uncapped queries exclude provider waits
    root_timeout_s: float = 120.0   # active provider call, excluding governor queue
    root_max_attempts: int = 3      # only for explicitly bounded queries; uncapped retries continue
    # Review source support before accepting DocDB finals. Unsupported drafts
    # receive evidence-specific repair instructions; zero query caps stay unlimited.
    # False retains the legacy lexical-only acceptance path for controlled studies.
    claim_review_enabled: bool = True
    # Circuit breaker for the review loop. Every rejected review sends the
    # draft back to the root for another full-context call, and a reviewer
    # that keeps returning the same objection to unchanged evidence can run
    # that cycle until the spend cap (seen live: 21 identical rejections,
    # $3 on one batch, for NOT_FOUND answers that were correct). The loop
    # finalises with the contested fields marked unresolved (low tier) after
    # `claim_review_max_stalls` resubmissions whose unsupported fields were
    # all already-adjudicated, unchanged claims, or after
    # `claim_review_max_rounds` rejected reviews in total. 0 disables a cap.
    claim_review_max_stalls: int = 1
    # Review, independent adjudication, then one more resubmission before the
    # contested field is returned flagged low: the minimum the stall detector
    # needs. Was 6; the extra rounds bought full-context root calls, not verdicts.
    claim_review_max_rounds: int = 3
    # Source-bound calculation limits per sandbox session; 0 = unlimited. An
    # aggregate certificate binds any number of rows in one record, so sums
    # over hundreds of invoices do not need an operand cap.
    calc_max_records: int = 0
    calc_max_operands: int = 0
    calc_max_sources: int = 0
    # How the claim reviewer treats a parent-verified certificate.
    # "skip": an aggregate whose selection SQL the parent executed is supported
    # without a model review (the predicate and rows are the evidence); a
    # certified classification count still gets one scope-only round, because
    # the vocabulary matching the question is something a reader must check.
    # "scope_only": every certificate gets the bounded scope round (the
    # reviewer may only contradict by naming a clause, row or missing category).
    # "full": legacy, the reviewer may withhold.
    claim_review_certificate_policy: str = "skip"
    # A numeric final that appears in no verified quotation and carries no
    # certificate is sent back once with instructions to bind it (or quote
    # the cell it was read from). Measured: replayable derivations on
    # FinanceBench numerics were 12/20 with the controller choosing freely.
    require_certificate_for_derived: bool = True
    # Auto-escalating search() skips the embedding rung when the corpus has
    # more chunks than this (0 = never skip); search(query, rung=4) still works.
    # Embedding every chunk of a large corpus cost thousands of provider
    # requests on workloads the controller had already answered relationally.
    embed_auto_max_chunks: int = 1000

    # --- run-level provider governance (rnsr.llm.governor) ---
    # Budgets above cap ONE query; these cap the run. 0 disables a limit.
    max_in_flight_requests: int = 8      # concurrent provider requests, all roles
    max_requests_per_minute: int = 120   # sliding-window RPM ceiling
    run_spend_ceiling_usd: float = 25.0  # aggregate USD before calls are refused

    # --- trajectory data protection (rnsr.harness.trajectory) ---
    # Trajectories quote client documents verbatim. 'full' keeps the complete
    # forensic record; 'redacted' replaces document-bearing values with a
    # length + digest; 'metadata' drops them. A Fernet key encrypts each line
    # at rest (needs the 'secure' extra).
    trajectory_content: Literal["full", "redacted", "metadata"] = "full"
    trajectory_key: str = field(default="", repr=False)
    trajectory_retention_days: float = 0.0    # 0 keeps trajectories forever

    # --- containment ---
    # Supplementary Python audit hook. OS isolation is always required,
    # including when this switch is disabled for guard debugging.
    sandbox_fs_guard: bool = True

    # --- ingestion validation (§3.3) ---
    table_confidence_threshold: float = 0.7
    arithmetic_rel_tol: float = 0.005   # 0.5%
    arithmetic_abs_tol: float = 1.0     # 1 unit
    prose_check_cells: int = 3          # k sampled numeric cells per table

    # --- table coercion (§3.2) ---
    coerce_threshold: float = 0.95      # >=95% of non-null cells must coerce

    # --- corpus health gate ---
    # Answering is refused (exit 2 / CorpusHealthError) when a finding is
    # error-severity unless allow_degraded is set. Untranscribed scans are
    # an error by default (max 0).
    health_min_validation_rate: float = 0.7
    health_max_untranscribed_pages: int = 0
    health_max_parse_failed_rate: float = 0.05
    allow_degraded: bool = False
    # auto: transcribe scanned pages when a vision-capable key is present
    # always: require a vision provider (fail if missing)
    # never: leave scans as visible gaps
    transcribe_scans: Literal["auto", "always", "never"] = "auto"

    # --- derived cell index (engine-poc-plan Stage 1) ---
    # Populates `cells` at ingest so rung-0 sweeps run one indexed scan
    # instead of LIKE over every t_* table. Off -> the legacy per-table
    # sweep path (also used automatically for artifacts without cells).
    cells_index: bool = True

    # --- chunking (§3.4) ---
    chunk_chars: int = 1500
    chunk_overlap: int = 200

    # --- sub-LM batching (§4.1) ---
    sub_call_char_budget: int = 200_000
    annotate_batch_size: int = 40

    # --- search ladder (§5) ---
    expansion_max_rounds: int = 3
    rescore_candidates: int = 4000      # int8 KNN pool rescored at fp32 (rung 4)
    # Rung-4 embeddings default-on once the corpus has this many documents
    # and an embed provider is configured. Tantivy/usearch/TOC stay behind
    # the replay parity gate (docs/search-contract.md; Phase 0 ledger).
    embed_auto_on_docs: int = 200

    # HTTP deployments are one authorization scope per process. Both are
    # required by create_app; the liveness endpoint alone is public.
    service_token: str = field(default="", repr=False)
    service_corpus_root: Path | None = None
    service_max_jobs: int = 200

    # --- routing ---
    # auto: route clean, small lookup workloads to lean REPL + parent quote
    # verification, reserving full DocDB certificates/review for computed,
    # scanned, tabular, or >100k-token workloads. 'docdb' or 'lean' pins mode.
    routing_mode: Literal["auto", "docdb", "lean"] = "auto"

    # --- misc ---
    llm_seed: int = 42
    run_dir: Path = field(default_factory=lambda: Path("runs"))
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for f in fields(self):
            value = TypeAdapter(hints[f.name]).validate_python(getattr(self, f.name))
            setattr(self, f.name, value)
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and (not math.isfinite(value) or value < 0)):
                raise ValueError(f"{f.name} must be finite and non-negative")
        for name in ("cell_timeout_s", "root_timeout_s", "root_max_attempts",
                     "sub_concurrency", "chunk_chars",
                     "sub_call_char_budget", "annotate_batch_size", "rescore_candidates",
                     "service_max_jobs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("chunk_overlap must be smaller than chunk_chars")
        for name in ("table_confidence_threshold", "coerce_threshold",
                     "health_min_validation_rate", "health_max_parse_failed_rate"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.claim_review_certificate_policy not in ("skip", "scope_only", "full"):
            raise ValueError("claim_review_certificate_policy must be 'skip', 'scope_only' or 'full'")

    @classmethod
    def research(cls, **overrides) -> Settings:
        """Unlimited query/run caps for interactive research and ablations.

        Individual provider calls and code cells still enforce per-operation
        timeouts. Explicit overrides remain authoritative.
        """
        values: dict[str, Any] = {
            "max_root_iters": 0,
            "max_sub_calls": 0,
            "max_wall_s": 0.0,
            "max_spend_usd": 0.0,
            "max_in_flight_requests": 24,
            "max_requests_per_minute": 0,
            "run_spend_ceiling_usd": 0.0,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def production(cls, **overrides) -> Settings:
        """A hardened deployment preset; explicit overrides remain authoritative.

        Builds on the bounded default caps with redacted trajectories retained
        for thirty days, JSON logging, and narrower service/sub concurrency.
        Encryption remains an explicit key-management choice.
        """
        values: dict[str, Any] = {
            "max_root_iters": 32,
            "max_sub_calls": 128,
            "max_wall_s": 600.0,
            "max_spend_usd": 2.0,
            "max_in_flight_requests": 8,
            "max_requests_per_minute": 120,
            "run_spend_ceiling_usd": 25.0,
            "sub_concurrency": 8,
            "trajectory_content": "redacted",
            "trajectory_retention_days": 30.0,
            "service_max_jobs": 50,
            "log_format": "json",
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None) -> Settings:
        """Build Settings from environment, loading .env if present.

        Fields map to RNSR_<UPPER_NAME> using their resolved type annotations.
        The default profile uses bounded query/run caps; ``RNSR_PROFILE=research``
        opts into unlimited caps, and ``RNSR_PROFILE=production`` adds redacted
        trajectories, retention, and JSON logging. Explicit ``RNSR_*`` values
        override the chosen profile. LLM_PROVIDER is deprecated and will be
        removed in version 2.0.
        """
        load_dotenv(dotenv_path or Path(".env"), override=False)
        kwargs: dict = {}
        hints = get_type_hints(cls)
        for f in fields(cls):
            raw = os.environ.get(_ENV_PREFIX + f.name.upper())
            if raw is None or raw == "":
                continue
            kwargs[f.name] = TypeAdapter(hints[f.name]).validate_python(raw)
        if "provider" not in kwargs:
            legacy = os.environ.get("LLM_PROVIDER")
            if legacy:
                warnings.warn("LLM_PROVIDER is deprecated; use RNSR_PROVIDER. "
                              "Compatibility ends in version 2.0.",
                              DeprecationWarning, stacklevel=2)
                kwargs["provider"] = legacy
        profile: str = TypeAdapter(Literal["default", "research", "production"]).validate_python(
            os.environ.get("RNSR_PROFILE") or "default")
        if profile == "production":
            return cls.production(**kwargs)
        if profile == "research":
            return cls.research(**kwargs)
        return cls(**kwargs)
