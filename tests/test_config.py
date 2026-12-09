"""Settings: uncapped queries, spec defaults, and env overrides."""

import pytest

from rnsr.config import Settings


def test_spec_defaults():
    s = Settings()
    # Query and run limits are bounded by default; opt into unlimited via Settings.research().
    assert s.max_root_iters == 32
    assert s.max_sub_calls == 128
    assert s.max_wall_s == 600.0
    assert s.max_spend_usd == 2.0
    assert s.max_in_flight_requests == 8
    assert s.max_requests_per_minute == 120
    assert s.run_spend_ceiling_usd == 25.0
    assert s.cell_timeout_s > 0
    assert s.root_timeout_s > 0
    assert s.sub_concurrency == 16
    assert s.trajectory_content == "full"
    assert s.log_format == "text"
    # §3.3 validation
    assert s.table_confidence_threshold == 0.7
    assert s.arithmetic_rel_tol == 0.005
    assert s.arithmetic_abs_tol == 1.0
    assert s.health_min_validation_rate == 0.7
    assert s.health_max_untranscribed_pages == 0
    assert s.transcribe_scans == "auto"
    assert s.allow_degraded is False
    # §3.2 / §3.4 / §4.1 / §5
    assert s.coerce_threshold == 0.95
    assert (s.chunk_chars, s.chunk_overlap) == (1500, 200)
    assert s.sub_call_char_budget == 200_000
    assert s.expansion_max_rounds == 3


def test_research_preset_is_uncapped():
    s = Settings.research()
    assert s.max_root_iters == 0
    assert s.max_sub_calls == 0
    assert s.max_wall_s == 0.0
    assert s.max_spend_usd == 0.0
    assert s.run_spend_ceiling_usd == 0.0
    assert s.max_requests_per_minute == 0
    assert s.trajectory_content == "full"


def test_research_env_profile(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNSR_PROFILE", "research")
    s = Settings.from_env()
    assert s.max_root_iters == 0 and s.max_spend_usd == 0.0 and s.run_spend_ceiling_usd == 0.0


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no stray .env pickup
    monkeypatch.setenv("RNSR_MAX_ROOT_ITERS", "5")
    monkeypatch.setenv("RNSR_MAX_SPEND_USD", "0.25")
    monkeypatch.setenv("RNSR_ROOT_MODEL", "claude-sonnet-4-6")
    s = Settings.from_env()
    assert s.max_root_iters == 5
    assert s.max_spend_usd == 0.25
    assert s.root_model == "claude-sonnet-4-6"


def test_explicit_dotenv_file(tmp_path):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("RNSR_MAX_ROOT_ITERS=7\n")
    assert Settings.from_env(dotenv_path).max_root_iters == 7


def test_legacy_provider_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RNSR_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.warns(DeprecationWarning, match="RNSR_PROVIDER"):
        assert Settings.from_env().provider == "gemini"


@pytest.mark.parametrize("field,value", [
    ("chunk_chars", 0), ("chunk_overlap", -1), ("chunk_overlap", 1500),
    ("sub_concurrency", 0), ("max_wall_s", -1), ("cell_timeout_s", -1),
    ("cell_timeout_s", 0), ("root_timeout_s", 0), ("root_max_attempts", 0),
    ("max_root_iters", -1), ("max_sub_calls", -1), ("max_spend_usd", -1),
    ("max_spend_usd", float("nan")), ("max_wall_s", float("inf")),
    ("coerce_threshold", 1.1), ("transcribe_scans", "typo"),
    ("log_format", "typo"), ("provider", "typo"),
])
def test_invalid_settings_rejected(field, value):
    with pytest.raises(ValueError):
        Settings(**{field: value})


def test_explicit_zero_query_caps_from_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for field in ("max_root_iters", "max_sub_calls", "max_wall_s", "max_spend_usd"):
        monkeypatch.setenv(f"RNSR_{field.upper()}", "0")
    settings = Settings.from_env()
    assert settings.max_root_iters == settings.max_sub_calls == 0
    assert settings.max_wall_s == settings.max_spend_usd == 0.0


def test_optional_path_and_boolean_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNSR_SERVICE_CORPUS_ROOT", str(tmp_path))
    monkeypatch.setenv("RNSR_SANDBOX_FS_GUARD", "false")
    settings = Settings.from_env()
    assert settings.service_corpus_root == tmp_path
    assert settings.sandbox_fs_guard is False
    monkeypatch.setenv("RNSR_SANDBOX_FS_GUARD", "typo")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_secret_settings_are_not_in_repr():
    settings = Settings(service_token="do-not-log", trajectory_key="secret-key")
    assert "do-not-log" not in repr(settings)
    assert "secret-key" not in repr(settings)


def test_production_preset_adds_hardening_over_bounded_defaults():
    settings = Settings.production()
    assert all(getattr(settings, name) > 0 for name in (
        "max_root_iters", "max_sub_calls", "max_wall_s", "max_spend_usd",
        "max_requests_per_minute", "run_spend_ceiling_usd"))
    assert settings.trajectory_content == "redacted"
    assert settings.trajectory_retention_days == 30
    assert settings.log_format == "json"
    assert settings.claim_review_enabled and not settings.allow_degraded
    assert Settings().max_spend_usd > 0 and Settings().trajectory_retention_days == 0
    assert Settings().trajectory_content == "full"
    assert Settings.research().max_spend_usd == 0.0


def test_production_env_profile_accepts_explicit_field_overrides(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNSR_PROFILE", "production")
    monkeypatch.setenv("RNSR_MAX_SPEND_USD", "0.75")
    monkeypatch.setenv("RNSR_MAX_WALL_S", "0")
    settings = Settings.from_env()
    assert settings.max_spend_usd == 0.75
    assert settings.max_wall_s == 0
    assert settings.max_sub_calls == Settings.production().max_sub_calls
    assert settings.trajectory_content == "redacted"
    assert Settings.production(max_sub_calls=9).max_sub_calls == 9


def test_unknown_env_profile_is_rejected(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RNSR_PROFILE", "prodution")
    with pytest.raises(ValueError):
        Settings.from_env()
