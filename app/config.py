from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values


ROLE_ENV_PREFIXES = {
    "background_researcher": "BACKGROUND",
    "planner": "PLANNER",
    "retriever": "RETRIEVER",
    "reader_distiller": "READER_DISTILLER",
    "analyst": "ANALYST",
    "writer": "WRITER",
}

SUPPORTED_PROVIDERS = {"deepseek", "openrouter", "volcengine", "aliyun"}
OPENROUTER_MODEL_ALIASES = {
    "deepseek-v4-flash": "deepseek/deepseek-v4-flash",
    "qwen3-235b-a22b-2507": "qwen/qwen3-235b-a22b-2507",
}

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 8000
DEFAULT_TIMEOUT = 360


@dataclass(slots=True)
class ModelSettings:
    provider: str
    model: str
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: int = DEFAULT_TIMEOUT
    api_key: str | None = None
    base_url: str | None = None


@dataclass(slots=True)
class AppConfig:
    default: ModelSettings
    role_overrides: dict[str, ModelSettings] = field(default_factory=dict)
    deepseek_api_key: str | None = None
    openrouter_api_key: str | None = None
    ark_api_key: str | None = None
    dashscope_api_key: str | None = None
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    jina_api_key: str | None = None
    tavily_api_key: str | None = None
    ncbi_api_key: str | None = None
    ncbi_email: str | None = None
    ncbi_tool: str = "multi_agent_research"
    max_retrieval_rounds: int = 2
    max_node_rewrites: int = 2
    max_node_no_admission_rounds: int = 1
    max_outline_refinement_rounds: int = 5
    compact_outline: bool = False
    max_tavily_calls_outline: int = 40
    max_tavily_calls_prewrite: int = 40
    max_tavily_calls_postwrite: int = 20
    tavily_results_per_query: int = 10
    admission_batch_candidate_limit: int = 1
    candidate_processing_concurrency: int = 5
    reader_distiller_input_char_limit: int = 24000
    jina_reader_enabled: bool = False
    save_retrieved_page_content: bool = False
    output_root: Path = Path("artifacts")
    offline_fallback: bool = True
    verbose_console: bool = False
    experiment_logging_enabled: bool = True
    model_price_snapshot_path: Path = Path("config/model_prices.json")

    def resolve_role(self, role: str) -> ModelSettings:
        base = self.default
        override = self.role_overrides.get(role)
        merged = ModelSettings(
            provider=override.provider if override and override.provider else base.provider,
            model=override.model if override and override.model else base.model,
            # Temperature, output budget, and timeout are intentionally global.
            temperature=base.temperature,
            max_tokens=base.max_tokens,
            timeout=base.timeout,
        )
        if merged.provider == "deepseek":
            merged.api_key = self.deepseek_api_key
        elif merged.provider == "openrouter":
            merged.api_key = self.openrouter_api_key
        elif merged.provider == "volcengine":
            merged.api_key = self.ark_api_key
        elif merged.provider == "aliyun":
            merged.api_key = self.dashscope_api_key
            merged.base_url = self.dashscope_base_url
        return merged

    def provider_snapshot(self) -> dict[str, Any]:
        return {
            "default": _settings_to_public_dict(self.default),
            "roles": {
                role: _settings_to_public_dict(self.resolve_role(role))
                for role in ROLE_ENV_PREFIXES
            },
            "offline_fallback": self.offline_fallback,
            "max_node_rewrites": self.max_node_rewrites,
            "max_node_no_admission_rounds": self.max_node_no_admission_rounds,
            "max_outline_refinement_rounds": self.max_outline_refinement_rounds,
            "compact_outline": self.compact_outline,
            "max_tavily_calls_outline": self.max_tavily_calls_outline,
            "max_tavily_calls_prewrite": self.max_tavily_calls_prewrite,
            "max_tavily_calls_postwrite": self.max_tavily_calls_postwrite,
            "tavily_results_per_query": self.tavily_results_per_query,
            "admission_batch_candidate_limit": self.admission_batch_candidate_limit,
            "candidate_processing_concurrency": self.candidate_processing_concurrency,
            "reader_distiller_input_char_limit": self.reader_distiller_input_char_limit,
            "jina_reader_enabled": self.jina_reader_enabled,
            "save_retrieved_page_content": self.save_retrieved_page_content,
            "retriever_outline_query_min": None,
            "retriever_outline_query_max": None,
            "selecturl_selected_limit": None,
            "pdf_hydration_enabled": False,
            "tavily_search_enabled": bool(self.tavily_api_key),
            "experiment_logging_enabled": self.experiment_logging_enabled,
            "model_price_snapshot_path": str(self.model_price_snapshot_path),
        }


def _default_model_for(provider: str) -> str:
    if provider == "aliyun":
        return "qwen-plus"
    if provider == "deepseek":
        return "deepseek-v4-flash"
    if provider == "openrouter":
        return "deepseek/deepseek-v4-flash"
    if provider == "volcengine":
        return "deepseek-v4-pro"
    raise ValueError(f"Unsupported provider: {provider}")


def _normalize_model(provider: str, model: str) -> str:
    normalized = str(model).strip()
    if provider == "openrouter":
        return OPENROUTER_MODEL_ALIASES.get(normalized, normalized)
    if provider == "volcengine":
        # Agent Plan uses the official short model IDs rather than OpenRouter-style names.
        if normalized.startswith("deepseek/"):
            return normalized.split("/", 1)[1]
    return normalized


def _project_env_path(env_file: str | Path | None = None) -> Path:
    if env_file is not None:
        return Path(env_file)
    return Path(__file__).resolve().parents[1] / ".env"


def _load_project_env(env_file: str | Path | None = None) -> dict[str, str]:
    path = _project_env_path(env_file)
    if not path.is_file():
        return {}
    return {
        str(key): str(value)
        for key, value in dotenv_values(path).items()
        if key and value is not None
    }


def _env_value(env: Mapping[str, str], name: str, default: Any = None) -> Any:
    project_value = env.get(name)
    if project_value is not None and str(project_value).strip() != "":
        return project_value
    system_value = os.environ.get(name)
    return default if system_value is None or str(system_value).strip() == "" else system_value


def _secret_value(env: Mapping[str, str], name: str) -> str | None:
    project_value = env.get(name)
    if project_value is not None and str(project_value).strip():
        return str(project_value).strip()
    system_value = os.environ.get(name)
    return str(system_value).strip() if system_value and str(system_value).strip() else None


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = _env_value(env, name, None)
    if value is None:
        return default
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def _read_role_override(
    role: str,
    default: ModelSettings,
    env: Mapping[str, str],
) -> ModelSettings | None:
    """Read only provider/model role overrides; numeric settings remain global."""
    prefix = ROLE_ENV_PREFIXES[role]
    role_provider = str(_env_value(env, f"{prefix}_PROVIDER", "")).strip()
    role_model = str(_env_value(env, f"{prefix}_MODEL", "")).strip()
    if not role_provider and not role_model:
        return None

    provider = (role_provider or default.provider).lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider for role {role}: {provider}")
    if role_model:
        model = _normalize_model(provider, role_model)
    elif provider != default.provider:
        model = _default_model_for(provider)
    else:
        model = default.model
    return ModelSettings(
        provider=provider,
        model=model,
        temperature=default.temperature,
        max_tokens=default.max_tokens,
        timeout=default.timeout,
    )


def _settings_to_public_dict(settings: ModelSettings) -> dict[str, Any]:
    public = asdict(settings)
    public["api_key"] = bool(settings.api_key)
    return public


def load_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: int | None = None,
    output_root: str | None = None,
    verbose_console: bool | None = None,
    compact_outline: bool | None = None,
    save_retrieved_page_content: bool | None = None,
    max_tavily_calls_prewrite: int | None = None,
    env_file: str | Path | None = None,
) -> AppConfig:
    """Load config with CLI > project .env > system environment > code defaults."""
    project_env = _load_project_env(env_file)

    env_default_provider = str(_env_value(project_env, "DEFAULT_PROVIDER", "openrouter")).strip().lower()
    default_provider = (provider or env_default_provider).strip().lower()
    if default_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{default_provider}'. Supported providers: {sorted(SUPPORTED_PROVIDERS)}"
        )

    if model and model.strip():
        selected_model = model
    elif provider is None or default_provider == env_default_provider:
        selected_model = str(_env_value(project_env, "DEFAULT_MODEL", _default_model_for(default_provider)))
    else:
        selected_model = _default_model_for(default_provider)

    default_settings = ModelSettings(
        provider=default_provider,
        model=_normalize_model(default_provider, selected_model),
        temperature=float(
            temperature if temperature is not None else _env_value(project_env, "DEFAULT_TEMPERATURE", DEFAULT_TEMPERATURE)
        ),
        max_tokens=int(
            max_tokens if max_tokens is not None else _env_value(project_env, "DEFAULT_MAX_TOKENS", DEFAULT_MAX_TOKENS)
        ),
        timeout=int(timeout if timeout is not None else _env_value(project_env, "DEFAULT_TIMEOUT", DEFAULT_TIMEOUT)),
    )

    # Explicit CLI provider/model settings are global and therefore take
    # precedence over role-level provider/model values from the project .env.
    if provider is not None or model is not None:
        role_overrides: dict[str, ModelSettings] = {}
    else:
        role_overrides = {
            role: override
            for role, override in (
                (role, _read_role_override(role, default_settings, project_env))
                for role in ROLE_ENV_PREFIXES
            )
            if override is not None
        }

    return AppConfig(
        default=default_settings,
        role_overrides=role_overrides,
        deepseek_api_key=_secret_value(project_env, "DEEPSEEK_API_KEY"),
        openrouter_api_key=_secret_value(project_env, "OPENROUTER_API_KEY"),
        ark_api_key=_secret_value(project_env, "ARK_API_KEY"),
        dashscope_api_key=_secret_value(project_env, "DASHSCOPE_API_KEY"),
        dashscope_base_url=str(_env_value(
            project_env, "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )).strip(),
        jina_api_key=_secret_value(project_env, "JINA_API_KEY"),
        tavily_api_key=_secret_value(project_env, "TAVILY_API_KEY"),
        ncbi_api_key=_secret_value(project_env, "NCBI_API_KEY"),
        ncbi_email=str(_env_value(project_env, "NCBI_EMAIL", "")).strip() or None,
        ncbi_tool=str(_env_value(project_env, "NCBI_TOOL", "multi_agent_research")).strip() or "multi_agent_research",
        # Deprecated compatibility field retained in state only; it no longer reads
        # environment configuration or controls retrieval termination.
        max_retrieval_rounds=2,
        max_node_rewrites=int(_env_value(project_env, "MAX_NODE_REWRITES", 2)),
        max_node_no_admission_rounds=int(_env_value(project_env, "MAX_NODE_NO_ADMISSION_ROUNDS", 1)),
        max_outline_refinement_rounds=int(_env_value(project_env, "MAX_OUTLINE_REFINEMENT_ROUNDS", 5)),
        compact_outline=(
            _env_bool(project_env, "COMPACT_OUTLINE", False)
            if compact_outline is None
            else bool(compact_outline)
        ),
        max_tavily_calls_outline=int(_env_value(project_env, "MAX_TAVILY_CALLS_OUTLINE", 40)),
        max_tavily_calls_prewrite=int(
            max_tavily_calls_prewrite
            if max_tavily_calls_prewrite is not None
            else _env_value(project_env, "MAX_TAVILY_CALLS_PREWRITE", 40)
        ),
        max_tavily_calls_postwrite=int(_env_value(project_env, "MAX_TAVILY_CALLS_POSTWRITE", 20)),
        # Outline WebWeaver retrieval uses exactly the top 10 Tavily results per query.
        tavily_results_per_query=10,
        # Legacy compatibility field. SelectURL now reviews all candidates for one retrieval intent per request.
        admission_batch_candidate_limit=1,
        candidate_processing_concurrency=max(
            1, min(5, int(_env_value(project_env, "CANDIDATE_PROCESSING_CONCURRENCY", 5)))
        ),
        reader_distiller_input_char_limit=max(1, int(_env_value(project_env, "READER_DISTILLER_INPUT_CHAR_LIMIT", 24000))),
        jina_reader_enabled=_env_bool(project_env, "JINA_READER_ENABLED", False),
        save_retrieved_page_content=(
            _env_bool(project_env, "SAVE_RETRIEVED_PAGE_CONTENT", False)
            if save_retrieved_page_content is None
            else bool(save_retrieved_page_content)
        ),
        output_root=Path(output_root) if output_root else Path(_env_value(project_env, "OUTPUT_ROOT", "artifacts")),
        offline_fallback=_env_bool(project_env, "OFFLINE_FALLBACK", True),
        verbose_console=_env_bool(project_env, "VERBOSE_CONSOLE", False) if verbose_console is None else bool(verbose_console),
        experiment_logging_enabled=_env_bool(project_env, "EXPERIMENT_LOGGING_ENABLED", True),
        model_price_snapshot_path=Path(
            _env_value(project_env, "MODEL_PRICE_SNAPSHOT_PATH", "config/model_prices.json")
        ),
    )
