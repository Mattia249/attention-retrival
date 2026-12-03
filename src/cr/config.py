"""Configuration loading and validation.

One config per area (``configs/*.yaml``), loaded and validated here; every run
saves the resolved config in its record under ``runs/`` (docs/01 §Configuration).

Default numbers live **only** in ``docs/05-reference-numbers.md``: this module
introduces no default values — it only reads and validates them. Unknown keys raise
an error so a typo in a YAML file never goes unnoticed.

M0-S1-T1 acceptance::

    python -c "import cr; cr.config.load('configs')"   # prints resolved config
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_NAMES: tuple[str, ...] = ("backbone", "indexer", "index", "search", "train", "eval")

KNOWN_EXCLUDE: frozenset[str] = frozenset(
    {"bos", "template", "page_marker", "empty_line", "norm_outlier"}
)
QUANT_SCHEMES: frozenset[str] = frozenset({"int8_per_channel", "int4", "pq32x8", "centroid_1bit"})
KEY_NORMS: frozenset[str] = frozenset({"rmsnorm", "rmsnorm+l2"})
ACTIONS: frozenset[str] = frozenset({"relu", "linear"})
KEY_POSITIONS: frozenset[str] = frozenset({"nope", "rope"})
ATTN_IMPL: frozenset[str] = frozenset({"flash_attention_2", "sdpa", "eager"})
DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})
ABLATION_LAYERS: frozenset[int] = frozenset({8, 12, 16})
STAGE2_MASKS: frozenset[str] = frozenset({"causal", "blockrank"})
STAGE2_ORDERS: frozenset[str] = frozenset({"best_near_question", "random"})


class ConfigError(RuntimeError):
    """Missing config, unknown key, or out-of-domain value."""


# ----------------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionCfg:
    enabled: bool
    tokens_per_page: tuple[int, int]


@dataclass(frozen=True)
class AttentionFactsCfg:
    """Model facts measured in checks V1 and V3 (not design choices)."""

    head_dim: int
    n_query_heads: int
    n_kv_heads: int
    o_proj_in: int
    partial_rotary_factor: float
    rope_rotated_channels: int
    output_gate: bool
    qkv_fused_gate: bool
    norm_weight_one_plus: bool
    q_norm_on_head_dim: bool
    verified_in: str

    @property
    def gqa_groups(self) -> int:
        """Q head ``h`` uses KV head ``h // gqa_groups`` (M1-S4-T1)."""
        return self.n_query_heads // self.n_kv_heads


@dataclass(frozen=True)
class BackboneCfg:
    model: str
    revision: str
    layer: int
    dtype: str
    attn_impl: str
    max_tokens_per_pass: int
    long_doc_window: int
    long_doc_overlap: int
    hidden_size: int
    layers_attr: str
    layers_attr_multimodal: str
    vision_tower: str
    full_attention_layers: tuple[int, ...]
    attention: AttentionFactsCfg
    vision: VisionCfg


@dataclass(frozen=True)
class ProvisionalCfg:
    layer: int | None = None
    kv_head: int | None = None
    use_rope_keys: bool = False


@dataclass(frozen=True)
class IndexerCfg:
    query_heads: int
    dim: int
    key_norm: str
    activation: str
    key_mlp: bool
    position: str
    provisional: ProvisionalCfg = field(default_factory=ProvisionalCfg)


@dataclass(frozen=True)
class IndexCfg:
    quant: str
    calibration_tokens: int
    exclude: tuple[str, ...]
    max_tokens_per_shard: int
    tokens_per_shard_target: int
    keep_hidden_states: bool
    hidden_layers: tuple[int, ...]


@dataclass(frozen=True)
class QueryCfg:
    template: str
    max_vectors: int


@dataclass(frozen=True)
class Stage1Cfg:
    smoothing_width: int
    n_windows: int
    window_tokens: int
    chunk_tokens: int


@dataclass(frozen=True)
class FusionCfg:
    rrf_k: int
    cap: int


@dataclass(frozen=True)
class Stage15Cfg:
    enabled: bool
    n_out: int


@dataclass(frozen=True)
class Stage2Cfg:
    mask: str
    icr: bool
    null_query: str
    order: str


@dataclass(frozen=True)
class MultihopCfg:
    max_hops: int
    beam: int
    new_vectors_per_chain: int
    stage2_cap: int
    alpha: float | None = None


@dataclass(frozen=True)
class LexicalCfg:
    block_window_tokens: int


@dataclass(frozen=True)
class SearchCfg:
    query: QueryCfg
    stage1: Stage1Cfg
    fusion: FusionCfg
    stage15: Stage15Cfg
    stage2: Stage2Cfg
    multihop: MultihopCfg
    lexical: LexicalCfg


@dataclass(frozen=True)
class TeacherCfg:
    topk: int
    length_mix: dict[str, float]
    length_tokens: dict[str, int]
    calibrated_mass_min: float
    mixed_ratio: float
    head_selection: int


@dataclass(frozen=True)
class NegativesCfg:
    from_stage1: int
    min_document_gap: int


@dataclass(frozen=True)
class SynthCfg:
    target_pairs: int
    min_pairs: int
    ngram_overlap_max: float


@dataclass(frozen=True)
class TrainCfg:
    loss: str
    lambda_kl: float
    optimizer: str
    lr: float
    weight_decay: float
    epochs: int
    seed: int
    teacher: TeacherCfg
    negatives: NegativesCfg
    synth: SynthCfg


@dataclass(frozen=True)
class SetsCfg:
    real: str
    dev_synth: str
    splits_file: str
    corpora_dir: str


@dataclass(frozen=True)
class BootstrapCfg:
    n: int
    seed: int
    margin_points: float


@dataclass(frozen=True)
class LatencyCfg:
    n_queries: int
    warmup: int
    devices: tuple[str, ...]


@dataclass(frozen=True)
class BaselinesCfg:
    chunk_tokens: int
    chunk_overlap: int
    reranker_top: int
    late_chunking_model: str
    late_chunking_context: int
    multivector_model: str
    embedder_model: str
    reranker_model: str


@dataclass(frozen=True)
class CorporaCfg:
    nested_sizes: tuple[int, ...]


@dataclass(frozen=True)
class EvalCfg:
    budgets_tokens: tuple[int, ...]
    budget_default: int
    multihop_budget: int
    figure_budget_pages: int
    coverage_min: float
    sets: SetsCfg
    bootstrap: BootstrapCfg
    latency: LatencyCfg
    baselines: BaselinesCfg
    corpora: CorporaCfg


@dataclass(frozen=True)
class ResolvedConfig:
    """Complete validated config: saved by every run inside its record."""

    backbone: BackboneCfg
    indexer: IndexerCfg
    index: IndexCfg
    search: SearchCfg
    train: TrainCfg
    eval: EvalCfg
    source_dir: str = "configs"

    # --- utilities ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def describe(self) -> str:
        """YAML representation of the resolved config."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def dump(self, path: str | Path) -> Path:
        """Write the resolved config (run rule: ``runs/<run>/config.yaml``)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.describe(), encoding="utf-8")
        return path

    @property
    def L(self) -> int:
        """Layer L of the truncated backbone."""
        return self.backbone.layer

    @property
    def full_attention_layers_upto_L(self) -> tuple[int, ...]:
        """0-based indices of full-attention layers below L (L is 1-based)."""
        return tuple(lay for lay in self.backbone.full_attention_layers if lay < self.L)


# ----------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------

_SECTIONS: dict[str, type] = {
    "backbone": BackboneCfg,
    "indexer": IndexerCfg,
    "index": IndexCfg,
    "search": SearchCfg,
    "train": TrainCfg,
    "eval": EvalCfg,
}


def _check_scalar(value: Any, hint: Any, where: str) -> None:
    """Minimal scalar type checks (domain rules live in ``validate``)."""
    origin = typing.get_origin(hint)
    if origin is not None:  # union, tuple, dict, list: checked during build
        return
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
    elif hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
    elif hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
    elif hint is bool and not isinstance(value, bool):
        raise ConfigError(f"{where}: expected true/false, got {value!r}")


def _build(cls: type, data: Any, where: str) -> Any:
    """Build ``cls`` from a YAML dictionary, checking keys and types."""
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected key/value mapping, got {type(data).__name__}")

    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown} (valid keys: {sorted(known)})")

    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        hint = hints[name]
        if name not in data:
            if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
                continue
            raise ConfigError(f"{where}: missing required key {name!r}")
        value = data[name]
        if is_dataclass(hint):
            kwargs[name] = _build(hint, value, f"{where}.{name}")
            continue
        origin = typing.get_origin(hint)
        if origin in (tuple, list, frozenset, set):
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"{where}.{name}: expected a list, got {value!r}")
            args = [a for a in typing.get_args(hint) if a is not Ellipsis]
            item_hint = args[0] if args and args[0] is not None else Any
            if is_dataclass(item_hint):
                built = [_build(item_hint, v, f"{where}.{name}[{j}]") for j, v in enumerate(value)]
            else:
                built = [
                    _coerce_scalar(v, item_hint, f"{where}.{name}[{j}]")
                    for j, v in enumerate(value)
                ]
            kwargs[name] = type(built) if origin is list else tuple(built)
            continue
        if origin is dict:
            if not isinstance(value, dict):
                raise ConfigError(f"{where}.{name}: expected key/value mapping, got {value!r}")
            kwargs[name] = dict(value)
            continue
        args = typing.get_args(hint)
        if type(None) in args:  # T | None
            if value is None:
                kwargs[name] = None
                continue
            non_none = [a for a in args if a is not type(None)]
            hint = non_none[0] if len(non_none) == 1 else Any
        _check_scalar(value, hint, f"{where}.{name}")
        kwargs[name] = _coerce_scalar(value, hint, f"{where}.{name}")
    return cls(**kwargs)


def _coerce_scalar(value: Any, hint: Any, where: str) -> Any:
    if isinstance(value, bool) and hint in (int, float, str):
        raise ConfigError(f"{where}: expected {hint.__name__}, got boolean {value!r}")
    if hint is float and isinstance(value, int):
        return float(value)
    return value


def load_file(name: str, root: str | Path = "configs") -> Any:
    """Load and validate a single area (``backbone``, ``indexer``, ...)."""
    if name not in CONFIG_NAMES:
        raise ConfigError(f"unknown area {name!r}: valid {list(CONFIG_NAMES)}")
    path = Path(root) / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"missing config file {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ConfigError(f"{path} is empty")
    return _build(_SECTIONS[name], raw, name)


def load(root: str | Path = "configs", *, verbose: bool = True) -> ResolvedConfig:
    """Load all areas, validate them, and (per M0-S1-T1) print to stdout."""
    cfg = ResolvedConfig(
        **{name: load_file(name, root) for name in CONFIG_NAMES},
        source_dir=str(root),
    )
    validate(cfg)
    if verbose:
        print(f"# resolved config from {cfg.source_dir} (files: {', '.join(CONFIG_NAMES)})")
        print(cfg.describe())
    return cfg


# ----------------------------------------------------------------------------------
# Domain rules (thresholds and allowed values: docs/05-reference-numbers.md)
# ----------------------------------------------------------------------------------


def validate(cfg: ResolvedConfig) -> None:
    """Cross-area validation checks called by :func:`load`."""
    b, ix, idx, s, tr, ev = (
        cfg.backbone,
        cfg.indexer,
        cfg.index,
        cfg.search,
        cfg.train,
        cfg.eval,
    )

    if b.layer not in ABLATION_LAYERS:
        raise ConfigError(
            f"backbone.layer={b.layer}: allowed {sorted(ABLATION_LAYERS)} (docs/05 §1)"
        )
    if b.dtype not in DTYPES:
        raise ConfigError(f"backbone.dtype={b.dtype}: allowed {sorted(DTYPES)}")
    if b.attn_impl not in ATTN_IMPL:
        raise ConfigError(f"backbone.attn_impl={b.attn_impl}: allowed {sorted(ATTN_IMPL)}")
    if not b.layers_attr:
        raise ConfigError("backbone.layers_attr is empty: this is V1's assumption and must be set")
    if not b.layers_attr_multimodal or not b.vision_tower:
        raise ConfigError(
            "backbone.layers_attr_multimodal and vision_tower are required for M5 (full model)"
        )
    att = b.attention
    if att.n_kv_heads <= 0 or att.n_query_heads % att.n_kv_heads:
        raise ConfigError("attention.n_query_heads must be a multiple of attention.n_kv_heads")
    if att.head_dim * att.n_query_heads != att.o_proj_in:
        raise ConfigError(
            f"attention.o_proj_in={att.o_proj_in} must equal head_dim * n_query_heads "
            f"= {att.head_dim * att.n_query_heads} (measured in V1)"
        )
    if not 0.0 < att.partial_rotary_factor <= 1.0:
        raise ConfigError("attention.partial_rotary_factor must be in (0, 1]")
    if att.rope_rotated_channels != int(att.head_dim * att.partial_rotary_factor):
        raise ConfigError(
            f"attention.rope_rotated_channels={att.rope_rotated_channels} does not match "
            "head_dim * partial_rotary_factor (partial RoPE, measured in V3)"
        )
    if not att.verified_in:
        raise ConfigError("attention.verified_in: specify the V1/V3 verification record")
    if not b.full_attention_layers:
        raise ConfigError("backbone.full_attention_layers is empty (V2)")
    if list(b.full_attention_layers) != sorted(set(b.full_attention_layers)):
        raise ConfigError("backbone.full_attention_layers must be sorted and duplicate-free")
    if not any(lay < b.layer for lay in b.full_attention_layers):
        raise ConfigError(
            f"no full-attention layer below L={b.layer}: stage 2 would have no heads"
        )
    for key, val in {
        "backbone.max_tokens_per_pass": b.max_tokens_per_pass,
        "backbone.long_doc_window": b.long_doc_window,
        "backbone.long_doc_overlap": b.long_doc_overlap,
        "backbone.hidden_size": b.hidden_size,
    }.items():
        if val <= 0:
            raise ConfigError(f"{key} must be > 0, got {val}")
    if b.long_doc_overlap >= b.long_doc_window:
        raise ConfigError("backbone.long_doc_overlap must be smaller than long_doc_window")

    if ix.dim <= 0:
        raise ConfigError("indexer.dim must be > 0")
    if ix.query_heads <= 0:
        raise ConfigError("indexer.query_heads must be > 0")
    if ix.key_norm not in KEY_NORMS:
        raise ConfigError(f"indexer.key_norm={ix.key_norm}: allowed {sorted(KEY_NORMS)}")
    if ix.activation not in ACTIONS:
        raise ConfigError(f"indexer.activation={ix.activation}: allowed {sorted(ACTIONS)}")
    if ix.position not in KEY_POSITIONS:
        raise ConfigError(f"indexer.position={ix.position}: allowed {sorted(KEY_POSITIONS)}")
    if ix.provisional.layer is not None and ix.provisional.layer not in ABLATION_LAYERS:
        raise ConfigError("indexer.provisional.layer must be one of 8, 12, 16 (or null)")

    if idx.quant not in QUANT_SCHEMES:
        raise ConfigError(f"index.quant={idx.quant}: allowed {sorted(QUANT_SCHEMES)}")
    bad = set(idx.exclude) - KNOWN_EXCLUDE
    if bad:
        raise ConfigError(
            f"index.exclude: unknown values {sorted(bad)} (valid: {sorted(KNOWN_EXCLUDE)})"
        )
    if idx.calibration_tokens <= 0:
        raise ConfigError("index.calibration_tokens must be > 0")
    if idx.max_tokens_per_shard <= 0 or idx.tokens_per_shard_target <= 0:
        raise ConfigError("shard limits must be > 0")
    if any(lay not in ABLATION_LAYERS for lay in idx.hidden_layers):
        raise ConfigError(f"index.hidden_layers: allowed subsets of {sorted(ABLATION_LAYERS)}")
    if idx.quant == "int8_per_channel" and idx.tokens_per_shard_target > idx.max_tokens_per_shard:
        raise ConfigError("tokens_per_shard_target exceeds max_tokens_per_shard")

    if "{q}" not in s.query.template:
        raise ConfigError('search.query.template must contain "{q}"')
    if s.query.max_vectors <= 0:
        raise ConfigError("search.query.max_vectors must be > 0")
    if s.stage1.smoothing_width <= 0 or s.stage1.window_tokens <= 0:
        raise ConfigError("smoothing_width and window_tokens must be > 0")
    if s.stage1.n_windows <= 0:
        raise ConfigError("search.stage1.n_windows must be > 0")
    if s.stage15.enabled and s.stage1.n_windows < 1000:
        raise ConfigError("stage15.enabled requires stage1.n_windows >= 1000 (docs/05 §1)")
    if s.stage15.n_out <= 0 or s.stage15.n_out > s.stage1.n_windows:
        raise ConfigError("stage15.n_out must be between 1 and stage1.n_windows")
    if s.fusion.cap <= 0:
        raise ConfigError("fusion.cap must be > 0")
    if s.stage2.mask not in STAGE2_MASKS:
        raise ConfigError(f"stage2.mask={s.stage2.mask}: allowed {sorted(STAGE2_MASKS)}")
    if s.stage2.order not in STAGE2_ORDERS:
        raise ConfigError(f"stage2.order={s.stage2.order}: allowed {sorted(STAGE2_ORDERS)}")
    if not s.multihop.max_hops >= 1:
        raise ConfigError("multihop.max_hops must be >= 1")
    if s.multihop.beam <= 0 or s.multihop.new_vectors_per_chain <= 0:
        raise ConfigError("multihop.beam and new_vectors_per_chain must be > 0")
    if s.lexical.block_window_tokens <= 0:
        raise ConfigError("lexical.block_window_tokens must be > 0")

    if not tr.teacher.length_mix or abs(sum(tr.teacher.length_mix.values()) - 1.0) > 1e-6:
        raise ConfigError(
            f"train.teacher.length_mix must sum to 1.0, got {tr.teacher.length_mix}"
        )
    if tr.teacher.topk <= 0:
        raise ConfigError("train.teacher.topk must be > 0")
    if not 0.0 < tr.teacher.calibrated_mass_min <= 1.0:
        raise ConfigError("train.teacher.calibrated_mass_min must be in (0, 1]")
    if tr.epochs <= 0 or tr.lr <= 0 or tr.lambda_kl < 0:
        raise ConfigError("train epochs/lr must be > 0 and lambda_kl >= 0")

    if not ev.budgets_tokens or any(x <= 0 for x in ev.budgets_tokens):
        raise ConfigError("eval.budgets_tokens must be non-empty with values > 0")
    if ev.budget_default not in ev.budgets_tokens:
        raise ConfigError(f"eval.budget_default={ev.budget_default} is not in budgets_tokens")
    if not 0.0 < ev.coverage_min <= 1.0:
        raise ConfigError("eval.coverage_min must be in (0, 1]")
    if ev.bootstrap.n <= 0 or ev.bootstrap.margin_points < 0:
        raise ConfigError("eval.bootstrap parameters invalid")
    if tuple(ev.corpora.nested_sizes) != tuple(sorted(ev.corpora.nested_sizes)):
        raise ConfigError("eval.corpora.nested_sizes must be sorted ascending")
