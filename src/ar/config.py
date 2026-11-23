"""Caricamento e validazione delle configurazioni.

Una config per area (``configs/*.yaml``), caricata e validata qui; ogni run salva la
config risolta nel proprio record in ``runs/`` (docs/01 §Configurazione).

I numeri di default stanno **solo** in ``docs/05-numeri-di-riferimento.md``: questo
modulo non introduce valori di default, legge e basta. Le chiavi sconosciute sono un
errore, così un refuso in uno YAML non passa inosservato.

Accettazione di M0-S1-T1::

    python -c "import ar; ar.config.load('configs')"   # stampa la config risolta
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
    """Config mancante, chiave sconosciuta o valore fuori dominio."""


# ----------------------------------------------------------------------------------
# Sezioni
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionCfg:
    enabled: bool
    token_per_page: tuple[int, int]


@dataclass(frozen=True)
class AttentionFactsCfg:
    """Fatti del modello misurati in V1 e V3 (non sono scelte di progetto)."""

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
    verificato_in: str

    @property
    def gqa_groups(self) -> int:
        """La testa Q h usa la testa KV ``h // gqa_groups`` (M1-S4-T1)."""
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
    layers_attr_multimodale: str
    torre_visiva: str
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
    """Config completa e validata: è quella che ogni run salva nel proprio record."""

    backbone: BackboneCfg
    indexer: IndexerCfg
    index: IndexCfg
    search: SearchCfg
    train: TrainCfg
    eval: EvalCfg
    source_dir: str = "configs"

    # --- utilità ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def describe(self) -> str:
        """Rappresentazione YAML della config risolta."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def dump(self, path: str | Path) -> Path:
        """Scrive la config risolta (regola dei run: ``runs/<run>/config.yaml``)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.describe(), encoding="utf-8")
        return path

    @property
    def L(self) -> int:
        """Layer L del backbone troncato."""
        return self.backbone.layer

    @property
    def full_attention_layers_upto_L(self) -> tuple[int, ...]:
        """Indici 0-based dei layer di attenzione piena fino a L (L contato da 1)."""
        return tuple(lay for lay in self.backbone.full_attention_layers if lay < self.L)


# ----------------------------------------------------------------------------------
# Caricamento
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
    """Controlli minimi sui tipi scalari (le regole di dominio stanno in ``validate``)."""
    origin = typing.get_origin(hint)
    if origin is not None:  # union, tuple, dict, list: controllati alla costruzione
        return
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: atteso un numero, trovato {value!r}")
    elif hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: atteso un intero, trovato {value!r}")
    elif hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: attesa una stringa, trovato {value!r}")
    elif hint is bool and not isinstance(value, bool):
        raise ConfigError(f"{where}: atteso true/false, trovato {value!r}")


def _build(cls: type, data: Any, where: str) -> Any:
    """Costruisce ``cls`` da un dizionario YAML, con controlli su chiavi e tipi."""
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: attesi campi chiave/valore, trovato {type(data).__name__}")

    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"{where}: chiavi sconosciute {unknown} (valori validi: {sorted(known)})")

    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        hint = hints[name]
        if name not in data:
            if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
                continue
            raise ConfigError(f"{where}: manca la chiave obbligatoria {name!r}")
        value = data[name]
        if is_dataclass(hint):
            kwargs[name] = _build(hint, value, f"{where}.{name}")
            continue
        origin = typing.get_origin(hint)
        if origin in (tuple, list, frozenset, set):
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"{where}.{name}: attesa una lista, trovato {value!r}")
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
                raise ConfigError(f"{where}.{name}: attesi campi chiave/valore, trovato {value!r}")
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
        raise ConfigError(f"{where}: atteso {hint.__name__}, trovato un booleano {value!r}")
    if hint is float and isinstance(value, int):
        return float(value)
    return value


def load_file(name: str, root: str | Path = "configs") -> Any:
    """Carica e valida una singola area (``backbone``, ``indexer``, ...)."""
    if name not in CONFIG_NAMES:
        raise ConfigError(f"area sconosciuta {name!r}: valide {list(CONFIG_NAMES)}")
    path = Path(root) / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"manca il file di config {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ConfigError(f"{path} è vuoto")
    return _build(_SECTIONS[name], raw, name)


def load(root: str | Path = "configs", *, verbose: bool = True) -> ResolvedConfig:
    """Carica tutte le aree, le valida e (per M0-S1-T1) le stampa su stdout."""
    cfg = ResolvedConfig(
        **{name: load_file(name, root) for name in CONFIG_NAMES},
        source_dir=str(root),
    )
    validate(cfg)
    if verbose:
        print(f"# config risolta da {cfg.source_dir} (file: {', '.join(CONFIG_NAMES)})")
        print(cfg.describe())
    return cfg


# ----------------------------------------------------------------------------------
# Regole di dominio (soglie e valori ammessi: docs/05-numeri-di-riferimento.md)
# ----------------------------------------------------------------------------------


def validate(cfg: ResolvedConfig) -> None:
    """Controlli incrociati tra aree: chiamati da :func:`load`."""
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
            f"backbone.layer={b.layer}: ammessi {sorted(ABLATION_LAYERS)} (docs/05 §1)"
        )
    if b.dtype not in DTYPES:
        raise ConfigError(f"backbone.dtype={b.dtype}: ammessi {sorted(DTYPES)}")
    if b.attn_impl not in ATTN_IMPL:
        raise ConfigError(f"backbone.attn_impl={b.attn_impl}: ammessi {sorted(ATTN_IMPL)}")
    if not b.layers_attr:
        raise ConfigError("backbone.layers_attr vuoto: è l'ipotesi della V1, va compilata")
    if not b.layers_attr_multimodale or not b.torre_visiva:
        raise ConfigError(
            "backbone.layers_attr_multimodale e torre_visiva servono a M5 (modello completo)"
        )
    att = b.attention
    if att.n_kv_heads <= 0 or att.n_query_heads % att.n_kv_heads:
        raise ConfigError("attention.n_query_heads deve essere multiplo di attention.n_kv_heads")
    if att.head_dim * att.n_query_heads != att.o_proj_in:
        raise ConfigError(
            f"attention.o_proj_in={att.o_proj_in} deve essere head_dim * n_query_heads "
            f"= {att.head_dim * att.n_query_heads} (misurato in V1)"
        )
    if not 0.0 < att.partial_rotary_factor <= 1.0:
        raise ConfigError("attention.partial_rotary_factor deve stare in (0, 1]")
    if att.rope_rotated_channels != int(att.head_dim * att.partial_rotary_factor):
        raise ConfigError(
            f"attention.rope_rotated_channels={att.rope_rotated_channels} non coincide con "
            "head_dim * partial_rotary_factor (RoPE parziale, misurata in V3)"
        )
    if not att.verificato_in:
        raise ConfigError("attention.verificato_in: indicare il record delle verifiche V1/V3")
    if not b.full_attention_layers:
        raise ConfigError("backbone.full_attention_layers vuoto (V2)")
    if list(b.full_attention_layers) != sorted(set(b.full_attention_layers)):
        raise ConfigError("backbone.full_attention_layers deve essere ordinato e senza duplicati")
    if not any(lay < b.layer for lay in b.full_attention_layers):
        raise ConfigError(
            f"nessun layer di attenzione piena sotto L={b.layer}: lo stadio 2 non avrebbe teste"
        )
    for key, val in {
        "backbone.max_tokens_per_pass": b.max_tokens_per_pass,
        "backbone.long_doc_window": b.long_doc_window,
        "backbone.long_doc_overlap": b.long_doc_overlap,
        "backbone.hidden_size": b.hidden_size,
    }.items():
        if val <= 0:
            raise ConfigError(f"{key} deve essere > 0, è {val}")
    if b.long_doc_overlap >= b.long_doc_window:
        raise ConfigError("backbone.long_doc_overlap deve essere minore di long_doc_window")

    if ix.dim <= 0:
        raise ConfigError("indexer.dim deve essere > 0")
    if ix.query_heads <= 0:
        raise ConfigError("indexer.query_heads deve essere > 0")
    if ix.key_norm not in KEY_NORMS:
        raise ConfigError(f"indexer.key_norm={ix.key_norm}: ammessi {sorted(KEY_NORMS)}")
    if ix.activation not in ACTIONS:
        raise ConfigError(f"indexer.activation={ix.activation}: ammessi {sorted(ACTIONS)}")
    if ix.position not in KEY_POSITIONS:
        raise ConfigError(f"indexer.position={ix.position}: ammessi {sorted(KEY_POSITIONS)}")
    if ix.provisional.layer is not None and ix.provisional.layer not in ABLATION_LAYERS:
        raise ConfigError("indexer.provisional.layer deve essere uno di 8, 12, 16 (o null)")

    if idx.quant not in QUANT_SCHEMES:
        raise ConfigError(f"index.quant={idx.quant}: ammessi {sorted(QUANT_SCHEMES)}")
    bad = set(idx.exclude) - KNOWN_EXCLUDE
    if bad:
        raise ConfigError(
            f"index.exclude: valori sconosciuti {sorted(bad)} (validi: {sorted(KNOWN_EXCLUDE)})"
        )
    if idx.calibration_tokens <= 0:
        raise ConfigError("index.calibration_tokens deve essere > 0")
    if idx.max_tokens_per_shard <= 0 or idx.tokens_per_shard_target <= 0:
        raise ConfigError("i limiti degli shard devono essere > 0")
    if any(lay not in ABLATION_LAYERS for lay in idx.hidden_layers):
        raise ConfigError(f"index.hidden_layers: ammessi sottovari di {sorted(ABLATION_LAYERS)}")
    if idx.quant == "int8_per_channel" and idx.tokens_per_shard_target > idx.max_tokens_per_shard:
        raise ConfigError("tokens_per_shard_target maggiore di max_tokens_per_shard")

    if "{q}" not in s.query.template:
        raise ConfigError('search.query.template deve contenere "{q}"')
    if s.query.max_vectors <= 0:
        raise ConfigError("search.query.max_vectors deve essere > 0")
    if s.stage1.smoothing_width <= 0 or s.stage1.window_tokens <= 0:
        raise ConfigError("smoothing_width e window_tokens devono essere > 0")
    if s.stage1.n_windows <= 0:
        raise ConfigError("search.stage1.n_windows deve essere > 0")
    if s.stage15.enabled and s.stage1.n_windows < 1000:
        raise ConfigError("stage15.enabled richiede stage1.n_windows >= 1000 (docs/05 §1)")
    if s.stage15.n_out <= 0 or s.stage15.n_out > s.stage1.n_windows:
        raise ConfigError("stage15.n_out deve stare tra 1 e stage1.n_windows")
    if s.fusion.cap <= 0:
        raise ConfigError("fusion.cap deve essere > 0")
    if s.stage2.mask not in STAGE2_MASKS:
        raise ConfigError(f"stage2.mask={s.stage2.mask}: ammessi {sorted(STAGE2_MASKS)}")
    if s.stage2.order not in STAGE2_ORDERS:
        raise ConfigError(f"stage2.order={s.stage2.order}: ammessi {sorted(STAGE2_ORDERS)}")
    if not s.multihop.max_hops >= 1:
        raise ConfigError("multihop.max_hops deve essere >= 1")
    if s.multihop.beam not in (1, 2):
        raise ConfigError("multihop.beam deve essere 1 o 2 (docs/05 §1)")
    if s.multihop.new_vectors_per_chain <= 0:
        raise ConfigError("multihop.new_vectors_per_chain deve essere > 0")

    total = sum(tr.teacher.length_mix.values())
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"train.teacher.length_mix deve sommare a 1, suma {total}")
    if set(tr.teacher.length_mix) != set(tr.teacher.length_tokens):
        raise ConfigError("length_mix e length_tokens devono avere le stesse chiavi")
    if not 0.0 < tr.teacher.calibrated_mass_min <= 1.0:
        raise ConfigError("train.teacher.calibrated_mass_min deve stare in (0, 1]")
    if tr.lambda_kl < 0:
        raise ConfigError("train.lambda_kl deve essere >= 0")
    if tr.synth.min_pairs > tr.synth.target_pairs:
        raise ConfigError("train.synth.min_pairs non può superare target_pairs")

    if list(ev.budgets_tokens) != sorted(set(ev.budgets_tokens)):
        raise ConfigError("eval.budgets_tokens deve essere ordinato e senza duplicati")
    if ev.budget_default not in ev.budgets_tokens:
        raise ConfigError("eval.budget_default deve comparire in budgets_tokens")
    if ev.multihop_budget < ev.budget_default:
        raise ConfigError("eval.multihop_budget deve essere >= budget_default")
    if not 0.0 < ev.coverage_min <= 1.0:
        raise ConfigError("eval.coverage_min deve stare in (0, 1]")
    if ev.bootstrap.margin_points <= 0:
        raise ConfigError("eval.bootstrap.margin_points deve essere > 0")
    if ev.latency.warmup >= ev.latency.n_queries:
        raise ConfigError("eval.latency.warmup deve essere minore di n_queries")
    if ev.baselines.chunk_overlap >= ev.baselines.chunk_tokens:
        raise ConfigError("baselines.chunk_overlap deve essere minore di chunk_tokens")
    if list(ev.corpora.nested_sizes) != sorted(set(ev.corpora.nested_sizes)):
        raise ConfigError("eval.corpora.nested_sizes deve essere ordinato (corpus annidati)")
