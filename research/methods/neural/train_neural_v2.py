"""ReceiptAI v2: temporal comparison, frozen encoders, EASE and optional partial FT.

Run: python train_neural_v2.py --data baskets.csv --profile standard --out output_v2
October is a retrospective evaluation: it was already inspected during research.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import partial
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 35
BOOT_N = 3000


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


HF_MODELS = {
    "rubert_tiny2": {"hf_id": "cointegrated/rubert-tiny2", "prefix": "", "pooling": "cls"},
    "multilingual_e5_small": {"hf_id": "intfloat/multilingual-e5-small", "prefix": "passage: ", "pooling": "mean"},
    "multilingual_e5_base": {"hf_id": "intfloat/multilingual-e5-base", "prefix": "passage: ", "pooling": "mean"},
    "bge_m3": {"hf_id": "BAAI/bge-m3", "prefix": "", "pooling": "sentence_transformer"},
    "rosberta": {"hf_id": "ai-forever/ru-en-RoSBERTa", "prefix": "", "pooling": "sentence_transformer"},
}


@dataclass(frozen=True)
class HeadConfig:
    proj_dim: int = 128
    use_id_residual: bool = True
    dropout: float = 0.25
    weight_decay: float = 0.02
    lr: float = 1e-3
    partial_ft: bool = False

    @property
    def key(self):
        return (f"d{self.proj_dim}_id{int(self.use_id_residual)}_drop{self.dropout}"
                f"_wd{self.weight_decay}_lr{self.lr}_ft{int(self.partial_ft)}")


@dataclass
class RunConfig:
    data: str
    out: str = "output_v2"
    profile: str = "standard"
    max_epochs: int = 50
    patience: int = 7
    min_epochs: int = 10
    min_delta: float = 0.0
    batch_size: int = 64
    seeds: tuple = (35, 71, 123)
    val_months: tuple = (8, 9)
    test_month: int = 10
    train_start_month: int = 5
    models: tuple = tuple(HF_MODELS)
    partial_ft: bool = False
    warmup_epochs: int = 3
    backbone_lr: float = 1e-5
    max_length: int = 128
    bootstrap_samples: int = 3000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    test_is_unseen: bool = False
    # None downloads the current revision; actual resolved revisions are recorded.
    revisions: dict = field(default_factory=dict)


def config_grid(profile, partial_ft=False):
    dims = (128,) if profile == "smoke" else (128, 256)
    ids = (False,) if profile == "smoke" else (False, True)
    result = [HeadConfig(proj_dim=d, use_id_residual=i) for d in dims for i in ids]
    if profile == "full":
        result += [HeadConfig(proj_dim=d, use_id_residual=i, dropout=0.35,
                              weight_decay=0.05, lr=3e-4) for d in dims for i in ids]
    if partial_ft:
        result += [HeadConfig(proj_dim=128, use_id_residual=False, lr=3e-4, partial_ft=True)]
    return result


def load_baskets(path: Path):
    """Load preprocessed baskets.csv (or fallback to raw Twist Craft.xlsb)."""
    path = Path(path)
    if path.suffix.lower() == ".xlsb":
        return _load_from_xlsb(path)

    baskets = defaultdict(set)
    dates = {}
    meta = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["receipt_id"]
            x = r["pn_id_external"]
            if not k or not x or not r["timestamp"] or dates.setdefault(k, r["timestamp"]) != r["timestamp"]:
                raise ValueError(f"Некорректный ID или дата чека {k!r}")
            baskets[k].add(x)
            c1 = r.get("category_1") or "Не указано"
            c2 = r.get("category_2") or "Не указано"
            if c2 == "Не указано":
                c2 = c1
            item_meta = {
                "name": r.get("product_name_cleaned", x),
                "cat1": c1,
                "cat2": c2,
            }
            if meta.setdefault(x, item_meta) != item_meta:
                raise ValueError(f"Несогласованные атрибуты SKU {x}")
    return baskets, dates, meta


def _load_from_xlsb(path: Path):
    import datetime as dt
    from pyxlsb import open_workbook

    baskets = defaultdict(set)
    dates = {}
    meta = {}
    with open_workbook(str(path)) as wb, wb.get_sheet(1) as sh:
        it = sh.rows()
        if [c.v for c in next(it)][:2] != ["receipt_id", "pn_id_external"]:
            raise ValueError("Неизвестный формат XLSB")
        for row in it:
            a = [c.v for c in row]
            if len(a) < 12 or a[11] != "Приход":
                continue
            if not a[0] or not a[1] or not (a[5] > 0 and a[6] > 0 and abs(a[5]*a[6]-a[7]) <= 0.01):
                raise ValueError(f"Некорректная строка продажи в чеке {a[0]}")
            k, x = str(a[0]), str(a[1])
            t = dt.datetime(1899, 12, 30) + dt.timedelta(days=float(a[10]))
            baskets[k].add(x)
            stamp = t.isoformat(timespec="seconds")
            if dates.setdefault(k, stamp) != stamp:
                raise ValueError(f"Разные даты у чека {k}")
            c1 = a[3] or "Не указано"
            c2 = a[4] or c1
            item_meta = {"name": str(a[2] or x), "cat1": str(c1), "cat2": str(c1 if c2 == "Не указано" else c2)}
            if meta.setdefault(x, item_meta) != item_meta:
                raise ValueError(f"Несогласованные атрибуты SKU {x}")
    return baskets, dates, meta


def receipt_month(ts: str) -> int:
    return int(ts[5:7])


def build_tasks(baskets, dates, month: int, hidden: int = 1):
    """Deterministic SHA-256 target masking matching research/baseline.py."""
    tasks = []
    for k in sorted(baskets):
        if receipt_month(dates[k]) != month or len(baskets[k]) <= hidden:
            continue
        ordered = sorted(baskets[k], key=lambda x: sha256(f"{k}|{x}".encode()).digest())
        targets = set(ordered[:hidden])
        visible = baskets[k] - targets
        tasks.append((k, visible, targets, len(baskets[k])))
    return tasks


def get_train_baskets(baskets, dates, max_month_exclusive: int):
    ordered_keys = sorted(
        (k for k in baskets if 5 <= receipt_month(dates[k]) < max_month_exclusive),
        key=lambda k: (dates[k], k),
    )
    return [set(baskets[k]) for k in ordered_keys]


# ---------------------------------------------------------------------------
# 2. Classical baselines (exact match to methods04 / a9a8731)
# ---------------------------------------------------------------------------


class Stats:
    def __init__(self, train):
        self.n = len(train)
        self.f = Counter()
        self.pair = defaultdict(Counter)
        for b in train:
            self.f.update(b)
            for x, y in combinations(b, 2):
                self.pair[x][y] += 1
                self.pair[y][x] += 1
        self.pop = sorted(self.f, key=lambda y: (-self.f[y], y))


def build_classical_models(train, meta):
    st = Stats(train)
    cat2 = {x: m["cat2"] for x, m in meta.items()}
    by_cat = defaultdict(Counter)
    for b in train:
        for x in b:
            by_cat[cat2.get(x, "Не указано")][x] += 1

    def take(seq, visible, k, acc=None):
        out = list(acc or [])
        for y in seq:
            if len(out) == k:
                break
            if y not in visible and y not in out:
                out.append(y)
        return out

    def rank(score):
        return sorted(score, key=lambda y: (-score[y], -st.f[y], y))

    def rules_score(visible):
        score = {}
        for x in visible:
            fx = st.f.get(x, 0)
            if not fx:
                continue
            for y, n in st.pair.get(x, {}).items():
                if n < 1 or n * st.n <= 1.0 * fx * st.f[y]:
                    continue
                score[y] = score.get(y, 0.0) + n / fx
        return score

    def rec_pop(visible, k=10):
        return take(st.pop, visible, k)

    def rec_rules(visible, k=10):
        return take(rank(rules_score(visible)), visible, k)

    def rec_sim(visible, k=10):
        score = Counter()
        for x in visible:
            fx = st.f.get(x, 0)
            if not fx:
                continue
            for y, n in st.pair.get(x, {}).items():
                den = math.sqrt(fx * st.f[y])
                score[y] += (n / den) * (n / (n + 5))
        return take(rank(score), visible, k)

    def rec_hybrid(visible, k=10):
        out = take(rank(rules_score(visible)), visible, k)
        if len(out) < k:
            aux = Counter()
            for c in {cat2.get(x, "Не указано") for x in visible}:
                aux.update(by_cat.get(c, {}))
            out = take(rank(aux), visible, k, out)
        return take(st.pop, visible, k, out)

    return st, {
        "popularity": rec_pop,
        "rules": rec_rules,
        "item_similarity": rec_sim,
        "hybrid": rec_hybrid,
    }, rules_score


# ---------------------------------------------------------------------------
# 3. HuggingFace embedding extraction & Neural Set-Attention Two-Tower
# ---------------------------------------------------------------------------


class MaskedBasketDataset(Dataset):
    """Generates (visible_indices, target_idx) training samples from multi-item baskets."""

    def __init__(
        self,
        baskets: list[set[str]],
        item2idx: dict[str, int],
        max_targets_per_basket: int = 6,
        seed: int = SEED,
    ):
        self.samples = []
        rng = random.Random(seed)
        for b in baskets:
            idxs = [item2idx[x] for x in sorted(b) if x in item2idx]
            if len(idxs) < 2:
                continue
            targets = idxs if len(idxs) <= max_targets_per_basket else rng.sample(idxs, max_targets_per_basket)
            for y in targets:
                vis = [x for x in idxs if x != y]
                self.samples.append((vis, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        return self.samples[i]


def collate_baskets(batch, drop_prob: float = 0.15):
    max_len = max(len(vis) for vis, _ in batch)
    B = len(batch)
    vis_ids = torch.zeros((B, max_len), dtype=torch.long)
    vis_mask = torch.zeros((B, max_len), dtype=torch.bool)
    targets = torch.zeros(B, dtype=torch.long)

    for i, (vis, y) in enumerate(batch):
        cur = list(vis)
        if len(cur) >= 2 and drop_prob > 0 and random.random() < drop_prob:
            cur.pop(random.randrange(len(cur)))
        vis_ids[i, : len(cur)] = torch.tensor(cur, dtype=torch.long)
        vis_mask[i, : len(cur)] = True
        targets[i] = y
    return vis_ids, vis_mask, targets


class ResidualProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm1(self.fc1(x))))
        return self.norm2(h + self.drop(self.fc2(h)))


class SetBasketTwoTower(nn.Module):
    """Two-Tower + Set-Attention architecture over pretrained HuggingFace embeddings.

    Separates Query (visible basket) and Candidate (target item) projections so the
    model learns asymmetric complementarity (e.g. flower -> packaging/card), while
    keeping zero-shot semantic fallback for unseen/cold-start items.
    """

    def __init__(
        self,
        hf_dim: int,
        num_items: int,
        num_cat1: int,
        num_cat2: int,
        proj_dim: int = 256,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_id_residual: bool = True,
    ):
        super().__init__()
        self.use_id_residual = use_id_residual
        self.cat1_emb = nn.Embedding(num_cat1, 32, padding_idx=0)
        self.cat2_emb = nn.Embedding(num_cat2, 32, padding_idx=0)
        in_dim = hf_dim + 64

        self.query_proj = ResidualProjection(in_dim, proj_dim, dropout=dropout)
        self.cand_proj = ResidualProjection(in_dim, proj_dim, dropout=dropout)

        # Unordered Set-Attention (no positional encoding)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=n_heads,
            dim_feedforward=proj_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)

        # Interpretable attention pooling over visible basket items
        self.attn_pool = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2),
            nn.Tanh(),
            nn.Linear(proj_dim // 2, 1),
        )

        # Regularized ID residual (0 for unseen/cold-start items)
        self.id_emb = nn.Embedding(num_items, proj_dim)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.id_gate = nn.Parameter(torch.tensor(0.35))

        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.item_bias = nn.Parameter(torch.zeros(num_items))

    def encode_candidates(
        self,
        hf_vecs: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        known_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = torch.cat([hf_vecs, self.cat1_emb(cat1_ids), self.cat2_emb(cat2_ids)], dim=-1)
        c = self.cand_proj(x)
        if self.use_id_residual:
            if known_mask is None:
                c = c + self.id_gate * self.id_emb.weight[: len(hf_vecs)]
            else:
                id_part = torch.zeros_like(c)
                idx = torch.nonzero(known_mask, as_tuple=True)[0]
                id_part[idx] = self.id_emb(idx)
                c = c + self.id_gate * id_part
        return F.normalize(c, p=2, dim=-1)

    def encode_baskets(
        self,
        vis_ids: torch.Tensor,
        vis_mask: torch.Tensor,
        hf_vecs: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        return_attn: bool = False,
    ):
        v_hf = hf_vecs[vis_ids]
        v_c1 = self.cat1_emb(cat1_ids[vis_ids])
        v_c2 = self.cat2_emb(cat2_ids[vis_ids])
        q = self.query_proj(torch.cat([v_hf, v_c1, v_c2], dim=-1))

        pad_mask = ~vis_mask
        q_ctx = self.set_encoder(q, src_key_padding_mask=pad_mask)
        q_ctx = q + q_ctx  # residual shortcut around set transformer

        raw_w = self.attn_pool(q_ctx).squeeze(-1)
        raw_w = raw_w.masked_fill(pad_mask, -1e4)
        attn_w = F.softmax(raw_w, dim=-1)
        z = torch.bmm(attn_w.unsqueeze(1), q_ctx).squeeze(1)
        z = F.normalize(z, p=2, dim=-1)
        if return_attn:
            return z, attn_w
        return z

    def forward(self, vis_ids, vis_mask, hf_vecs, cat1_ids, cat2_ids):
        z = self.encode_baskets(vis_ids, vis_mask, hf_vecs, cat1_ids, cat2_ids)
        c = self.encode_candidates(hf_vecs, cat1_ids, cat2_ids)
        scale = self.logit_scale.exp().clamp(max=40.0)
        logits = scale * (z @ c.T) + self.item_bias.unsqueeze(0)
        return logits




def score_single_task(targets: set[str], recs: list[str], k: int) -> dict:
    top = recs[:k]
    ranks = [i for i, x in enumerate(top, 1) if x in targets]
    h = len(ranks)
    denom_ndcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(targets)) + 1))
    ndcg = sum(1.0 / math.log2(i + 1) for i in ranks) / denom_ndcg if denom_ndcg else 0.0
    ap = sum(j / i for j, i in enumerate(ranks, 1)) / min(k, len(targets))
    return {
        "hit": int(h > 0),
        "precision": h / k,
        "recall": h / len(targets),
        "f1": 2 * h / (k + len(targets)),
        "mrr": 1.0 / ranks[0] if ranks else 0.0,
        "ndcg": ndcg,
        "map": ap,
    }


def evaluate_recommendations(
    tasks,
    recs_list: list[list[str]],
    train_freq: Counter,
    train_n: int,
    meta: dict,
    ks=(1, 3, 5, 10),
):
    rows = []
    hit_vectors = {}
    catalog_size = len(train_freq)
    for k in ks:
        per_task = [score_single_task(t, z, k) for (_, _, t, _), z in zip(tasks, recs_list)]
        shown = Counter(x for z in recs_list for x in z[:k])
        pairs = [
            meta[x]["cat2"] != meta[y]["cat2"]
            for z in recs_list
            for x, y in combinations(z[:k], 2)
        ]
        nov_num = sum(
            cnt * math.log2(train_n / max(1, train_freq.get(x, 1)))
            for x, cnt in shown.items()
        )
        nov = nov_num / max(1, sum(shown.values()))
        row = {
            "k": k,
            "n": len(tasks),
            "hits": sum(a["hit"] for a in per_task),
            **{m: float(np.mean([a[m] for a in per_task])) for m in per_task[0]},
            "coverage": len(shown) / max(1, catalog_size),
            "sku": len(shown),
            "catalog": catalog_size,
            "diversity": float(np.mean(pairs)) if pairs else np.nan,
            "novelty": float(nov),
            "cold_targets": sum(1 for _, _, t, _ in tasks if not t.intersection(train_freq)),
        }
        rows.append(row)
        hit_vectors[k] = np.array([a["hit"] for a in per_task], dtype=np.float32)
    return rows, hit_vectors


def paired_bootstrap(base_hits: np.ndarray, method_hits: np.ndarray, n_boot: int = BOOT_N, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(base_hits), size=(n_boot, len(base_hits)))
    delta = method_hits - base_hits
    lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
    return {
        "delta": float(delta.mean()),
        "low": float(lo),
        "high": float(hi),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


# ---------------------------------------------------------------------------
# 5. Training routine (Validation on Sep, Retrain on May–Sep -> Test on Oct)
# ---------------------------------------------------------------------------


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.integer, np.floating)):
            return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_item_text(m, prefix=""):
    return f"{prefix}Товар: {m['name']}. Категория: {m['cat1']} — {m['cat2']}."


class EmbeddingStore:
    """Frozen catalog features. Cache keys include pooling, text, revision and length.

    E5: masked mean pooling + passage prefix; ruBERT: CLS, per model card.
    BGE-M3/RoSBERTa: the pooling modules shipped with SentenceTransformer.
    Encoding all metadata is label-free; no test baskets enter model fitting.
    """

    def __init__(self, cfg, meta):
        self.cfg, self.meta = cfg, meta
        self.items = sorted(meta)
        self.index = {x: i for i, x in enumerate(self.items)}
        self.cache_dir = Path(cfg.out) / "embedding_cache_v2"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.revisions = {}
        self.active_key, self.active_matrix = None, None

    def get(self, model_key, items):
        if model_key != self.active_key:
            self.active_matrix = self._extract(model_key)
            self.active_key = model_key
        return self.active_matrix[[self.index[x] for x in items]]

    def _extract(self, model_key):
        spec = HF_MODELS[model_key]
        revision = self.cfg.revisions.get(model_key)
        texts = [format_item_text(self.meta[x], spec["prefix"]) for x in self.items]
        signature = {"version": 2, "model": spec, "revision": revision,
                     "max_length": self.cfg.max_length, "items": self.items,
                     "texts": texts}
        digest = sha256(json.dumps(signature, ensure_ascii=False,
                                   sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{model_key}_{digest}.npy"
        manifest = path.with_suffix(".json")
        if path.exists() and manifest.exists():
            self.revisions[model_key] = json.loads(manifest.read_text(encoding="utf-8"))
            return np.load(path, allow_pickle=False)
        print(f"[embeddings] {spec['hf_id']}: {len(texts)} SKU", flush=True)
        if spec["pooling"] == "sentence_transformer":
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(spec["hf_id"], revision=revision,
                                        device=self.cfg.device, trust_remote_code=False)
            model.max_seq_length = self.cfg.max_length
            model.eval()
            model.requires_grad_(False)
            if self.cfg.device.startswith("cuda"):
                model.half()
            with torch.inference_mode():
                result = model.encode(texts, batch_size=16, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=True)
            resolved = getattr(model[0].auto_model.config, "_commit_hash", revision)
            del model
        else:
            from transformers import AutoModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"], revision=revision)
            model = AutoModel.from_pretrained(spec["hf_id"], revision=revision)
            model.to(self.cfg.device).eval().requires_grad_(False)
            if self.cfg.device.startswith("cuda"):
                model.half()
            resolved = getattr(model.config, "_commit_hash", revision)
            vecs = []
            with torch.inference_mode():
                for start in range(0, len(texts), 32):
                    enc = tokenizer(texts[start:start + 32], padding=True, truncation=True,
                                    max_length=self.cfg.max_length, return_tensors="pt")
                    enc = {k: v.to(self.cfg.device) for k, v in enc.items()}
                    hidden = model(**enc).last_hidden_state.float()
                    if spec["pooling"] == "cls":
                        pooled = hidden[:, 0]
                    else:
                        mask = enc["attention_mask"].unsqueeze(-1).float()
                        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                    vecs.append(F.normalize(pooled, dim=-1).cpu().numpy())
            result = np.concatenate(vecs)
            del model, tokenizer
        result = np.asarray(result, dtype=np.float32)
        result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
        np.save(path, result)
        self.revisions[model_key] = {"hf_id": spec["hf_id"], "revision": resolved,
                                     "pooling": spec["pooling"], "cache": path.name,
                                     "max_length": self.cfg.max_length}
        write_json(manifest, self.revisions[model_key])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result


@dataclass
class Catalog:
    items: list
    train_items: list
    index: dict
    hf: torch.Tensor
    cat1: torch.Tensor
    cat2: torch.Tensor
    known: torch.Tensor
    cat1_vocab: list
    cat2_vocab: list


def make_catalog(train, context_items, meta, raw_hf, device):
    train_items = sorted({x for basket in train for x in basket})
    items = train_items + sorted(set(context_items) - set(train_items))
    # Unseen categories use a fixed zero vector, rather than a random untrained row.
    vocabs = [["__UNKNOWN__"] + sorted({meta[x][c] for x in train_items}
                                      - {"__UNKNOWN__"}) for c in ("cat1", "cat2")]
    maps = [{x: i for i, x in enumerate(v)} for v in vocabs]
    cats = [torch.tensor([m.get(meta[x][c], 0) for x in items], dtype=torch.long,
                         device=device) for m, c in zip(maps, ("cat1", "cat2"))]
    return Catalog(items, train_items, {x: i for i, x in enumerate(items)},
                   torch.as_tensor(raw_hf, dtype=torch.float32, device=device),
                   cats[0], cats[1],
                   torch.arange(len(items), device=device) < len(train_items),
                   vocabs[0], vocabs[1])


def pack_tasks(tasks, cat, device):
    contexts = [[cat.index[x] for x in sorted(t[1]) if x in cat.index] for t in tasks]
    width = max(1, max((len(x) for x in contexts), default=0))
    ids = torch.zeros((len(tasks), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, ctx in enumerate(contexts):
        if ctx:
            ids[i, :len(ctx)] = torch.tensor(ctx, device=device)
            mask[i, :len(ctx)] = True
    return ids, mask


def catalog_logits(head, cat, ids, mask, n_candidates):
    candidates = head.encode_candidates(cat.hf[:n_candidates], cat.cat1[:n_candidates],
                                        cat.cat2[:n_candidates], cat.known[:n_candidates])
    bias = torch.zeros(n_candidates, device=cat.hf.device)
    n = min(len(head.item_bias), n_candidates)
    bias[:n] = head.item_bias[:n]
    # An empty visible context falls back to learned popularity bias.
    nonempty = mask.any(1)
    scores = bias.unsqueeze(0).expand(len(ids), -1).clone()
    if nonempty.any():
        z = head.encode_baskets(ids[nonempty], mask[nonempty], cat.hf, cat.cat1, cat.cat2)
        scores[nonempty] = head.logit_scale.exp().clamp(max=40) * (z @ candidates.T) + bias
    blocked = torch.zeros((len(ids), n_candidates + 1), dtype=torch.bool,
                          device=cat.hf.device)
    positions = ids.masked_fill(~mask | (ids >= n_candidates), n_candidates)
    blocked.scatter_(1, positions, True)
    return scores.masked_fill(blocked[:, :-1], -torch.inf)


@torch.no_grad()
def predict_probabilities(head, cat, tasks, n_candidates=None):
    head.eval()
    n_candidates = n_candidates or len(cat.train_items)
    out = []
    for start in range(0, len(tasks), 128):
        ids, mask = pack_tasks(tasks[start:start + 128], cat, cat.hf.device)
        logits = catalog_logits(head, cat, ids, mask, n_candidates)
        valid = torch.isfinite(logits).any(1)
        probs = torch.zeros_like(logits)
        probs[valid] = logits[valid].softmax(-1)
        out.append(probs.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, n_candidates), np.float32)


def rank_probabilities(probs, items, tasks, k=10):
    recs = []
    item_array = np.array(items)
    for row, (_, visible, _, _) in zip(probs, tasks):
        # Stable tie break follows sorted catalog order, independent of GPU topk ties.
        order = np.argsort(-row, kind="stable")
        recs.append([str(item_array[i]) for i in order
                     if items[i] not in visible and np.isfinite(row[i])][:k])
    return recs


def metrics_at3(tasks, probs, items):
    recs = rank_probabilities(probs, items, tasks, k=3)
    rows = [score_single_task(t[2], rec, 3) for t, rec in zip(tasks, recs)]
    return {"hit3": float(np.mean([r["hit"] for r in rows])),
            "mrr3": float(np.mean([r["mrr"] for r in rows]))}


def selection_score(metrics):
    # Hit@3 primary, MRR breaks ties; a hit step exceeds the maximum MRR tie effect.
    return metrics["hit3"] + 0.001 * metrics["mrr3"]


@torch.no_grad()
def validation_loss(head, cat, tasks):
    """CE only where the target is in the historical catalog; count is exported."""
    head.eval()
    total, n = 0.0, 0
    for start in range(0, len(tasks), 128):
        batch = [t for t in tasks[start:start + 128]
                 if next(iter(t[2])) in set(cat.train_items)]
        if not batch:
            continue
        ids, mask = pack_tasks(batch, cat, cat.hf.device)
        logits = catalog_logits(head, cat, ids, mask, len(cat.train_items))
        y = torch.tensor([cat.index[next(iter(t[2]))] for t in batch],
                         device=cat.hf.device)
        total += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(batch)
    return total / n if n else float("nan"), n


class PartialBackbone(nn.Module):
    """Optional ruBERT experiment: warm up head, then unfreeze only last block.

    Frozen blocks stay in eval mode (including dropout); CLS matches frozen ruBERT.
    A small catalog is recomputed per batch, so this is deliberately opt-in.
    """

    def __init__(self, cfg, texts):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        revision = cfg.revisions.get("rubert_tiny2")
        self.backbone = AutoModel.from_pretrained(HF_MODELS["rubert_tiny2"]["hf_id"],
                                                  revision=revision)
        tokenizer = AutoTokenizer.from_pretrained(HF_MODELS["rubert_tiny2"]["hf_id"],
                                                   revision=revision)
        tokens = tokenizer(texts, padding=True, truncation=True,
                           max_length=cfg.max_length, return_tensors="pt")
        for key, value in tokens.items():
            self.register_buffer(f"tokens_{key}", value, persistent=False)
        self.token_keys = list(tokens)
        self.backbone.requires_grad_(False)
        self.unfrozen = False
        self.to(cfg.device)

    def unfreeze_last(self):
        self.backbone.encoder.layer[-1].requires_grad_(True)
        self.unfrozen = True

    def forward(self, train_mode=False):
        self.backbone.eval()
        if train_mode and self.unfrozen:
            self.backbone.encoder.layer[-1].train()
        vectors = []
        n = len(getattr(self, f"tokens_{self.token_keys[0]}"))
        for start in range(0, n, 32):
            batch = {key: getattr(self, f"tokens_{key}")[start:start + 32]
                     for key in self.token_keys}
            vectors.append(F.normalize(self.backbone(**batch).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(vectors)


def train_head(model_key, hcfg, train, tasks, meta, store, cfg, seed,
               fixed_epochs=None, export_path=None, full_catalog_items=None):
    set_seed(seed)
    train_items = sorted({x for basket in train for x in basket})
    # Context includes new visible SKU; strict candidates still contain train SKU only.
    context = {x for _, visible, _, _ in tasks for x in visible}
    if fixed_epochs is not None:
        # Full test-month catalog is an explicitly retrospective/oracle experiment.
        context |= {x for _, _, targets, _ in tasks for x in targets}
        context |= set(full_catalog_items or [])
    ordered = train_items + sorted(context - set(train_items))
    cat = make_catalog(train, context, meta, store.get(model_key, ordered), cfg.device)
    head = SetBasketTwoTower(cat.hf.shape[1], len(train_items), len(cat.cat1_vocab),
                             len(cat.cat2_vocab), proj_dim=hcfg.proj_dim,
                             dropout=hcfg.dropout, use_id_residual=hcfg.use_id_residual).to(cfg.device)
    # Eliminate unused ID parameters from optimization in the no-ID ablation.
    if not hcfg.use_id_residual:
        head.id_emb.requires_grad_(False)
        head.id_gate.requires_grad_(False)
    groups = [{"params": [p for p in head.parameters() if p.requires_grad],
               "lr": hcfg.lr, "weight_decay": hcfg.weight_decay}]
    backbone = None
    if hcfg.partial_ft:
        if model_key != "rubert_tiny2":
            raise ValueError("Partial FT is supported only for ruBERT-tiny2")
        texts = [format_item_text(meta[x]) for x in cat.items]
        ft_cfg = copy.deepcopy(cfg)
        resolved = store.revisions[model_key].get("revision")
        if resolved:
            ft_cfg.revisions[model_key] = resolved
        backbone = PartialBackbone(ft_cfg, texts)
        # Include last-layer params now; they receive gradients only after warmup.
        groups.append({"params": list(backbone.backbone.encoder.layer[-1].parameters()),
                       "lr": cfg.backbone_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)
    # Same schedule horizon in selection and final retraining, even if stopped early.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs,
                                                      eta_min=0.0)
    hist, best, best_score, best_epoch, stale = [], None, -1.0, 1, 0
    limit = fixed_epochs if fixed_epochs is not None else cfg.max_epochs
    for epoch in range(1, limit + 1):
        if backbone is not None and epoch > cfg.warmup_epochs and not backbone.unfrozen:
            backbone.unfreeze_last()
        head.train()
        # Rotate sampled targets each epoch; no samples are split across train/val.
        ds = MaskedBasketDataset(train, cat.index, max_targets_per_basket=6,
                                 seed=seed + epoch)
        if not len(ds):
            raise ValueError("Нет обучающих чеков с двумя разными товарами")
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed + epoch),
                            collate_fn=partial(collate_baskets, drop_prob=0.15))
        total = 0.0
        lr_now = opt.param_groups[0]["lr"]
        for ids, mask, targets in loader:
            ids, mask, targets = ids.to(cfg.device), mask.to(cfg.device), targets.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            if backbone is not None:
                cat.hf = backbone(train_mode=True)
            logits = catalog_logits(head, cat, ids, mask, len(train_items))
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            params = [p for group in opt.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            total += loss.item() * len(targets)
            # Do not keep a prior autograd graph across batches.
            if backbone is not None:
                cat.hf = cat.hf.detach()
        sched.step()
        record = {"epoch": epoch, "train_loss": total / len(ds), "lr": lr_now,
                  "unfrozen_blocks": int(backbone is not None and backbone.unfrozen)}
        if fixed_epochs is None:
            if backbone is not None:
                with torch.no_grad():
                    cat.hf = backbone()
            probs = predict_probabilities(head, cat, tasks)
            met = metrics_at3(tasks, probs, train_items)
            vloss, vn = validation_loss(head, cat, tasks)
            record.update(val_hit3=met["hit3"], val_mrr3=met["mrr3"],
                          val_loss=vloss, val_loss_n=vn)
            score = selection_score(met)
            if score > best_score + cfg.min_delta:
                best_score, best_epoch, stale = score, epoch, 0
                best = {"head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
                if backbone is not None:
                    best["backbone"] = {k: v.detach().cpu().clone()
                                        for k, v in backbone.backbone.state_dict().items()}
            else:
                stale += 1
            print(f"[{model_key}/{hcfg.key} seed={seed}] ep={epoch} "
                  f"loss={record['train_loss']:.4f} val_loss={vloss:.4f} "
                  f"Hit@3={met['hit3']:.2%} MRR@3={met['mrr3']:.4f}", flush=True)
        else:
            print(f"[refit {model_key} seed={seed}] {epoch}/{limit} "
                  f"loss={record['train_loss']:.4f}", flush=True)
        hist.append(record)
        if fixed_epochs is None and epoch >= cfg.min_epochs and stale >= cfg.patience:
            break
    if fixed_epochs is None and best is not None:
        head.load_state_dict(best["head"])
        if backbone is not None:
            backbone.backbone.load_state_dict(best["backbone"])
    else:
        best_epoch = limit
    if backbone is not None:
        with torch.no_grad():
            cat.hf = backbone()
    strict = predict_probabilities(head, cat, tasks)
    full = predict_probabilities(head, cat, tasks, len(cat.items)) if fixed_epochs is not None else None
    if export_path is not None:
        export_path = Path(export_path)
        export_path.mkdir(parents=True, exist_ok=True)
        checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                      "head_config": asdict(hcfg), "seed": seed, "epochs": best_epoch,
                      "hf_dim": cat.hf.shape[1], "model_key": model_key,
                      "cat1_vocab": cat.cat1_vocab, "cat2_vocab": cat.cat2_vocab,
                      "train_items": train_items, "items": cat.items,
                      "embedding_source": store.revisions.get(model_key)}
        torch.save(checkpoint, export_path / "head.pt")
        head.eval()
        with torch.no_grad():
            learned = head.encode_candidates(cat.hf, cat.cat1, cat.cat2, cat.known).cpu().numpy()
        np.savez_compressed(export_path / "catalog.npz", item_ids=np.array(cat.items),
                            hf=cat.hf.detach().cpu().numpy(), learned=learned,
                            raw_hf=store.get(model_key, cat.items), cat1=cat.cat1.cpu().numpy(),
                            cat2=cat.cat2.cpu().numpy())
        recs = rank_probabilities(strict, train_items, tasks)
        attention_cases = []
        for success in (True, False):
            chosen = [i for i, t in enumerate(tasks)
                      if (next(iter(t[2])) in recs[i][:3]) == success][:3]
            for i in chosen:
                t = tasks[i]
                visible = [x for x in sorted(t[1]) if x in cat.index]
                weights = []
                if visible:
                    ids, mask = pack_tasks([t], cat, cfg.device)
                    with torch.no_grad():
                        _, attn = head.encode_baskets(ids, mask, cat.hf, cat.cat1,
                                                      cat.cat2, return_attn=True)
                    weights = attn[0, :len(visible)].cpu().tolist()
                attention_cases.append({"receipt_id": t[0], "success": success,
                                        "visible": visible, "weights": weights,
                                        "target": next(iter(t[2])), "top3": recs[i][:3]})
        write_json(export_path / "attention_cases.json", attention_cases)
        if backbone is not None:
            backbone.backbone.save_pretrained(export_path / "backbone")
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(HF_MODELS[model_key]["hf_id"],
                                           revision=ft_cfg.revisions.get(model_key)).save_pretrained(export_path / "backbone")
        write_json(export_path / "history.json", hist)
    result = {"probs": strict, "full_probs": full, "items": train_items,
              "full_items": cat.items, "history": hist, "best_epoch": best_epoch}
    del head, cat, backbone, opt, sched, best
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


class EASE:
    """Ridge item-item recommender, zero diagonal, trained on binary baskets."""

    def __init__(self, train, regularization=100.0):
        self.items = sorted({x for basket in train for x in basket})
        self.index = {x: i for i, x in enumerate(self.items)}
        x = np.zeros((len(train), len(self.items)), dtype=np.float64)
        for i, basket in enumerate(train):
            x[i, [self.index[t] for t in basket]] = 1.0
        gram = x.T @ x
        gram.flat[::len(self.items) + 1] += regularization
        inverse = np.linalg.solve(gram, np.eye(len(self.items)))
        self.weights = (-inverse / np.diag(inverse)[None, :]).astype(np.float32)
        np.fill_diagonal(self.weights, 0.0)
        self.fallback = x.sum(0).astype(np.float32)

    def predict(self, tasks):
        x = np.zeros((len(tasks), len(self.items)), dtype=np.float32)
        for i, (_, visible, _, _) in enumerate(tasks):
            x[i, [self.index[t] for t in visible if t in self.index]] = 1
        scores = x @ self.weights
        scores[x.sum(1) == 0] = self.fallback
        return normalize_scores(scores, self.items, tasks)


def normalize_scores(scores, items, tasks):
    """Masked softmax used for native scores, never re-softmax neural probabilities."""
    scores = np.asarray(scores, dtype=np.float64).copy()
    index = {x: i for i, x in enumerate(items)}
    for i, (_, visible, _, _) in enumerate(tasks):
        scores[i, [index[x] for x in visible if x in index]] = -np.inf
    result = np.zeros_like(scores, dtype=np.float64)
    valid = np.isfinite(scores).any(1)
    scores[valid] -= scores[valid].max(1, keepdims=True)
    result[valid] = np.exp(scores[valid])
    result[valid] /= result[valid].sum(1, keepdims=True)
    return result.astype(np.float32)


def rules_probabilities(tasks, items, rules_fn, freq):
    result = np.zeros((len(tasks), len(items)), dtype=np.float32)
    for i, (_, visible, _, _) in enumerate(tasks):
        scores = rules_fn(visible)
        row = np.array([max(0.0, scores.get(x, 0.0)) if x not in visible else 0.0
                        for x in items], dtype=np.float32)
        if not row.any():
            row = np.array([freq[x] if x not in visible else 0.0 for x in items], dtype=np.float32)
        if row.sum() > 0:
            result[i] = row / row.sum()
    return result


def reciprocal_rank_probabilities(probs):
    """Common score scale for blending: normalized reciprocal rank, offset 10.

    Zero-probability candidates (including visible items) keep zero mass.
    Native probability ranking is preserved; avoids arbitrary logit temperatures.
    """
    result = np.zeros_like(probs, dtype=np.float32)
    for i, row in enumerate(probs):
        order = np.argsort(-row, kind="stable")
        order = order[row[order] > 0]
        if len(order):
            weights = 1.0 / (10 + np.arange(1, len(order) + 1))
            result[i, order] = weights / weights.sum()
    return result


def blend_components(probabilities, spec):
    left = probabilities[spec["left"]]
    if spec.get("right") is None:
        return left
    a = spec["alpha"]
    # Explicit endpoints reproduce the pure model, with the same tie behavior.
    if a == 1:
        return left
    if a == 0:
        return probabilities[spec["right"]]
    return (a * reciprocal_rank_probabilities(left)
            + (1 - a) * reciprocal_rank_probabilities(probabilities[spec["right"]]))


def mean_fold_score(folds, probabilities):
    metrics = [metrics_at3(f["tasks"], p, f["items"]) for f, p in zip(folds, probabilities)]
    return {k: float(np.mean([m[k] for m in metrics])) for k in ("hit3", "mrr3")}


def build_temporal_folds(baskets, dates, cfg):
    years = {ts[:4] for ts in dates.values()}
    if len(years) != 1:
        raise ValueError("Данные содержат несколько лет: задайте один год перед запуском")
    months = tuple(sorted(set(cfg.val_months)))
    if not months or max(months) >= cfg.test_month or min(months) <= cfg.train_start_month:
        raise ValueError("Нужно train_start < validation months < test_month")
    folds = []
    for month in (*months, cfg.test_month):
        keys = sorted((k for k in baskets
                       if cfg.train_start_month <= receipt_month(dates[k]) < month),
                      key=lambda k: (dates[k], k))
        train = [baskets[k] for k in keys]
        tasks = build_tasks(baskets, dates, month)
        if not train or not tasks:
            raise ValueError(f"Нет train или многотоварных чеков для месяца {month}")
        freq = Counter(x for basket in train for x in basket)
        folds.append({"month": month, "train": train, "tasks": tasks,
                      "items": sorted(freq), "freq": freq})
    return folds[:-1], folds[-1]


def summarize_groups(method, tasks, recs, freq, n_train, meta, protocol="strict"):
    masks = {
        "all": list(range(len(tasks))),
        "known_target": [i for i, t in enumerate(tasks) if next(iter(t[2])) in freq],
        "cold_target": [i for i, t in enumerate(tasks) if next(iter(t[2])) not in freq],
        "rare_target_1_5": [i for i, t in enumerate(tasks) if 1 <= freq.get(next(iter(t[2])), 0) <= 5],
        "frequent_target_6_plus": [i for i, t in enumerate(tasks) if freq.get(next(iter(t[2])), 0) >= 6],
        "new_visible_context": [i for i, t in enumerate(tasks) if any(x not in freq for x in t[1])],
    }
    for lo, hi, name in [(2, 2, "basket_2"), (3, 4, "basket_3_4"),
                         (5, 9, "basket_5_9"), (10, 10**9, "basket_10_plus")]:
        masks[name] = [i for i, t in enumerate(tasks) if lo <= t[3] <= hi]
    rows = []
    for group, ix in masks.items():
        if ix:
            metrics = [score_single_task(tasks[i][2], recs[i], 3) for i in ix]
            hit = float(np.mean([x["hit"] for x in metrics]))
            mrr = float(np.mean([x["mrr"] for x in metrics]))
        else:
            hit = mrr = float("nan")
        rows.append({"method": method, "protocol": protocol, "group": group,
                     "n": len(ix), "hit3": hit, "mrr3": mrr})
    return rows


def plot_results(out, histories, summary, groups, intervals, meta, artifacts, test, selected,
                 cfg, best_spec):
    charts = Path(out) / "charts"
    charts.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2})
    # Different seeds/folds are kept separate rather than spliced into one curve.
    for model_key in sorted({h["model"] for h in histories}):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        runs = sorted({(h["fold"], h["seed"]) for h in histories if h["model"] == model_key})
        for fold, seed in runs:
            hs = [h for h in histories if h["model"] == model_key and h["fold"] == fold and h["seed"] == seed]
            epochs = [h["epoch"] for h in hs]
            label = f"month={fold}, seed={seed}"
            axes[0].plot(epochs, [h["train_loss"] for h in hs], label=label)
            axes[1].plot(epochs, [h["val_loss"] for h in hs], label=label)
            axes[2].plot(epochs, [100 * h["val_hit3"] for h in hs], label=label)
            axes[3].plot(epochs, [h["val_mrr3"] for h in hs], label=label)
        for ax, title in zip(axes, ("Train CE", "Validation CE (known targets)", "Validation Hit@3, %", "Validation MRR@3")):
            ax.set_title(title)
            ax.set_xlabel("Epoch")
        axes[0].legend(fontsize=6)
        fig.suptitle(model_key)
        fig.tight_layout()
        fig.savefig(charts / f"01_training_{model_key}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(17, max(4, len(summary) * .32)))
    names = [r["method"] for r in summary]
    for ax, field, title in zip(axes, ("hit1", "hit3", "coverage3"),
                               ("Test Hit@1, %", "Test Hit@3, %", "Catalog coverage@3, %")):
        values = [100 * r[field] for r in summary]
        ax.barh(names, values, color=["#0f766e" if x == selected else "#64748b" for x in names])
        ax.invert_yaxis()
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(charts / "02_model_comparison.png", dpi=170)
    plt.close(fig)
    if intervals:
        rows = [r for r in intervals if r["base"] == "popularity"]
        fig, ax = plt.subplots(figsize=(11, max(4, len(rows) * .35)))
        for i, r in enumerate(rows):
            ax.plot([100 * r["low"], 100 * r["high"]], [i, i], color="#0f766e")
            ax.scatter(100 * r["delta"], i, color="#0f766e")
        ax.set_yticks(range(len(rows)), [r["method"] for r in rows])
        ax.axvline(0, linestyle="--", color="gray")
        ax.set_xlabel("Delta Hit@3 vs popularity, percentage points; paired 95% CI")
        fig.tight_layout()
        fig.savefig(charts / "03_bootstrap.png", dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    neural_names = list(artifacts)
    for i, group in enumerate(("known_target", "cold_target")):
        labels, strict, full = [], [], []
        for name in neural_names:
            rs = next(r for r in groups if r["method"] == name and r["protocol"] == "strict" and r["group"] == group)
            rf = next(r for r in groups if r["method"] == name and r["protocol"] == "oracle_full_catalog" and r["group"] == group)
            labels.append(f"{name}\nn={rs['n']}")
            strict.append(100 * rs["hit3"])
            full.append(100 * rf["hit3"])
        x = np.arange(len(labels))
        axes[i].bar(x - .18, strict, .35, label="Historical candidates")
        axes[i].bar(x + .18, full, .35, label="Oracle full catalog")
        axes[i].set_xticks(x, labels, rotation=25, ha="right", fontsize=7)
        axes[i].set_title(f"{group}: Hit@3, %")
        axes[i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(charts / "04_known_and_cold_targets.png", dpi=170)
    plt.close(fig)
    # Inspect correct predictions AND errors using a fixed order, no success-only filter.
    focus = best_spec["left"] if best_spec["left"] in artifacts else next(iter(artifacts), None)
    if focus:
        data = artifacts[focus]
        recs = rank_probabilities(data["probs"], data["items"], test["tasks"])
        cases = []
        for success in (True, False):
            ix = [i for i, t in enumerate(test["tasks"])
                  if (next(iter(t[2])) in recs[i][:3]) == success][:3]
            for i in ix:
                t = test["tasks"][i]
                cases.append({"receipt_id": t[0], "success": success,
                              "visible": [meta[x]["name"] for x in sorted(t[1])],
                              "target": meta[next(iter(t[2]))]["name"],
                              "recommendations": [meta[x]["name"] for x in recs[i][:3]]})
        write_json(Path(out) / "success_and_error_cases.json", {"method": focus, "cases": cases})
        # t-SNE is descriptive only: the panels are independently fitted projections.
        directory = Path(out) / "models" / focus / f"seed_{cfg.seeds[0]}"
        with np.load(directory / "catalog.npz", allow_pickle=False) as archive:
            items = archive["item_ids"].tolist()
            raw, learned = archive["raw_hf"], archive["learned"]
        if len(items) >= 3:
            from sklearn.manifold import TSNE
            colors = sorted({meta[x]["cat1"] for x in items})
            palette = {c: i for i, c in enumerate(colors)}
            labels = [palette[meta[x]["cat1"]] for x in items]
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            for ax, matrix, title in zip(axes, (raw, learned),
                                          ("Frozen text embeddings", "Learned candidate embeddings")):
                xy = TSNE(n_components=2, perplexity=min(30, len(items) - 1),
                          random_state=SEED, init="pca", learning_rate="auto").fit_transform(matrix)
                ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab20", s=10, alpha=.7)
                ax.set_title(title)
            fig.suptitle(f"{focus}: t-SNE (illustration, not a quality metric)")
            fig.tight_layout()
            fig.savefig(charts / "05_embedding_space_tsne.png", dpi=170)
            plt.close(fig)
        attn_cases = json.loads((directory / "attention_cases.json").read_text(encoding="utf-8"))
        usable = [c for c in attn_cases if c["weights"]]
        if usable:
            fig, axes = plt.subplots(len(usable), 1, figsize=(13, 3 * len(usable)), squeeze=False)
            for ax, case in zip(axes[:, 0], usable):
                indices = np.argsort(case["weights"])[-12:]
                names = [meta[case["visible"][i]]["name"][:60] for i in indices]
                ax.barh(names, [case["weights"][i] for i in indices],
                        color="#0f766e" if case["success"] else "#b45309")
                status = "HIT" if case["success"] else "MISS"
                target = meta[case["target"]]["name"][:80]
                top = " | ".join(meta[x]["name"][:35] for x in case["top3"])
                ax.set_title(f"{status}: target={target}\nTop-3: {top}", fontsize=8)
                ax.set_xlabel("Attention weight (first seed; up to 12 visible items)")
            fig.tight_layout()
            fig.savefig(charts / "06_attention_hits_and_errors.png", dpi=170)
            plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, group_names, title in zip(axes,
            (("basket_2", "basket_3_4", "basket_5_9", "basket_10_plus"),
             ("rare_target_1_5", "frequent_target_6_plus", "new_visible_context")),
            ("Basket size", "Frequency / new context")):
        for method in ("popularity", "hybrid", *artifacts, "ease", "selected_system"):
            values = [next(r for r in groups if r["method"] == method and
                           r["protocol"] == "strict" and r["group"] == g) for g in group_names]
            ax.plot(range(len(values)), [100 * r["hit3"] for r in values], marker="o", label=method)
        ax.set_xticks(range(len(group_names)), group_names, rotation=15, ha="right", fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("Hit@3, %")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(charts / "07_segments.png", dpi=170)
    plt.close(fig)


def run_pipeline(cfg):
    if cfg.profile == "smoke":
        cfg.max_epochs, cfg.min_epochs, cfg.patience = 2, 1, 2
        cfg.models, cfg.val_months, cfg.seeds = ("rubert_tiny2",), (9,), (35,)
        cfg.bootstrap_samples = min(cfg.bootstrap_samples, 100)
    if cfg.max_epochs < 1 or cfg.patience < 1 or not cfg.seeds or not cfg.models:
        raise ValueError("Проверьте epochs, patience, seeds, models")
    if len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("Seed должны быть уникальными")
    unknown_models = set(cfg.models) - set(HF_MODELS)
    if unknown_models:
        raise ValueError(f"Неизвестные модели: {unknown_models}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", asdict(cfg))
    import importlib.metadata
    packages = {}
    for name in ("torch", "numpy", "transformers", "sentence-transformers", "matplotlib", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(out / "environment.json", packages)
    if not cfg.test_is_unseen:
        print("Оценка ретроспективная: тестовый месяц уже просматривался. "
              "Для независимой оценки нужны новые отложенные данные.", flush=True)
    baskets, dates, meta = load_baskets(Path(cfg.data))
    folds, test = build_temporal_folds(baskets, dates, cfg)
    split_rows = []
    for f in [*folds, test]:
        cold = sum(next(iter(t[2])) not in f["freq"] for t in f["tasks"])
        split_rows.append({"month": f["month"], "role": "test" if f is test else "validation",
                           "train_receipts": len(f["train"]), "tasks": len(f["tasks"]),
                           "historical_skus": len(f["items"]), "cold_targets": cold,
                           "strict_hit_upper_bound": 1 - cold / len(f["tasks"])})
    write_csv(out / "split_diagnostics.csv", split_rows)
    store = EmbeddingStore(cfg, meta)
    search_rows, histories, choices, val_probs = [], [], {}, {}
    confirmations = []
    epoch_choices = {}
    # Stage A: equal budget per encoder, all head ablations on first seed.
    # Stage B: confirm the chosen head on remaining seeds, without expanding grid.
    for model_key in cfg.models:
        winner, winner_score, winner_runs = None, -1.0, None
        grid = config_grid(cfg.profile, cfg.partial_ft and model_key == "rubert_tiny2")
        for hcfg in grid:
            runs = []
            for f in folds:
                res = train_head(model_key, hcfg, f["train"], f["tasks"], meta, store,
                                 cfg, cfg.seeds[0])
                met = metrics_at3(f["tasks"], res["probs"], f["items"])
                search_rows.append({"model": model_key, "config": hcfg.key,
                                    "fold": f["month"], "seed": cfg.seeds[0],
                                    "best_epoch": res["best_epoch"], **asdict(hcfg), **met})
                runs.append(res)
                write_csv(out / "head_search.csv", search_rows)
            avg = mean_fold_score(folds, [r["probs"] for r in runs])
            if selection_score(avg) > winner_score:
                winner, winner_score, winner_runs = hcfg, selection_score(avg), runs
        choices[model_key] = winner
        per_fold = [[] for _ in folds]
        epoch_choices[model_key] = {}
        for seed in cfg.seeds:
            selected_epochs = []
            for fi, f in enumerate(folds):
                res = winner_runs[fi] if seed == cfg.seeds[0] else train_head(
                    model_key, winner, f["train"], f["tasks"], meta, store, cfg, seed)
                per_fold[fi].append(res["probs"])
                selected_epochs.append(res["best_epoch"])
                met = metrics_at3(f["tasks"], res["probs"], f["items"])
                confirmations.append({"model": model_key, "config": winner.key,
                                      "fold": f["month"], "seed": seed,
                                      "best_epoch": res["best_epoch"], **met})
                for h in res["history"]:
                    histories.append({"model": model_key, "config": winner.key,
                                      "fold": f["month"], "seed": seed, **h})
            # Median across temporal folds; fixed before seeing test outcomes.
            epochs = max(1, int(np.floor(np.median(selected_epochs) + 0.5)))
            epoch_choices[model_key][seed] = epochs
        val_probs[model_key] = [np.mean(p, axis=0) for p in per_fold]
        write_csv(out / "seed_fold_confirmation.csv", confirmations)
        write_csv(out / "training_history.csv", histories)
        write_json(out / "selected_head_configs.json", {k: asdict(v) for k, v in choices.items()})
    # EASE hyperparameter search uses the same validation folds.
    ease_rows, ease_candidates = [], {}
    for reg in (10.0, 30.0, 100.0, 300.0, 1000.0):
        ps = [EASE(f["train"], reg).predict(f["tasks"]) for f in folds]
        met = mean_fold_score(folds, ps)
        ease_rows.append({"regularization": reg, **met})
        ease_candidates[reg] = ps
    best_reg = max(ease_rows, key=lambda x: selection_score(x))["regularization"]
    val_probs["ease"] = ease_candidates[best_reg]
    val_probs["rules_scores"] = []
    for f in folds:
        _, _, rules_fn = build_classical_models(f["train"], meta)
        val_probs["rules_scores"].append(rules_probabilities(f["tasks"], f["items"], rules_fn, f["freq"]))
    write_csv(out / "ease_search.csv", ease_rows)
    neural_keys = list(cfg.models)
    val_probs["neural_mean"] = [np.mean([val_probs[k][i] for k in neural_keys], axis=0)
                                 for i in range(len(folds))]
    # Includes pure models (alpha 0/1) so the ensemble cannot be forced on users.
    candidates = [{"name": k, "left": k, "right": None, "alpha": 1.0}
                  for k in [*neural_keys, "ease", "neural_mean", "rules_scores"]]
    for left in [*neural_keys, "neural_mean"]:
        for right in ("rules_scores", "ease"):
            for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                candidates.append({"name": f"{left}+{right}@{alpha:.1f}",
                                   "left": left, "right": right, "alpha": alpha})
    ensemble_rows = []
    best_spec, best_score = None, -1.0
    for spec in candidates:
        ps = [blend_components({k: p[i] for k, p in val_probs.items()}, spec)
              for i in range(len(folds))]
        met = mean_fold_score(folds, ps)
        ensemble_rows.append({**spec, **met})
        if selection_score(met) > best_score:
            best_spec, best_score = spec, selection_score(met)
    write_csv(out / "ensemble_search.csv", ensemble_rows)
    # Freeze all choices before evaluating the held-out month.
    locked = {"heads": {k: asdict(v) for k, v in choices.items()},
              "epochs_by_seed": epoch_choices, "ease_regularization": best_reg,
              "selected_system": best_spec, "selection": "macro mean of validation months",
              "revisions": store.revisions, "test_is_unseen": cfg.test_is_unseen,
              "data_sha256": sha256(Path(cfg.data).read_bytes()).hexdigest()}
    write_json(out / "locked_selection.json", locked)
    print(f"Выбрана система: {best_spec['name']}. Переобучение на данных до тестового месяца.", flush=True)
    strict_probs, artifacts, per_seed_rows = {}, {}, []
    full_test_catalog = sorted({x for k, basket in baskets.items()
                                if receipt_month(dates[k]) == cfg.test_month for x in basket})
    for model_key in cfg.models:
        results = []
        for seed in cfg.seeds:
            path = out / "models" / model_key / f"seed_{seed}"
            res = train_head(model_key, choices[model_key], test["train"], test["tasks"],
                             meta, store, cfg, seed,
                             fixed_epochs=epoch_choices[model_key][seed], export_path=path,
                             full_catalog_items=full_test_catalog)
            per_seed_rows.append({"model": model_key, "seed": seed,
                                  "epochs": epoch_choices[model_key][seed],
                                  **metrics_at3(test["tasks"], res["probs"], test["items"])})
            results.append(res)
        strict_probs[model_key] = np.mean([r["probs"] for r in results], axis=0)
        artifacts[model_key] = {"probs": strict_probs[model_key], "items": test["items"],
                                "full_probs": np.mean([r["full_probs"] for r in results], axis=0),
                                "full_items": results[0]["full_items"]}
    ease = EASE(test["train"], best_reg)
    strict_probs["ease"] = ease.predict(test["tasks"])
    np.savez_compressed(out / "ease_weights.npz", weights=ease.weights,
                        item_ids=np.array(ease.items), fallback=ease.fallback)
    st, classical, rules_fn = build_classical_models(test["train"], meta)
    strict_probs["rules_scores"] = rules_probabilities(test["tasks"], test["items"], rules_fn, test["freq"])
    strict_probs["neural_mean"] = np.mean([strict_probs[k] for k in neural_keys], axis=0)
    strict_probs["selected_system"] = blend_components(strict_probs, best_spec)
    recs_by_method = {k: [fn(t[1], 10) for t in test["tasks"]] for k, fn in classical.items()}
    recs_by_method.update({k: rank_probabilities(v, test["items"], test["tasks"])
                           for k, v in strict_probs.items()})
    metrics, groups, summary, hit_vectors = [], [], [], {}
    for method, recs in recs_by_method.items():
        rows, hits = evaluate_recommendations(test["tasks"], recs, test["freq"],
                                              len(test["train"]), meta)
        metrics.extend({"method": method, "protocol": "strict", **r} for r in rows)
        r1 = next(r for r in rows if r["k"] == 1)
        r3 = next(r for r in rows if r["k"] == 3)
        summary.append({"method": method, "hit1": r1["hit"], "hit3": r3["hit"],
                        "mrr3": r3["mrr"], "coverage3": r3["coverage"], "n": r3["n"]})
        hit_vectors[method] = hits[3]
        groups.extend(summarize_groups(method, test["tasks"], recs, test["freq"],
                                        len(test["train"]), meta))
    for method, artifact in artifacts.items():
        full_recs = rank_probabilities(artifact["full_probs"], artifact["full_items"], test["tasks"])
        rows, _ = evaluate_recommendations(test["tasks"], full_recs, test["freq"],
                                            len(test["train"]), meta)
        for r in rows:
            # Full catalog coverage must use the full catalog denominator.
            r["catalog"] = len(artifact["full_items"])
            r["coverage"] = r["sku"] / max(1, r["catalog"])
        metrics.extend({"method": method, "protocol": "oracle_full_catalog", **r} for r in rows)
        groups.extend(summarize_groups(method, test["tasks"], full_recs, test["freq"],
                                        len(test["train"]), meta, "oracle_full_catalog"))
    intervals = []
    for base in dict.fromkeys(("popularity", "hybrid", "multilingual_e5_small", "selected_system")):
        if base not in hit_vectors:
            continue
        for method, hits in hit_vectors.items():
            if method != base:
                intervals.append({"base": base, "method": method,
                                  **paired_bootstrap(hit_vectors[base], hits,
                                                     n_boot=cfg.bootstrap_samples)})
    write_csv(out / "test_summary.csv", summary)
    write_csv(out / "test_metrics.csv", metrics)
    write_csv(out / "test_groups.csv", groups)
    write_csv(out / "test_seed_metrics.csv", per_seed_rows)
    stability = []
    for model_key in cfg.models:
        rows = [r for r in confirmations if r["model"] == model_key]
        for month in cfg.val_months:
            subset = [r for r in rows if r["fold"] == month]
            for metric in ("hit3", "mrr3"):
                values = [r[metric] for r in subset]
                stability.append({"model": model_key, "split": f"validation_{month}",
                                  "metric": metric, "n_seeds": len(values),
                                  "mean": float(np.mean(values)),
                                  "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
        for metric in ("hit3", "mrr3"):
            values = [r[metric] for r in per_seed_rows if r["model"] == model_key]
            stability.append({"model": model_key, "split": "test", "metric": metric,
                              "n_seeds": len(values), "mean": float(np.mean(values)),
                              "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
    write_csv(out / "seed_stability.csv", stability)
    write_csv(out / "paired_bootstrap.csv", intervals)
    write_json(out / "catalog_meta.json", meta)
    write_json(out / "train_frequency.json", dict(test["freq"]))
    # Keep held-out predictions for error analysis / future paired comparisons.
    write_json(out / "test_predictions.json", {"tasks": [
        {"receipt_id": t[0], "visible": sorted(t[1]), "target": sorted(t[2]), "basket_size": t[3]}
        for t in test["tasks"]], "recommendations": recs_by_method})
    plot_results(out, histories, summary, groups, intervals, meta, artifacts, test,
                 "selected_system", cfg, best_spec)
    write_json(out / "model_config.json", {**locked, "run": asdict(cfg), "summary": summary})
    print("\nРезультаты (исторический каталог):", flush=True)
    for row in summary:
        print(f"{row['method']:45s} Hit@3={row['hit3']:.2%} MRR@3={row['mrr3']:.4f}")
    print(f"\nСохранено в {out.resolve()}", flush=True)
    return {"config": locked, "summary": summary, "output": str(out.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="output_v2")
    parser.add_argument("--profile", choices=("smoke", "standard", "full"), default="standard")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[35, 71, 123])
    parser.add_argument("--val-months", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--test-month", type=int, default=10)
    parser.add_argument("--train-start-month", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=list(HF_MODELS), default=list(HF_MODELS))
    parser.add_argument("--partial-ft", action="store_true", help="Head warmup + last ruBERT block only")
    parser.add_argument("--test-is-unseen", action="store_true", help="Use only for genuinely uninspected data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    cfg = RunConfig(data=args.data, out=args.out, profile=args.profile,
                    max_epochs=args.epochs, patience=args.patience, min_epochs=args.min_epochs,
                    seeds=tuple(args.seeds), val_months=tuple(args.val_months),
                    test_month=args.test_month, train_start_month=args.train_start_month,
                    models=tuple(args.models), partial_ft=args.partial_ft,
                    test_is_unseen=args.test_is_unseen, device=args.device,
                    batch_size=args.batch_size)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
