"""Belnap four-state Zipfian HashTrace and L3 NNLS router.

Routes prefixes across up to 1,024+ Microfiche tiles using a two-stage
pipeline:
1. Stage 1: K6 keyed Blake2b DF-capped IDF inverted index over
   48-token / 160-byte sub-windows with per-tile calibrated thresholds
   and Unicode script-block partitioning (`ord > 0x036F`).
2. Stage 2 (optional): Projected-gradient NNLS over the Stage-1
   top-<=4 shortlist in 16-D L3 candle space, capped at `<= 2` active
   tiles for a branchless Rank-6 slab.

Belnap states emitted:
- `"[00]"`: Out-of-distribution abstain (mount zero tiles; 0.0 drift).
- `"[10]"`: Pure single-domain mount (top-1 tile).
- `"[11]"`: Mixed-domain superposition (two weighted tiles).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class BelnapRouteDecision:
    """Routing decision returned by `BelnapZipfianRouter.route`.

    Attributes:
        state: Belnap routing state (`"[00]"`, `"[10]"`, or `"[11]"`).
        channel: Channel used for Stage-1 scoring (`"tok"` or `"dual"`).
        shortlist: Ranked `(domain, score_ratio)` pairs after Stage 1.
        active_tiles: Final `(domain, weight)` pairs (0, 1, or 2 items)
            summing to 1.0 when non-empty.
        posting_visits: Total inverted-index posting entries visited.
    """

    state: str
    channel: str
    shortlist: Tuple[Tuple[str, float], ...]
    active_tiles: Tuple[Tuple[str, float], ...]
    posting_visits: int


def nnls_top2_unmix(
    query_vec: np.ndarray,
    candles: Mapping[str, np.ndarray],
    candidate_domains: Sequence[str],
    min_second_weight: float = 0.22,
    n_iters: int = 80,
) -> List[Tuple[str, float]]:
    """Unmix a query vector over shortlisted candles into <=2 tiles.

    Runs projected-gradient non-negative least squares (NNLS) over the
    unit-normalized candidate domain candles and keeps at most two
    domains whose second normalized weight clears `min_second_weight`.

    Args:
        query_vec: One-dimensional query representation vector.
        candles: Mapping from domain name to reference candle vector.
        candidate_domains: Shortlisted domain names from Stage 1.
        min_second_weight: Minimum normalized weight required to retain
            a second active tile for `"[11]"` superposition.
        n_iters: Number of projected-gradient iterations.

    Returns:
        List of one or two `(domain, weight)` pairs summing to 1.0, or
        an empty list if no candidate exists in `candles`.
    """
    cands = [dom for dom in candidate_domains if dom in candles]
    if not cands:
        return []
    q_vec = np.asarray(query_vec, dtype=np.float64)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm <= 1e-12:
        return [(cands[0], 1.0)]
    q_vec = q_vec / q_norm

    mat_c = np.stack(
        [np.asarray(candles[dom], dtype=np.float64) for dom in cands],
        axis=1,
    )
    mat_c = mat_c / np.clip(
        np.linalg.norm(mat_c, axis=0, keepdims=True), 1e-12, None
    )
    gram = mat_c.T @ mat_c
    rhs = mat_c.T @ q_vec
    lipschitz = float(np.linalg.norm(gram, ord=2)) + 1e-8
    step = 1.0 / lipschitz
    weights = np.zeros(len(cands), dtype=np.float64)
    for _ in range(n_iters):
        weights = np.maximum(0.0, weights - step * (gram @ weights - rhs))

    total_w = float(weights.sum())
    if total_w <= 1e-12:
        best = int(np.argmax(rhs))
        return [(cands[best], 1.0)]
    weights = weights / total_w
    order = np.argsort(-weights)
    top = [(cands[int(order[0])], float(weights[int(order[0])]))]
    if len(order) > 1 and float(weights[int(order[1])]) >= min_second_weight:
        top.append((cands[int(order[1])], float(weights[int(order[1])])))
    norm = sum(val for _, val in top)
    return [(dom, round(val / norm, 6)) for dom, val in top]


def _non_latin_non_ipa_frac(text: str) -> float:
    """Return fraction of leading characters above U+036F."""
    sample = text[:450]
    if not sample:
        return 0.0
    count = sum(1 for ch in sample if ord(ch) > 0x036F)
    return count / float(len(sample))


class BelnapZipfianRouter:
    """Two-stage Belnap four-state Zipfian inverted-index router.

    Supports K=1..1,024+ Microfiche tiles with DF-capped posting lists,
    IDF stop-gram weighting, per-tile calibrated thresholds, and
    max-over-subwindow scoring.
    """

    def __init__(
        self,
        salt: bytes = b"atlas-belnap-k6-v1",
        df_cap: int = 32,
        tok_subwindow: int = 48,
        byte_subwindow: int = 160,
        shortlist_k: int = 4,
    ) -> None:
        """Initialize an empty Belnap Zipfian router.

        Args:
            salt: Keyed Blake2b salt defending against bucket collisions.
            df_cap: Maximum document frequency retained per n-gram.
            tok_subwindow: Token sub-window length for max-window score.
            byte_subwindow: UTF-8 byte sub-window length for non-Latin.
            shortlist_k: Maximum Stage-1 candidates passed to Stage 2.
        """
        self.salt = salt
        self.df_cap = int(df_cap)
        self.tok_subwindow = int(tok_subwindow)
        self.byte_subwindow = int(byte_subwindow)
        self.shortlist_k = int(shortlist_k)
        self.tok_orders = (2, 3, 4)
        self.byte_orders = (3, 4)
        self.tok_w = {2: 0.20, 3: 0.35, 4: 0.45}
        self.byte_w = {3: 0.45, 4: 0.55}

        self.domains: List[str] = []
        self._raw_tok: Dict[str, Dict[int, Set[int]]] = {}
        self._raw_byte: Dict[str, Dict[int, Set[int]]] = {}
        self._tok_postings: Dict[int, Dict[int, List[int]]] = {
            order: {} for order in self.tok_orders
        }
        self._byte_postings: Dict[int, Dict[int, List[int]]] = {
            order: {} for order in self.byte_orders
        }
        self._tok_idf: Dict[int, Dict[int, float]] = {
            order: {} for order in self.tok_orders
        }
        self._byte_idf: Dict[int, Dict[int, float]] = {
            order: {} for order in self.byte_orders
        }
        self.per_tile_tok_thresh: Dict[str, float] = {}
        self.per_tile_byte_thresh: Dict[str, float] = {}
        self._compiled = False

    def _sig_bytes(self, chunk: bytes | memoryview) -> int:
        """Compute keyed 64-bit Blake2b signature for a byte slice."""
        digest = hashlib.blake2b(chunk, digest_size=8, key=self.salt).digest()
        return int.from_bytes(digest, "little")

    def _sig_toks(self, toks: Tuple[int, ...]) -> int:
        """Compute keyed 64-bit Blake2b signature for a token tuple."""
        packed = struct.pack(
            f"<{len(toks)}I", *(int(tok) & 0xFFFFFFFF for tok in toks)
        )
        digest = hashlib.blake2b(packed, digest_size=8, key=self.salt).digest()
        return int.from_bytes(digest, "little")

    def _tok_sigs_by_order(
        self,
        seq: Sequence[int],
    ) -> Dict[int, List[int]]:
        """Precompute keyed Blake2b token n-gram signatures from one pack."""
        n = len(seq)
        if n == 0:
            return {order: [] for order in self.tok_orders}
        packed = struct.pack(f"<{n}I", *(int(t) & 0xFFFFFFFF for t in seq))
        b2 = hashlib.blake2b
        fb = int.from_bytes
        salt = self.salt
        out: Dict[int, List[int]] = {}
        for order in self.tok_orders:
            limit = max(n - order + 1, 0)
            span = order * 4
            out[order] = [
                fb(
                    b2(
                        packed[idx * 4 : idx * 4 + span],
                        digest_size=8,
                        key=salt,
                    ).digest(),
                    "little",
                )
                for idx in range(limit)
            ]
        return out

    def _byte_sigs_by_order(self, raw_b: bytes) -> Dict[int, List[int]]:
        """Precompute keyed Blake2b byte n-gram signatures once per input."""
        n = len(raw_b)
        if n == 0:
            return {order: [] for order in self.byte_orders}
        b2 = hashlib.blake2b
        fb = int.from_bytes
        salt = self.salt
        out: Dict[int, List[int]] = {}
        for order in self.byte_orders:
            limit = max(n - order + 1, 0)
            out[order] = [
                fb(
                    b2(
                        raw_b[idx : idx + order], digest_size=8, key=salt
                    ).digest(),
                    "little",
                )
                for idx in range(limit)
            ]
        return out

    def add_domain(
        self,
        domain: str,
        texts: Sequence[str],
        token_seqs: Sequence[Sequence[int]],
    ) -> None:
        """Register training texts and token sequences for one domain.

        Args:
            domain: Unique domain/tile identifier.
            texts: Representative UTF-8 text snippets for byte indexing.
            token_seqs: Token-ID sequences for token n-gram indexing.
        """
        if domain not in self._raw_tok:
            self.domains.append(domain)
            self._raw_tok[domain] = {o: set() for o in self.tok_orders}
            self._raw_byte[domain] = {o: set() for o in self.byte_orders}
        for seq in token_seqs:
            sigs = self._tok_sigs_by_order(seq)
            for order in self.tok_orders:
                self._raw_tok[domain][order].update(sigs[order])
        for txt in texts:
            raw_b = txt[:450].encode("utf-8", errors="ignore")
            bsigs = self._byte_sigs_by_order(raw_b)
            for order in self.byte_orders:
                self._raw_byte[domain][order].update(bsigs[order])
        self._compiled = False

    def compile_index(
        self,
        negative_texts: Sequence[str] = (),
        negative_token_seqs: Sequence[Sequence[int]] = (),
        tok_margin: float = 0.008,
        byte_margin: float = 0.04,
        tok_floor: float = 0.015,
        byte_floor: float = 0.14,
    ) -> None:
        """Build DF-capped IDF postings and per-tile OOD thresholds.

        Args:
            negative_texts: Negative-control texts for byte calibration.
            negative_token_seqs: Negative-control token sequences.
            tok_margin: Safety margin added above negative token max.
            byte_margin: Safety margin added above negative byte max.
            tok_floor: Minimum threshold per tile on the token channel.
            byte_floor: Minimum threshold per tile on the byte channel.
        """
        n_dom = max(len(self.domains), 1)
        for order in self.tok_orders:
            tmp: Dict[int, List[int]] = defaultdict(list)
            for tid, dom in enumerate(self.domains):
                for sig in self._raw_tok[dom][order]:
                    tmp[sig].append(tid)
            self._tok_postings[order] = {
                sig: tids for sig, tids in tmp.items()
                if len(tids) <= self.df_cap
            }
            self._tok_idf[order] = {
                sig: math.log((n_dom + 1.0) / (len(tids) + 1.0)) + 1.0
                for sig, tids in self._tok_postings[order].items()
            }

        for order in self.byte_orders:
            tmp_b: Dict[int, List[int]] = defaultdict(list)
            for tid, dom in enumerate(self.domains):
                for sig in self._raw_byte[dom][order]:
                    tmp_b[sig].append(tid)
            self._byte_postings[order] = {
                sig: tids for sig, tids in tmp_b.items()
                if len(tids) <= self.df_cap
            }
            self._byte_idf[order] = {
                sig: math.log((n_dom + 1.0) / (len(tids) + 1.0)) + 1.0
                for sig, tids in self._byte_postings[order].items()
            }

        self._compiled = True

        neg_tok_max = {dom: 0.0 for dom in self.domains}
        neg_byte_max = {dom: 0.0 for dom in self.domains}
        for seq in negative_token_seqs:
            scores, _ = self._score_tok_subwindows(seq)
            for dom, val in scores.items():
                if val > neg_tok_max[dom]:
                    neg_tok_max[dom] = val
        for txt in negative_texts:
            scores, _ = self._score_byte_subwindows(txt)
            for dom, val in scores.items():
                if val > neg_byte_max[dom]:
                    neg_byte_max[dom] = val

        self.per_tile_tok_thresh = {
            dom: max(tok_floor, neg_tok_max[dom] + tok_margin)
            for dom in self.domains
        }
        self.per_tile_byte_thresh = {
            dom: max(byte_floor, neg_byte_max[dom] + byte_margin)
            for dom in self.domains
        }

    def _score_tok_window_sigs(
        self,
        sigs: Dict[int, List[int]],
        start: int,
        win_len: int,
    ) -> Tuple[Dict[str, float], int]:
        """Score a single token window slice using precomputed signatures."""
        acc: Dict[int, float] = defaultdict(float)
        visits = 0
        for order in self.tok_orders:
            post = self._tok_postings[order]
            idf = self._tok_idf[order]
            n_ngrams = max(win_len - order + 1, 0)
            weight = self.tok_w[order] / float(max(n_ngrams, 1))
            order_sigs = sigs[order]
            for sig in order_sigs[start : start + n_ngrams]:
                tids = post.get(sig)
                if tids is not None:
                    contrib = weight * idf[sig]
                    visits += len(tids)
                    for tid in tids:
                        acc[tid] += contrib
        return {self.domains[tid]: val for tid, val in acc.items()}, visits

    def _score_tok_window(
        self,
        seq: Sequence[int],
    ) -> Tuple[Dict[str, float], int]:
        """Score a single token window against the inverted index."""
        sigs = self._tok_sigs_by_order(seq)
        return self._score_tok_window_sigs(sigs, 0, len(seq))

    def _score_tok_subwindows(
        self,
        seq: Sequence[int],
    ) -> Tuple[Dict[str, float], int]:
        """Compute max token-channel score across overlapping windows."""
        sigs = self._tok_sigs_by_order(seq)
        n = len(seq)
        if n <= self.tok_subwindow:
            return self._score_tok_window_sigs(sigs, 0, n)
        best: Dict[str, float] = {}
        total_visits = 0
        stride = max(self.tok_subwindow // 2, 1)
        for start in range(0, n - self.tok_subwindow + 1, stride):
            sc, vis = self._score_tok_window_sigs(
                sigs, start, self.tok_subwindow
            )
            total_visits += vis
            for dom, val in sc.items():
                if val > best.get(dom, 0.0):
                    best[dom] = val
        sc, vis = self._score_tok_window_sigs(
            sigs, n - self.tok_subwindow, self.tok_subwindow
        )
        total_visits += vis
        for dom, val in sc.items():
            if val > best.get(dom, 0.0):
                best[dom] = val
        return best, total_visits

    def _score_byte_window_sigs(
        self,
        sigs: Dict[int, List[int]],
        start: int,
        win_len: int,
    ) -> Tuple[Dict[str, float], int]:
        """Score a single byte window slice using precomputed signatures."""
        acc: Dict[int, float] = defaultdict(float)
        visits = 0
        for order in self.byte_orders:
            post = self._byte_postings[order]
            idf = self._byte_idf[order]
            n_ngrams = max(win_len - order + 1, 0)
            weight = self.byte_w[order] / float(max(n_ngrams, 1))
            order_sigs = sigs[order]
            for sig in order_sigs[start : start + n_ngrams]:
                tids = post.get(sig)
                if tids is not None:
                    contrib = weight * idf[sig]
                    visits += len(tids)
                    for tid in tids:
                        acc[tid] += contrib
        return {self.domains[tid]: val for tid, val in acc.items()}, visits

    def _score_byte_window(
        self,
        raw_b: bytes,
    ) -> Tuple[Dict[str, float], int]:
        """Score a single UTF-8 byte window against the byte index."""
        sigs = self._byte_sigs_by_order(raw_b)
        return self._score_byte_window_sigs(sigs, 0, len(raw_b))

    def _score_byte_subwindows(
        self,
        text: str,
    ) -> Tuple[Dict[str, float], int]:
        """Compute max byte-channel score across overlapping windows."""
        raw_b = text[:640].encode("utf-8", errors="ignore")
        sigs = self._byte_sigs_by_order(raw_b)
        n = len(raw_b)
        if n <= self.byte_subwindow:
            return self._score_byte_window_sigs(sigs, 0, n)
        best: Dict[str, float] = {}
        total_visits = 0
        stride = max(self.byte_subwindow // 2, 1)
        for start in range(0, n - self.byte_subwindow + 1, stride):
            sc, vis = self._score_byte_window_sigs(
                sigs, start, self.byte_subwindow
            )
            total_visits += vis
            for dom, val in sc.items():
                if val > best.get(dom, 0.0):
                    best[dom] = val
        sc, vis = self._score_byte_window_sigs(
            sigs, n - self.byte_subwindow, self.byte_subwindow
        )
        total_visits += vis
        for dom, val in sc.items():
            if val > best.get(dom, 0.0):
                best[dom] = val
        return best, total_visits

    def route(
        self,
        text: str,
        token_seq: Sequence[int],
        l3_query_vec: Optional[np.ndarray] = None,
        l3_candles: Optional[Mapping[str, np.ndarray]] = None,
    ) -> BelnapRouteDecision:
        """Route a causal prefix through Stage-1 and optional Stage-2.

        Args:
            text: Prefix UTF-8 string.
            token_seq: Prefix token-ID sequence.
            l3_query_vec: Optional 16-D causal L3 query vector.
            l3_candles: Optional mapping of domain names to 16-D candles.

        Returns:
            A `BelnapRouteDecision` specifying state, shortlist, and
            active tile weights.
        """
        if not self._compiled:
            self.compile_index()

        nl_frac = _non_latin_non_ipa_frac(text)
        passing: Dict[str, float] = {}
        visits = 0
        if nl_frac >= 0.12:
            channel = "dual"
            bsc, b_vis = self._score_byte_subwindows(text)
            tsc, t_vis = self._score_tok_subwindows(token_seq)
            visits = b_vis + t_vis
            for dom, val in bsc.items():
                thr = self.per_tile_byte_thresh.get(dom, 0.14)
                if val >= thr:
                    passing[dom] = max(passing.get(dom, 0.0), val / thr)
            for dom, val in tsc.items():
                thr = self.per_tile_tok_thresh.get(dom, 0.015)
                if val >= thr:
                    passing[dom] = max(passing.get(dom, 0.0), val / thr)
        else:
            channel = "tok"
            tsc, visits = self._score_tok_subwindows(token_seq)
            for dom, val in tsc.items():
                thr = self.per_tile_tok_thresh.get(dom, 0.015)
                if val >= thr:
                    passing[dom] = val / thr

        if not passing:
            return BelnapRouteDecision(
                state="[00]",
                channel=channel,
                shortlist=(),
                active_tiles=(),
                posting_visits=visits,
            )

        ranked = sorted(passing.items(), key=lambda kv: -kv[1])[
            : self.shortlist_k
        ]
        shortlist = tuple((dom, round(val, 5)) for dom, val in ranked)

        if (
            l3_query_vec is not None
            and l3_candles is not None
            and len(ranked) >= 2
        ):
            active = nnls_top2_unmix(
                l3_query_vec, l3_candles, [dom for dom, _ in ranked]
            )
            state = "[11]" if len(active) >= 2 else "[10]"
            return BelnapRouteDecision(
                state=state,
                channel=channel,
                shortlist=shortlist,
                active_tiles=tuple(active),
                posting_visits=visits,
            )

        if len(ranked) >= 2 and ranked[1][1] >= 0.65 * ranked[0][1]:
            tot = ranked[0][1] + ranked[1][1]
            active_pair = (
                (ranked[0][0], round(ranked[0][1] / tot, 6)),
                (ranked[1][0], round(ranked[1][1] / tot, 6)),
            )
            return BelnapRouteDecision(
                state="[11]",
                channel=channel,
                shortlist=shortlist,
                active_tiles=active_pair,
                posting_visits=visits,
            )

        return BelnapRouteDecision(
            state="[10]",
            channel=channel,
            shortlist=shortlist,
            active_tiles=((ranked[0][0], 1.0),),
            posting_visits=visits,
        )
