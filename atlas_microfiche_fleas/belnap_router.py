"""Atomic Belnap 4-State Zipfian K=1,024 HashTrace + Causal L3 16-D NNLS Superposition Router.

Verified live-silicon laws (#8047, #8120, #8131, #8135, #8137, #8140, #8149, #8160):
- Belnap 4-state semantics:
    [00] = OOD abstain (mount zero Microfiche tiles -> exact 0.000000 drift; 96/96 FR/ES/IT abstain across 4 families)
    [01] / [10] = single-domain pure mount (top-1 tile)
    [11] = mixed-domain superposition (<=2 active tiles via NNLS weights for branchless Rank-6 slab)
- K6 logged-seed Blake2b keyed hashing defeats adversarial bucket collision (1,000x peak load cut, #8014).
- Unicode script-block partitioning (ord > 0x036F) cleanly separates Latin/IPA (U+0250..02FF) from Greek,
  Arabic, Cyrillic, and CJK scripts without cross-script interference (#8134, #8140).
- Zipfian scale law at K=1,024 tiles (#8135, #8137):
    * DF-cap (posting list length <= df_max=32) + IDF weighting cuts posting visits 47.94x (42,184 -> 880/query).
    * Per-tile calibrated thresholds (`tok_thresh[tid]`, 4B/tile) replace global monotonic max (which starves domains at K=1024).
    * Max-over-48-token / 160-byte sub-window scoring prevents 50/50 mixed prompts from diluting recall (90.0% mix_both).
- Stage 2 causal L3 16-D NNLS unmixing runs ONLY over the Stage-1 top-<=4 shortlist (never unconstrained over 1,024 tiles,
  which collapsed to 16.7% in #8131).
"""
from __future__ import annotations

import hashlib
import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BelnapRouteDecision:
    state: str                          # "[00]" | "[10]" | "[11]"
    channel: str                        # "tok" | "byte" | "dual"
    shortlist: Tuple[Tuple[str, float], ...]
    active_tiles: Tuple[Tuple[str, float], ...]  # up to 2 (domain, weight) pairs for Rank-6 slab
    posting_visits: int


def nnls_top2_unmix(
    query_vec: np.ndarray,
    candles: Mapping[str, np.ndarray],
    candidate_domains: Sequence[str],
    min_second_weight: float = 0.22,
    n_iters: int = 80,
) -> List[Tuple[str, float]]:
    """Projected-gradient NNLS over <=4 shortlisted 16-D candles, capped at <=2 active tiles for Rank-6 slab."""
    cands = [d for d in candidate_domains if d in candles]
    if not cands:
        return []
    q = np.asarray(query_vec, dtype=np.float64)
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        return [(cands[0], 1.0)]
    q = q / qn

    C = np.stack([np.asarray(candles[d], dtype=np.float64) for d in cands], axis=1)  # [D, K]
    C = C / np.clip(np.linalg.norm(C, axis=0, keepdims=True), 1e-12, None)
    G = C.T @ C
    b = C.T @ q
    L = float(np.linalg.norm(G, ord=2)) + 1e-8
    lr = 1.0 / L
    w = np.zeros(len(cands), dtype=np.float64)
    for _ in range(n_iters):
        w = np.maximum(0.0, w - lr * (G @ w - b))

    s = float(w.sum())
    if s <= 1e-12:
        # Fallback to highest cosine candidate
        best = int(np.argmax(b))
        return [(cands[best], 1.0)]
    w = w / s
    order = np.argsort(-w)
    top = [(cands[int(order[0])], float(w[int(order[0])]))]
    if len(order) > 1 and float(w[int(order[1])]) >= min_second_weight:
        top.append((cands[int(order[1])], float(w[int(order[1])])))
    tot = sum(val for _, val in top)
    return [(d, round(val / tot, 6)) for d, val in top]


def _non_latin_non_ipa_frac(text: str) -> float:
    s = text[:450]
    if not s:
        return 0.0
    return sum(1 for ch in s if ord(ch) > 0x036F) / float(len(s))


class BelnapZipfianRouter:
    """Two-stage Belnap 4-state Zipfian inverted-index router supporting K=1..1,024+ Microfiche tiles."""

    def __init__(
        self,
        salt: bytes = b"atlas-belnap-k6-v1",
        df_cap: int = 32,
        tok_subwindow: int = 48,
        byte_subwindow: int = 160,
        shortlist_k: int = 4,
    ):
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
        self._raw_tok: Dict[str, Dict[int, set]] = {}
        self._raw_byte: Dict[str, Dict[int, set]] = {}
        self._tok_postings: Dict[int, Dict[int, List[int]]] = {o: {} for o in self.tok_orders}
        self._byte_postings: Dict[int, Dict[int, List[int]]] = {o: {} for o in self.byte_orders}
        self._tok_idf: Dict[int, Dict[int, float]] = {o: {} for o in self.tok_orders}
        self._byte_idf: Dict[int, Dict[int, float]] = {o: {} for o in self.byte_orders}
        self.per_tile_tok_thresh: Dict[str, float] = {}
        self.per_tile_byte_thresh: Dict[str, float] = {}
        self._compiled = False

    def _sig_bytes(self, chunk: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(chunk, digest_size=8, key=self.salt).digest(), "little")

    def _sig_toks(self, toks: Tuple[int, ...]) -> int:
        h = hashlib.blake2b(digest_size=8, key=self.salt)
        for t in toks:
            h.update(struct.pack("<I", int(t) & 0xFFFFFFFF))
        return int.from_bytes(h.digest(), "little")

    def add_domain(self, domain: str, texts: Sequence[str], token_seqs: Sequence[Sequence[int]]) -> None:
        if domain not in self._raw_tok:
            self.domains.append(domain)
            self._raw_tok[domain] = {o: set() for o in self.tok_orders}
            self._raw_byte[domain] = {o: set() for o in self.byte_orders}
        for seq in token_seqs:
            for o in self.tok_orders:
                for i in range(max(len(seq) - o + 1, 0)):
                    self._raw_tok[domain][o].add(self._sig_toks(tuple(seq[i : i + o])))
        for txt in texts:
            b = txt[:450].encode("utf-8", errors="ignore")
            for o in self.byte_orders:
                for i in range(max(len(b) - o + 1, 0)):
                    self._raw_byte[domain][o].add(self._sig_bytes(b[i : i + o]))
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
        """Build DF-capped IDF inverted postings and calibrate per-tile thresholds on negative controls."""
        n_dom = max(len(self.domains), 1)
        for o in self.tok_orders:
            tmp: Dict[int, List[int]] = defaultdict(list)
            for tid, d in enumerate(self.domains):
                for h in self._raw_tok[d][o]:
                    tmp[h].append(tid)
            self._tok_postings[o] = {h: tids for h, tids in tmp.items() if len(tids) <= self.df_cap}
            self._tok_idf[o] = {h: math.log((n_dom + 1.0) / (len(tids) + 1.0)) + 1.0 for h, tids in self._tok_postings[o].items()}

        for o in self.byte_orders:
            tmp_b: Dict[int, List[int]] = defaultdict(list)
            for tid, d in enumerate(self.domains):
                for h in self._raw_byte[d][o]:
                    tmp_b[h].append(tid)
            self._byte_postings[o] = {h: tids for h, tids in tmp_b.items() if len(tids) <= self.df_cap}
            self._byte_idf[o] = {h: math.log((n_dom + 1.0) / (len(tids) + 1.0)) + 1.0 for h, tids in self._byte_postings[o].items()}

        self._compiled = True

        # Calibrate per-tile thresholds (4B/tile) — never one global monotonic ceiling!
        neg_tok_max = {d: 0.0 for d in self.domains}
        neg_byte_max = {d: 0.0 for d in self.domains}
        for seq in negative_token_seqs:
            sc, _ = self._score_tok_subwindows(seq)
            for d, v in sc.items():
                if v > neg_tok_max[d]:
                    neg_tok_max[d] = v
        for txt in negative_texts:
            sc, _ = self._score_byte_subwindows(txt)
            for d, v in sc.items():
                if v > neg_byte_max[d]:
                    neg_byte_max[d] = v

        self.per_tile_tok_thresh = {d: max(tok_floor, neg_tok_max[d] + tok_margin) for d in self.domains}
        self.per_tile_byte_thresh = {d: max(byte_floor, neg_byte_max[d] + byte_margin) for d in self.domains}

    def _score_tok_window(self, seq: Sequence[int]) -> Tuple[Dict[str, float], int]:
        acc: Dict[int, float] = defaultdict(float)
        visits = 0
        for o in self.tok_orders:
            post = self._tok_postings[o]
            idf = self._tok_idf[o]
            tot = max(len(seq) - o + 1, 1)
            w_o = self.tok_w[o] / float(tot)
            for i in range(max(len(seq) - o + 1, 0)):
                h = self._sig_toks(tuple(seq[i : i + o]))
                tids = post.get(h)
                if tids is not None:
                    val = w_o * idf[h]
                    visits += len(tids)
                    for tid in tids:
                        acc[tid] += val
        return {self.domains[tid]: val for tid, val in acc.items()}, visits

    def _score_tok_subwindows(self, seq: Sequence[int]) -> Tuple[Dict[str, float], int]:
        if len(seq) <= self.tok_subwindow:
            return self._score_tok_window(seq)
        best: Dict[str, float] = {}
        total_visits = 0
        stride = max(self.tok_subwindow // 2, 1)
        for st in range(0, len(seq) - self.tok_subwindow + 1, stride):
            sc, vis = self._score_tok_window(seq[st : st + self.tok_subwindow])
            total_visits += vis
            for d, v in sc.items():
                if v > best.get(d, 0.0):
                    best[d] = v
        # Ensure tail window covered
        sc, vis = self._score_tok_window(seq[-self.tok_subwindow :])
        total_visits += vis
        for d, v in sc.items():
            if v > best.get(d, 0.0):
                best[d] = v
        return best, total_visits

    def _score_byte_window(self, b: bytes) -> Tuple[Dict[str, float], int]:
        acc: Dict[int, float] = defaultdict(float)
        visits = 0
        for o in self.byte_orders:
            post = self._byte_postings[o]
            idf = self._byte_idf[o]
            tot = max(len(b) - o + 1, 1)
            w_o = self.byte_w[o] / float(tot)
            for i in range(max(len(b) - o + 1, 0)):
                h = self._sig_bytes(b[i : i + o])
                tids = post.get(h)
                if tids is not None:
                    val = w_o * idf[h]
                    visits += len(tids)
                    for tid in tids:
                        acc[tid] += val
        return {self.domains[tid]: val for tid, val in acc.items()}, visits

    def _score_byte_subwindows(self, text: str) -> Tuple[Dict[str, float], int]:
        b = text[:640].encode("utf-8", errors="ignore")
        if len(b) <= self.byte_subwindow:
            return self._score_byte_window(b)
        best: Dict[str, float] = {}
        total_visits = 0
        stride = max(self.byte_subwindow // 2, 1)
        for st in range(0, len(b) - self.byte_subwindow + 1, stride):
            sc, vis = self._score_byte_window(b[st : st + self.byte_subwindow])
            total_visits += vis
            for d, v in sc.items():
                if v > best.get(d, 0.0):
                    best[d] = v
        sc, vis = self._score_byte_window(b[-self.byte_subwindow :])
        total_visits += vis
        for d, v in sc.items():
            if v > best.get(d, 0.0):
                best[d] = v
        return best, total_visits

    def route(
        self,
        text: str,
        token_seq: Sequence[int],
        l3_query_vec: Optional[np.ndarray] = None,
        l3_candles: Optional[Mapping[str, np.ndarray]] = None,
    ) -> BelnapRouteDecision:
        """Route a prefix through Stage-1 Belnap Zipfian inverted index + optional Stage-2 L3 NNLS unmixing."""
        if not self._compiled:
            self.compile_index()

        nl_frac = _non_latin_non_ipa_frac(text)
        passing: Dict[str, float] = {}
        visits = 0
        if nl_frac >= 0.12:
            channel = "dual"
            bsc, bv = self._score_byte_subwindows(text)
            tsc, tv = self._score_tok_subwindows(token_seq)
            visits = bv + tv
            for d, v in bsc.items():
                thr = self.per_tile_byte_thresh.get(d, 0.14)
                if v >= thr:
                    passing[d] = max(passing.get(d, 0.0), v / thr)
            for d, v in tsc.items():
                thr = self.per_tile_tok_thresh.get(d, 0.015)
                if v >= thr:
                    passing[d] = max(passing.get(d, 0.0), v / thr)
        else:
            channel = "tok"
            tsc, visits = self._score_tok_subwindows(token_seq)
            for d, v in tsc.items():
                thr = self.per_tile_tok_thresh.get(d, 0.015)
                if v >= thr:
                    passing[d] = v / thr

        if not passing:
            return BelnapRouteDecision(state="[00]", channel=channel, shortlist=(), active_tiles=(), posting_visits=visits)

        ranked = sorted(passing.items(), key=lambda kv: -kv[1])[: self.shortlist_k]
        shortlist = tuple((d, round(v, 5)) for d, v in ranked)

        if l3_query_vec is not None and l3_candles is not None and len(ranked) >= 2:
            active = nnls_top2_unmix(l3_query_vec, l3_candles, [d for d, _ in ranked])
            state = "[11]" if len(active) >= 2 else "[10]"
            return BelnapRouteDecision(state=state, channel=channel, shortlist=shortlist, active_tiles=tuple(active), posting_visits=visits)

        # Stage-1 only decision: mount top-1, or [11] if second candidate clearly clears 0.65x top ratio
        if len(ranked) >= 2 and ranked[1][1] >= 0.65 * ranked[0][1]:
            tot = ranked[0][1] + ranked[1][1]
            active = [(ranked[0][0], round(ranked[0][1] / tot, 6)), (ranked[1][0], round(ranked[1][1] / tot, 6))]
            return BelnapRouteDecision(state="[11]", channel=channel, shortlist=shortlist, active_tiles=tuple(active), posting_visits=visits)
        return BelnapRouteDecision(state="[10]", channel=channel, shortlist=shortlist, active_tiles=((ranked[0][0], 1.0),), posting_visits=visits)
