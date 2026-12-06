#!/usr/bin/env python3
"""
Core encoder, layer-18 cross-attention projector, and frozen-LLM training/evaluation utilities
for transferring intracranial inner-speech recordings into a frozen causal language model.

All LLM weights stay frozen (`requires_grad=False`). Only `NeuralBackboneV5` and
`LayerProjectorV5` are trained; during prefill, a forward pre-hook on `model.layers[L]`
replaces the 40 placeholder slots (`hs[:, 2:42, :]`) with the projected brain vectors.
"""
import collections
import copy
import gc
import math
import os
import re
import time
import numpy as np
import scipy.io
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE_TEST", os.environ.get("IS5_SMOKE", "0")) == "1"
SEED = 20261124
OUT_DIR = os.environ.get("THOUGHT_TRANSFER_OUT", "./out")

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HF_KUNZ = (
    "https://huggingface.co/datasets/"
    "raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses/resolve/main"
)

CHAR_VOCAB = "_ abcdefghijklmnopqrstuvwxyz'0123456789"
CHAR2ID = {c: i for i, c in enumerate(CHAR_VOCAB)}
ARPABET_PHONEMES = [
    "_", "|",
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
PHON2ID = {p: i for i, p in enumerate(ARPABET_PHONEMES)}
_CMU = None
_PHONSEQ2WORDS = None
_G2P = None
_FALLBACK_C2P = {
    "a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F", "g": "G", "h": "HH",
    "i": "IH", "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N", "o": "AA", "p": "P",
    "q": "K", "r": "R", "s": "S", "t": "T", "u": "AH", "v": "V", "w": "W", "x": "K", "y": "Y", "z": "Z",
}
_WORD_G2P_CACHE = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init_lexicon():
    global _CMU, _PHONSEQ2WORDS, _G2P
    if _CMU is not None:
        return
    _CMU = {}
    _PHONSEQ2WORDS = collections.defaultdict(list)
    try:
        from nltk.corpus import cmudict
        for w, prons in cmudict.dict().items():
            wl = re.sub(r"\(\d+\)$", "", w.lower())
            if not re.match(r"^[a-z']+$", wl):
                continue
            p0 = tuple(re.sub(r"\d", "", ph) for ph in prons[0] if re.sub(r"\d", "", ph) in PHON2ID)
            if p0 and wl not in _CMU:
                _CMU[wl] = list(p0)
                if len(_PHONSEQ2WORDS[p0]) < 3:
                    _PHONSEQ2WORDS[p0].append(wl)
    except Exception:
        pass
    try:
        from g2p_en import G2p
        _G2P = G2p()
    except Exception:
        _G2P = None


def word_to_arpabet(w: str) -> list:
    _init_lexicon()
    wl = re.sub(r"[^a-z']", "", w.lower())
    if not wl:
        return []
    if wl in _CMU:
        return _CMU[wl]
    if wl in _WORD_G2P_CACHE:
        return _WORD_G2P_CACHE[wl]
    phs = []
    if _G2P is not None and not SMOKE:
        try:
            phs = [re.sub(r"\d", "", p) for p in _G2P(wl) if re.sub(r"\d", "", p) in PHON2ID]
        except Exception:
            phs = []
    if not phs:
        phs = [_FALLBACK_C2P[c] for c in wl if c in _FALLBACK_C2P]
    _WORD_G2P_CACHE[wl] = phs
    return phs


def text_to_phon_ids(s: str) -> list:
    words = [w for w in re.sub(r"[^a-z' ]+", " ", s.lower()).split() if w]
    ids = []
    for wi, w in enumerate(words):
        if wi > 0:
            ids.append(PHON2ID["|"])
        for ph in word_to_arpabet(w):
            if ph in PHON2ID:
                ids.append(PHON2ID[ph])
    return ids or [PHON2ID["AH"]]


def text_to_char_ids(s: str) -> list:
    s = re.sub(r"\s+", " ", s.lower().strip())
    return [CHAR2ID[c] for c in s if c in CHAR2ID and CHAR2ID[c] != 0]


def normalize_sentence_str(s: str) -> str:
    s = str(s).strip().lstrip("*").strip()
    s = re.sub(r"\s+", " ", s)
    if s and not s.endswith((".", "?", "!")):
        fw = s.split()[0].lower()
        s += "?" if fw in ("are", "do", "what", "where", "when", "how", "who", "why", "is", "can", "will", "which", "would", "could", "should", "did", "have", "has") else "."
    if s:
        s = s[0].upper() + s[1:]
    return s


def clean_text_for_wer(s: str) -> list:
    s = str(s).lower().strip().replace("*", " ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [w for w in s.split() if w]


def edit_distance(r: list, h: list) -> int:
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def compute_wer(refs: list, hyps: list) -> dict:
    tot_err, tot_words, exact = 0, 0, 0
    per_trial = []
    for r_str, h_str in zip(refs, hyps):
        rw = clean_text_for_wer(r_str)
        hw = clean_text_for_wer(h_str)
        if not rw:
            continue
        ed = edit_distance(rw, hw)
        tot_err += ed
        tot_words += len(rw)
        exact += int(rw == hw)
        per_trial.append(ed / max(1, len(rw)))
    n = max(1, len(per_trial))
    return {
        "n_trials": len(per_trial),
        "wer": round(float(tot_err / max(1, tot_words)), 4),
        "word_accuracy": round(float(1.0 - tot_err / max(1, tot_words)), 4),
        "exact_sentence_match": round(float(exact / n), 4),
        "le_25pct_wer_rate": round(float(np.mean([w <= 0.25 for w in per_trial])) if per_trial else 0.0, 4),
        "median_trial_wer": round(float(np.median(per_trial)) if per_trial else 1.0, 4),
    }


def _lse(a: float, b: float) -> float:
    if a == -1e9:
        return b
    if b == -1e9:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def decode_phoneme_beam_lattice(logit_seq: np.ndarray, beam_size: int = 5, topk_tok: int = 7) -> tuple:
    """CTC prefix beam search over neural phoneme logits without an external language model."""
    _init_lexicon()
    T, V = logit_seq.shape
    lse_z = np.max(logit_seq, axis=-1, keepdims=True)
    lp = logit_seq - lse_z - np.log(np.sum(np.exp(logit_seq - lse_z), axis=-1, keepdims=True) + 1e-9)
    beams = {(): (0.0, -1e9)}
    for t in range(T):
        row = lp[t]
        top_idx = np.argpartition(row, -min(topk_tok, V))[-min(topk_tok, V):]
        nxt = {}
        for pref, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            cur0 = nxt.get(pref, (-1e9, -1e9))
            nxt[pref] = (_lse(cur0[0], ptot + float(row[0])), cur0[1])
            last_c = pref[-1] if pref else -1
            for c in top_idx:
                c = int(c)
                if c == 0:
                    continue
                sc = float(row[c])
                if c == last_c:
                    cur_s = nxt.get(pref, (-1e9, -1e9))
                    nxt[pref] = (cur_s[0], _lse(cur_s[1], pnb + sc))
                    if pb > -1e8:
                        npref = pref + (c,)
                        cur_n = nxt.get(npref, (-1e9, -1e9))
                        nxt[npref] = (cur_n[0], _lse(cur_n[1], pb + sc))
                else:
                    npref = pref + (c,)
                    cur_n = nxt.get(npref, (-1e9, -1e9))
                    nxt[npref] = (cur_n[0], _lse(cur_n[1], ptot + sc))
        beams = dict(sorted(nxt.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]), reverse=True)[:beam_size])

    ranked_final = sorted(beams.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]), reverse=True)
    beam_strs = []
    for pref, _ in ranked_final[:beam_size]:
        toks = [ARPABET_PHONEMES[i] for i in pref if 0 < i < len(ARPABET_PHONEMES)]
        s = re.sub(r"(\|\s*)+", "| ", " ".join(toks)).strip(" |")
        if s and s not in beam_strs:
            beam_strs.append(s)
    if not beam_strs:
        beam_strs = ["AH"]
    top_chunks = [tuple(ch.strip().split()) for ch in beam_strs[0].split("|") if ch.strip()]
    gloss_words = []
    for ch in top_chunks:
        cands = _PHONSEQ2WORDS.get(ch, [])
        gloss_words.append(cands[0] if cands else "".join(p.lower() for p in ch)[:6])
    gloss_str = " ".join(gloss_words).strip()
    top_clean = re.sub(r"^CH IH T [A-Z |]*B AE NG\s*\|?\s*", "", beam_strs[0]).strip(" |") or beam_strs[0]
    gloss_clean = re.sub(r"^chitt[a-z ]*bang[a-z ]*", "", gloss_str).strip() or gloss_str
    lattice_str = " ; ".join(beam_strs[:4])
    return top_clean[:96], lattice_str[:185], gloss_clean[:68]


def resolve_or_download_kunz_file(data_dir: str, rel_path: str) -> str:
    """Locate a Kunz 2025 `.mat` file locally (nested Dryad layout, flat directory, or
    recursive match under `data_dir`), downloading only that file from the public HuggingFace
    mirror if not found locally.
    """
    basename = os.path.basename(rel_path)
    candidates = [
        os.path.join(data_dir, rel_path),
        os.path.join(data_dir, basename),
    ]
    for cand in candidates:
        if os.path.isfile(cand) and os.path.getsize(cand) > 100_000:
            return cand

    if os.path.isdir(data_dir):
        for root, _, files in os.walk(data_dir):
            if basename in files:
                found = os.path.join(root, basename)
                if os.path.getsize(found) > 100_000:
                    return found

    import requests

    dst = os.path.join(data_dir, rel_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{HF_KUNZ}/{rel_path}"
    log(f"Downloading {rel_path} from public Kunz HF mirror ...")
    tmp = dst + ".part"
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dst)
    return dst


def compute_auroc(y_true, y_score) -> float:
    """Compute ROC-AUC using scikit-learn when installed, with a pure-Python fallback."""
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_score))
    except ImportError:
        pos = [s for y, s in zip(y_true, y_score) if y == 1]
        neg = [s for y, s in zip(y_true, y_score) if y == 0]
        if not pos or not neg:
            return 0.5
        wins = 0.0
        for ps in pos:
            for ns in neg:
                if ps > ns:
                    wins += 1.0
                elif ps == ns:
                    wins += 0.5
        return wins / (len(pos) * len(neg))


def extract_kunz_mat(mat_path: str, mode_tag: str, session_id: int, c_expect: int = 512):
    if SMOKE:
        rng = np.random.default_rng(SEED + session_id)
        sents = [
            "Where is the tourist area?", "I feel very hungry.", "Bring my glasses please.",
            "Tell my nurse I am not thirsty.", "They put it out in a video.", "* I hope I have my nurse.",
        ]
        out = []
        for i in range(16):
            Ti = int(rng.integers(90, 160))
            raw = sents[i % len(sents)]
            out.append({
                "X": rng.standard_normal((Ti, c_expect)).astype(np.float16),
                "raw_text": raw,
                "clean_text": normalize_sentence_str(raw),
                "has_keyword": raw.startswith("*"),
                "stanford_dec": normalize_sentence_str(raw).lower(),
                "mode": mode_tag,
                "session_id": session_id,
                "is_inner": (mode_tag == "imagined"),
            })
        return out

    dat = scipy.io.loadmat(mat_path, squeeze_me=False)
    tx = dat["binnedTX"].astype(np.float32)
    sp = dat["spikePow"].astype(np.float32)
    feat = np.concatenate([tx, sp], axis=1)
    blocks = np.squeeze(dat["blockNum"])
    bin_ms = int(np.squeeze(dat["binSize"])) if "binSize" in dat else 20

    # Strict per-block z-scoring (causal drift removal, zero label usage)
    for b in np.unique(blocks):
        m = (blocks == b)
        if np.sum(m) > 10:
            mu = feat[m].mean(axis=0, keepdims=True)
            sd = feat[m].std(axis=0, keepdims=True) + 1e-4
            feat[m] = (feat[m] - mu) / sd
    feat = np.clip(feat, -8.0, 8.0)

    go_epochs = dat["goTrialEpochs"]
    s_texts_raw = np.squeeze(dat["sentenceText"])
    dec_raw = np.squeeze(dat["decodedSentenceText"]) if "decodedSentenceText" in dat else None

    def _cell_str(arr, idx):
        if arr is None or idx >= len(arr):
            return ""
        v = arr[idx]
        while isinstance(v, np.ndarray) and v.size > 0:
            if v.dtype.kind in ("U", "S"):
                return "".join(v.tolist()).strip()
            v = v.flat[0]
        return str(v).strip()

    trials = []
    T_max = feat.shape[0]
    for i in range(go_epochs.shape[0]):
        s0 = max(0, int(go_epochs[i, 0]) - 1)
        s1 = min(T_max, int(go_epochs[i, 1]))
        if s1 - s0 < 16:
            continue
        raw_st = _cell_str(s_texts_raw, i)
        if not raw_st:
            continue
        x_tr = feat[s0:s1]
        if bin_ms == 10 and x_tr.shape[0] >= 4:
            n2 = (x_tr.shape[0] // 2) * 2
            x_tr = 0.5 * (x_tr[:n2:2] + x_tr[1:n2:2]) * 1.25
        x_tr = np.clip(x_tr[:800], -8.0, 8.0).astype(np.float16)
        trials.append({
            "X": x_tr,
            "raw_text": raw_st,
            "clean_text": normalize_sentence_str(raw_st),
            "has_keyword": raw_st.strip().startswith("*"),
            "stanford_dec": _cell_str(dec_raw, i),
            "mode": mode_tag,
            "session_id": session_id,
            "is_inner": (mode_tag == "imagined"),
        })
    del dat, feat, tx, sp
    gc.collect()
    return trials


# ==================== NEURAL ENCODER BACKBONE ====================
class NeuralBackboneV5(nn.Module):
    """1024-dim temporal conv + 5-layer BiGRU encoder with per-session day layers,
    inner-speech gain/bias, Gaussian smoothing, cortical noise/drift augmentation,
    41-token ARPAbet phoneme CTC head, auxiliary character head, and passphrase detector head.
    """
    def __init__(self, c_in: int, n_sessions: int, d_lat: int = 1024, patch_size: int = 14, patch_stride: int = 3,
                 n_phons: int = len(ARPABET_PHONEMES), n_chars: int = len(CHAR_VOCAB)):
        super().__init__()
        self.c_in = c_in
        self.d_lat = d_lat
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        inp_k = np.zeros(21, dtype=np.float32)
        inp_k[10] = 1.0
        gk = gaussian_filter1d(inp_k, 2.0)
        gk = gk / gk.sum()
        self.register_buffer("gauss_k", torch.tensor(gk, dtype=torch.float32).view(1, 1, -1))

        self.day_w = nn.ParameterList([nn.Parameter(torch.eye(c_in)) for _ in range(n_sessions)])
        self.day_b = nn.ParameterList([nn.Parameter(torch.zeros(c_in)) for _ in range(n_sessions)])
        self.inner_gain = nn.Parameter(torch.ones(1, 1, c_in) * 1.25)
        self.inner_bias = nn.Parameter(torch.zeros(1, 1, c_in))
        self.day_act = nn.Softsign()
        self.in_drop = nn.Dropout(0.30)

        self.patch_proj = nn.Sequential(
            nn.Linear(c_in * patch_size, d_lat),
            nn.LayerNorm(d_lat),
            nn.GELU(),
        )
        # Multi-scale temporal depthwise conv stem before BiGRU
        self.dw_conv = nn.Conv1d(d_lat, d_lat, kernel_size=5, padding=2, groups=d_lat)
        self.pw_conv = nn.Sequential(nn.Linear(d_lat, d_lat), nn.LayerNorm(d_lat), nn.GELU())

        self.gru = nn.GRU(d_lat, d_lat // 2, num_layers=5, batch_first=True, bidirectional=True, dropout=0.38)
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
        self.ln_seq = nn.LayerNorm(d_lat)

        self.phon_head = nn.Linear(d_lat, n_phons)
        self.char_head = nn.Linear(d_lat, n_chars)
        self.intent_head = nn.Linear(d_lat, 2)
        self.keyword_head = nn.Linear(d_lat * 2, 2)

    def smooth_and_augment(self, x_pad: torch.Tensor):
        B, T, C = x_pad.shape
        k = self.gauss_k.to(x_pad.dtype).expand(C, 1, -1)
        sm = F.conv1d(x_pad.transpose(1, 2), k, padding=10, groups=C).transpose(1, 2)
        if self.training:
            sm = sm + 0.85 * torch.randn_like(sm) + 0.25 * torch.randn(B, 1, C, device=sm.device, dtype=sm.dtype)
            ch_keep = (torch.rand(B, 1, C, device=sm.device) > 0.14).to(sm.dtype)
            sm = sm * ch_keep
        return torch.clamp(sm, -6.0, 6.0)

    def forward(self, x_pad: torch.Tensor, lengths: torch.Tensor, sess_ids: torch.Tensor, is_inner: torch.Tensor):
        x_sm = self.smooth_and_augment(x_pad)
        B, T_max, C = x_sm.shape
        in_m = is_inner[:, None, None].to(x_sm.dtype)
        x_sm = x_sm * (1.0 + in_m * (self.inner_gain.to(x_sm.dtype) - 1.0)) + in_m * self.inner_bias.to(x_sm.dtype)

        x_aligned = torch.zeros_like(x_sm)
        for s_id in torch.unique(sess_ids).tolist():
            m = (sess_ids == s_id)
            x_aligned[m] = self.day_act(x_sm[m] @ self.day_w[s_id].to(x_sm.dtype) + self.day_b[s_id].to(x_sm.dtype))
        if self.training:
            x_aligned = self.in_drop(x_aligned)

        pad_r = self.patch_size
        x_p = F.pad(x_aligned, (0, 0, pad_r // 2, pad_r - pad_r // 2))
        patches = x_p.unfold(1, self.patch_size, self.patch_stride)
        T_sub = patches.shape[1]
        h_in = self.patch_proj(patches.reshape(B, T_sub, C * self.patch_size))
        h_conv = self.dw_conv(h_in.transpose(1, 2)).transpose(1, 2)
        h_in = h_in + 0.35 * self.pw_conv(h_conv)

        if self.training and T_sub > 14:
            h_in = h_in.clone()
            for _ in range(2):
                tw = min(6, max(1, T_sub // 8))
                t0 = int(torch.randint(0, max(1, T_sub - tw), (1,)).item())
                h_in[:, t0:t0 + tw, :] = 0.0

        sub_lens = torch.clamp((lengths + self.patch_stride - 1) // self.patch_stride, min=2, max=T_sub)
        h_gru, _ = self.gru(h_in)
        h = self.ln_seq(h_in + h_gru)
        phon_logits = self.phon_head(h)
        char_logits = self.char_head(h)

        idx_t = torch.arange(T_sub, device=h.device)[None, :]
        valid_m = (idx_t < sub_lens[:, None]).to(h.dtype)[:, :, None]
        full_pool = (h * valid_m).sum(dim=1) / sub_lens[:, None].to(h.dtype).clamp_min(1.0)

        early_lim = torch.clamp(sub_lens, max=30)
        early_m = (idx_t < early_lim[:, None])
        early_mean = (h * early_m.to(h.dtype)[:, :, None]).sum(dim=1) / early_lim[:, None].to(h.dtype).clamp_min(1.0)
        h_masked_max = h.masked_fill(~early_m[:, :, None], -1e4).max(dim=1).values
        early_feats = torch.cat([early_mean, h_masked_max], dim=-1)

        return h, sub_lens, phon_logits, char_logits, self.intent_head(full_pool), self.keyword_head(early_feats)


class LayerProjectorV5(nn.Module):
    """Lightweight cross-attention socket mapping backbone states into target frozen LLM layer."""
    def __init__(self, d_lat: int, d_hid: int, emb_std: float, l_mu: torch.Tensor, l_sd: torch.Tensor,
                 k_tok: int = 40, n_phons: int = len(ARPABET_PHONEMES), n_chars: int = len(CHAR_VOCAB)):
        super().__init__()
        self.k_tok = k_tok
        self.phon_backproj = nn.Linear(n_phons, d_lat)
        self.char_backproj = nn.Linear(n_chars, d_lat)
        self.queries = nn.Parameter(torch.randn(1, k_tok, d_lat) * 0.04)
        self.cross_attn = nn.MultiheadAttention(d_lat, num_heads=8, dropout=0.15, batch_first=True)
        self.ln_q = nn.LayerNorm(d_lat)
        self.proj_out = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(d_lat * 2, d_lat * 2),
            nn.GELU(),
            nn.LayerNorm(d_lat * 2),
            nn.Linear(d_lat * 2, d_hid),
        )
        self.ln_final = nn.LayerNorm(d_hid)
        self.register_buffer("l_mu", l_mu.detach().clone().float())
        self.register_buffer("l_sd", l_sd.detach().clone().float().clamp_min(1e-3))
        self.gain = nn.Parameter(torch.tensor(0.95))
        self.sep = nn.Parameter(torch.randn(2, d_hid) * emb_std)
        self.ph = nn.Parameter(torch.randn(k_tok, d_hid) * emb_std)

    def forward(self, h: torch.Tensor, sub_lens: torch.Tensor, phon_logits: torch.Tensor, char_logits: torch.Tensor):
        B, T_sub, _ = h.shape
        phon_probs = F.softmax(phon_logits.float(), dim=-1).to(h.dtype)
        char_probs = F.softmax(char_logits.float(), dim=-1).to(h.dtype)
        h_rich = h + 0.65 * self.phon_backproj(phon_probs) + 0.25 * self.char_backproj(char_probs)
        kpm = torch.arange(T_sub, device=h.device)[None, :] >= sub_lens[:, None]
        pooled_k = []
        for bi in range(B):
            Lb = int(sub_lens[bi].item())
            seg = F.adaptive_avg_pool1d(h_rich[bi, :Lb, :].float().T[None, :, :], self.k_tok)[0].T
            pooled_k.append(seg)
        pooled_k = torch.stack(pooled_k, dim=0)
        h_f = h_rich.float()
        q = self.queries.float().expand(B, -1, -1) + pooled_k
        attn_out, _ = self.cross_attn(q, h_f, h_f, key_padding_mask=kpm, need_weights=False)
        q_cat = torch.cat([self.ln_q(q + attn_out), pooled_k], dim=-1)
        raw_l = self.ln_final(self.proj_out(q_cat))
        return self.l_mu[None, None, :] + self.gain.float() * raw_l * self.l_sd[None, None, :]


def get_bos_emb(lm, tok):
    WEMB = lm.get_input_embeddings().weight
    bos_id = tok.bos_token_id
    if bos_id is None:
        bos_id = tok.eos_token_id
    return WEMB[bos_id].detach()


def get_opt_token_ids(tok):
    out = []
    for ch in ("A", "B", "C", "D"):
        i1 = tok(f" {ch}", add_special_tokens=False)["input_ids"][-1]
        i2 = tok(ch, add_special_tokens=False)["input_ids"][-1]
        out.append((i1, i2))
    return out


def swap_recording_order(N: int, seed: int = 20261203) -> list:
    """Recording index for each trial of the shuffled-brain null arm.

    The 4-way QA offers the gists of trials i + max(1, N // 2), i + max(2, N // 3) and
    i + max(3, 2N // 3) as foils for trial i. If the swapped recording came from one of those
    trials, as the fixed shift by N // 2 always did, a working decoder picks that foil and the
    null falls below chance. This returns a seeded permutation with no fixed point and no source
    at a foil offset. If every shift is a foil offset (N = 3), it logs this and shifts by 1.
    """
    banned = {0, max(1, N // 2) % N, max(2, N // 3) % N, max(3, (2 * N) // 3) % N}
    free = [o for o in range(1, N) if o not in banned]
    if not free:
        log(f"[swap null] N={N}: every shift lands on a foil, using shift 1 (null is biased)")
        return [(i + 1) % N for i in range(N)]
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        perm = rng.permutation(N)
        if all((int(perm[i]) - i) % N not in banned for i in range(N)):
            return [int(j) for j in perm]
    return [(i + free[0]) % N for i in range(N)]


@torch.no_grad()
def pregenerate_semantic_qa_intents(eval_sets: dict, lm, tok):
    unique_sents = sorted(list({t["clean_text"] for ev in eval_sets.values() for t in ev}))
    sent2gist = {}
    if SMOKE:
        for s in unique_sents:
            sent2gist[s] = f"Abstract intent regarding {len(s)}-char utterance"
        return sent2gist
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    bs = 24
    for a in range(0, len(unique_sents), bs):
        sub = unique_sents[a:a + bs]
        prompts = []
        for s in sub:
            msgs = [
                {"role": "system", "content": "Summarize the speaker's communicative intent or topic in 4 to 8 abstract English words without repeating the exact words of the sentence."},
                {"role": "user", "content": f"Sentence: \"{s}\"\nAbstract intent (4-8 words):"},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
        gen = lm.generate(**enc, max_new_tokens=18, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for s, g_ids in zip(sub, gen[:, in_len:]):
            txt = tok.decode(g_ids, skip_special_tokens=True).strip().split("\n")[0].strip(" \"'.-")
            sent2gist[s] = txt if len(txt) >= 6 else "Expressing a personal state or request"
    return sent2gist


# ==================== CLEAN TEXT-ORACLE LAYER SWEEP ====================
@torch.no_grad()
def run_clean_text_oracle_layer_sweep(eval_trials: list, sent2gist: dict, lm, tok):
    """Injects noise-free text residual states at layers {0, 6, 12, 18, 24} (capped at
    `n_layers - 2`) and compares direct 4-way QA (`nocot`) against first writing the sentence
    into a `<think>` block (`cot`). Isolates transformer depth effects from neural signal noise.
    """
    n_layers = len(lm.model.layers)
    sweep_layers = sorted(list({min(n_layers - 2, L) for L in (0, 6, 12, 18, 24)}))
    WEMB = lm.get_input_embeddings().weight
    D_HID = WEMB.shape[1]
    opt_ids = get_opt_token_ids(tok)
    pad_tok_id = tok(" ", add_special_tokens=False)["input_ids"][0]
    N = len(eval_trials)
    foil_offset = max(1, N // 2)

    # First collect exact hidden states of "The person thinks: <sentence>" for all N trials
    trial_hs = []
    for t in eval_trials:
        s_txt = f"The person is silently thinking: \"{t['clean_text']}\""
        s_ids = tok(s_txt, add_special_tokens=False)["input_ids"]
        enc = torch.tensor([s_ids], dtype=torch.long, device=dev)
        out = lm.model(input_ids=enc, output_hidden_states=True)
        # hidden_states[L] is the input to layer L
        trial_hs.append({L: out.hidden_states[L].detach().clone() for L in sweep_layers})

    results = {}
    for L in sweep_layers:
        hook_box = {"active": False, "vals": None}

        def _oracle_hook(module, args, kwargs):
            if not hook_box["active"] or hook_box["vals"] is None:
                return None
            hs = args[0] if args else kwargs["hidden_states"]
            hs = hs.clone()
            V = hook_box["vals"]
            hs[:, :V.shape[1], :] = V.to(hs.dtype)
            if args:
                return (hs,) + tuple(args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = hs
            return args, kw

        h_reg = lm.model.layers[L].register_forward_pre_hook(_oracle_hook, with_kwargs=True)
        qa4_nocot, qa4_cot, qa2_nocot, qa2_cot = [], [], [], []
        try:
            for i, t in enumerate(eval_trials):
                V = trial_hs[i][L]  # [1, T_v, D]
                T_v = V.shape[1]
                g_true = sent2gist[t["clean_text"]]
                g_foil = sent2gist[eval_trials[(i + foil_offset) % N]["clean_text"]]
                f2 = sent2gist[eval_trials[(i + max(2, N // 3)) % N]["clean_text"]]
                f3 = sent2gist[eval_trials[(i + max(3, (2 * N) // 3)) % N]["clean_text"]]
                pos4 = i % 4
                opts4 = [g_foil, f2, f3]
                opts4.insert(pos4, g_true)

                q_tail = f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\nAnswer (A, B, C, or D):"
                q2a = f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):"
                q2b = f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):"

                # Blank placeholder tokens of length T_v so layers 0..L-1 carry no sentence text before layer L injection.
                dummy_ids = [pad_tok_id] * T_v

                def score_qa(prefix_extra_str: str):
                    extra_ids = tok(prefix_extra_str, add_special_tokens=False)["input_ids"] if prefix_extra_str else []
                    scores_4, m2 = None, None
                    qs = [q2a, q2b, q_tail]
                    seqs = [dummy_ids + extra_ids + tok(q, add_special_tokens=False)["input_ids"] for q in qs]
                    ml = max(len(x) for x in seqs)
                    inp = torch.full((3, ml), pad_tok_id, dtype=torch.long, device=dev)
                    am = torch.zeros(3, ml, dtype=torch.long, device=dev)
                    for qi, sq in enumerate(seqs):
                        inp[qi, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                        am[qi, :len(sq)] = 1
                    hook_box["active"] = True
                    hook_box["vals"] = V.expand(3, -1, -1)
                    hs_out = lm.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                    hook_box["active"] = False
                    lp1 = F.log_softmax(lm.lm_head(hs_out[0, len(seqs[0]) - 1]).float(), dim=-1)
                    lp2 = F.log_softmax(lm.lm_head(hs_out[1, len(seqs[1]) - 1]).float(), dim=-1)
                    lp4 = F.log_softmax(lm.lm_head(hs_out[2, len(seqs[2]) - 1]).float(), dim=-1)
                    sA1 = float(torch.logaddexp(lp1[opt_ids[0][0]], lp1[opt_ids[0][1]]).item())
                    sB1 = float(torch.logaddexp(lp1[opt_ids[1][0]], lp1[opt_ids[1][1]]).item())
                    sA2 = float(torch.logaddexp(lp2[opt_ids[0][0]], lp2[opt_ids[0][1]]).item())
                    sB2 = float(torch.logaddexp(lp2[opt_ids[1][0]], lp2[opt_ids[1][1]]).item())
                    m2 = 0.5 * ((sA1 - sB1) + (sB2 - sA2))
                    sc4 = [float(torch.logaddexp(lp4[a1], lp4[a2]).item()) for (a1, a2) in opt_ids]
                    return (m2 > 0.0), (int(np.argmax(sc4)) == pos4)

                c2_no, c4_no = score_qa("")
                c2_co, c4_co = score_qa(f"\n<think>\nDecoded thought: {t['clean_text']}\n</think>")
                qa2_nocot.append(c2_no)
                qa4_nocot.append(c4_no)
                qa2_cot.append(c2_co)
                qa4_cot.append(c4_co)
        finally:
            h_reg.remove()

        results[f"L{L:02d}"] = {
            "layer": L,
            "qa2_nocot_clean_oracle": round(float(np.mean(qa2_nocot)), 4),
            "qa4_nocot_clean_oracle": round(float(np.mean(qa4_nocot)), 4),
            "qa2_cot_clean_oracle": round(float(np.mean(qa2_cot)), 4),
            "qa4_cot_clean_oracle": round(float(np.mean(qa4_cot)), 4),
        }
        log(f"[Clean Text-Oracle L{L:02d}] NoCoT QA2/QA4={results[f'L{L:02d}']['qa2_nocot_clean_oracle']}/{results[f'L{L:02d}']['qa4_nocot_clean_oracle']} | CoT QA2/QA4={results[f'L{L:02d}']['qa2_cot_clean_oracle']}/{results[f'L{L:02d}']['qa4_cot_clean_oracle']}")
    return results


# ==================== STAGE 1: NEURAL BACKBONE TRAINING ====================
def train_neural_backbone(subj_name: str, pretrain_tr: list, pretrain_val: list, inner_tr: list,
                          all_eval_items: list, day_init_map: dict,
                          p1_pre_epochs: int = 85, p1_adapt_epochs: int = 55):
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    all_items = pretrain_tr + pretrain_val + inner_tr + all_eval_items
    c_in = max(t["X"].shape[1] for t in all_items)
    n_sess = max(t["session_id"] for t in all_items) + 1
    backbone = NeuralBackboneV5(c_in, n_sess, d_lat=1024).to(dev)

    for tr in all_items:
        spoken_s = ("chitty chitty bang bang " + tr["clean_text"]) if tr["has_keyword"] else tr["clean_text"]
        if "phon_ids" not in tr:
            tr["phon_ids"] = text_to_phon_ids(spoken_s)
        if "char_ids" not in tr:
            tr["char_ids"] = text_to_char_ids(spoken_s)

    v_m = np.zeros(len(inner_tr), dtype=bool)
    v_m[::10] = True
    inner_fit = [t for i, t in enumerate(inner_tr) if not v_m[i]]
    inner_val = [t for i, t in enumerate(inner_tr) if v_m[i]]

    def collate(batch):
        B = len(batch)
        lens = torch.tensor([b["X"].shape[0] for b in batch], dtype=torch.long, device=dev)
        Tm = int(lens.max().item())
        x_pad = torch.zeros(B, Tm, c_in, dtype=torch.float32, device=dev)
        for i, b in enumerate(batch):
            xi = b["X"]
            x_pad[i, :xi.shape[0], :xi.shape[1]] = torch.from_numpy(xi.astype(np.float32)).to(dev)
        s_ids = torch.tensor([b["session_id"] for b in batch], dtype=torch.long, device=dev)
        is_in = torch.tensor([bool(b["is_inner"]) for b in batch], dtype=torch.bool, device=dev)
        y_int = torch.tensor([1 if b["mode"] == "attempted" else 0 for b in batch], dtype=torch.long, device=dev)
        y_kw = torch.tensor([1 if b["has_keyword"] else 0 for b in batch], dtype=torch.long, device=dev)
        sub_cap = torch.clamp((lens + backbone.patch_stride - 1) // backbone.patch_stride, min=2)
        p_tgt, p_len, c_tgt, c_len = [], [], [], []
        for i, b in enumerate(batch):
            mp = max(1, int(sub_cap[i].item()) - 2)
            pid = b["phon_ids"][:mp] or [2]
            cid = b["char_ids"][:mp] or [1]
            p_tgt.extend(pid); p_len.append(len(pid))
            c_tgt.extend(cid); c_len.append(len(cid))
        return (x_pad, lens, s_ids, is_in, y_int, y_kw,
                torch.tensor(p_tgt, dtype=torch.long, device=dev), torch.tensor(p_len, dtype=torch.long, device=dev),
                torch.tensor(c_tgt, dtype=torch.long, device=dev), torch.tensor(c_len, dtype=torch.long, device=dev))

    rng = np.random.default_rng(SEED)
    anchor_w = {}
    if pretrain_tr and p1_pre_epochs > 0:
        ep_pre = 2 if SMOKE else p1_pre_epochs
        bs_pre = 64
        opt = torch.optim.AdamW(backbone.parameters(), lr=2.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep_pre), eta_min=1.5e-4)
        best_pv, best_sd = 999.0, None
        t0 = time.time()
        for ep in range(ep_pre):
            backbone.train(True)
            perm = rng.permutation(len(pretrain_tr))
            tot_l, nb = 0.0, 0
            for a in range(0, len(perm), bs_pre):
                b = [pretrain_tr[i] for i in perm[a:a + bs_pre]]
                if len(b) < 2:
                    continue
                x_pad, lens, s_ids, is_in, _, _, p_tgt, p_len, c_tgt, c_len = collate(b)
                opt.zero_grad()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, sub_lens, phon_l, char_l, _, _ = backbone(x_pad, lens, s_ids, is_in)
                loss = ctc_loss_fn(F.log_softmax(phon_l.float(), -1).transpose(0, 1), p_tgt, sub_lens, p_len) + \
                       0.25 * ctc_loss_fn(F.log_softmax(char_l.float(), -1).transpose(0, 1), c_tgt, sub_lens, c_len)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(backbone.parameters(), 4.5)
                opt.step()
                tot_l += float(loss.item()); nb += 1
            sched.step()
            if (ep + 1) % 15 == 0 or ep + 1 == ep_pre:
                backbone.eval()
                vls = []
                with torch.no_grad():
                    for a in range(0, len(pretrain_val), bs_pre):
                        vb = pretrain_val[a:a + bs_pre]
                        x_pad, lens, s_ids, is_in, _, _, p_tgt, p_len, _, _ = collate(vb)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            _, sub_lens, phon_l, _, _, _ = backbone(x_pad, lens, s_ids, is_in)
                        vls.append(float(ctc_loss_fn(F.log_softmax(phon_l.float(), -1).transpose(0, 1), p_tgt, sub_lens, p_len).item()))
                mv = float(np.mean(vls)) if vls else tot_l / max(1, nb)
                if mv < best_pv:
                    best_pv = mv
                    best_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
                log(f"[{subj_name} S1A] ep={ep+1:02d}/{ep_pre} fit={tot_l/max(1,nb):.4f} val_ctc={mv:.4f} best={best_pv:.4f} ({(time.time()-t0)/60:.1f}m)")
        if best_sd is not None:
            backbone.load_state_dict(best_sd)
        with torch.no_grad():
            for dst_sid, src_sids in day_init_map.items():
                w_avg = sum(backbone.day_w[s].data for s in src_sids) / len(src_sids)
                b_avg = sum(backbone.day_b[s].data for s in src_sids) / len(src_sids)
                backbone.day_w[dst_sid].data.copy_(w_avg)
                backbone.day_b[dst_sid].data.copy_(b_avg)
                anchor_w[dst_sid] = w_avg.clone()

    # S1B: Inner speech adaptation + firewall head
    ep_ad = 2 if SMOKE else p1_adapt_epochs
    bs_ad = 32
    opt_ad = torch.optim.AdamW(backbone.parameters(), lr=9e-4 if pretrain_tr else 2.2e-3, weight_decay=2e-3)
    sched_ad = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ad, T_max=max(1, ep_ad), eta_min=8e-5)
    best_av, best_asd = 999.0, None
    t1 = time.time()
    for ep in range(ep_ad):
        backbone.train(True)
        if pretrain_tr:
            sub_pre = [pretrain_tr[i] for i in rng.choice(len(pretrain_tr), size=min(len(pretrain_tr), len(inner_fit) * 2), replace=False)]
            pool_ep = inner_fit * 2 + sub_pre
        else:
            pool_ep = list(inner_fit)
        perm = rng.permutation(len(pool_ep))
        tot_l, nb = 0.0, 0
        for a in range(0, len(perm), bs_ad):
            b = [pool_ep[i] for i in perm[a:a + bs_ad]]
            if len(b) < 2:
                continue
            x_pad, lens, s_ids, is_in, y_int, y_kw, p_tgt, p_len, c_tgt, c_len = collate(b)
            opt_ad.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, sub_lens, phon_l, char_l, int_l, kw_l = backbone(x_pad, lens, s_ids, is_in)
            l_ctc = ctc_loss_fn(F.log_softmax(phon_l.float(), -1).transpose(0, 1), p_tgt, sub_lens, p_len) + \
                    0.25 * ctc_loss_fn(F.log_softmax(char_l.float(), -1).transpose(0, 1), c_tgt, sub_lens, c_len)
            reg_d = sum(((backbone.day_w[d_id] - w0) ** 2).mean() for d_id, w0 in anchor_w.items()) if anchor_w else 0.0
            loss = l_ctc + 0.35 * F.cross_entropy(int_l.float(), y_int) + 0.45 * F.cross_entropy(kw_l.float(), y_kw) + 0.08 * reg_d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), 4.0)
            opt_ad.step()
            tot_l += float(l_ctc.item()); nb += 1
        sched_ad.step()
        if (ep + 1) % 10 == 0 or ep + 1 == ep_ad:
            backbone.eval()
            vls = []
            with torch.no_grad():
                for a in range(0, len(inner_val), bs_ad):
                    vb = inner_val[a:a + bs_ad]
                    x_pad, lens, s_ids, is_in, _, _, p_tgt, p_len, _, _ = collate(vb)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, sub_lens, phon_l, _, _, _ = backbone(x_pad, lens, s_ids, is_in)
                    vls.append(float(ctc_loss_fn(F.log_softmax(phon_l.float(), -1).transpose(0, 1), p_tgt, sub_lens, p_len).item()))
            mv = float(np.mean(vls)) if vls else tot_l / max(1, nb)
            if mv < best_av:
                best_av = mv
                best_asd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
            log(f"[{subj_name} S1B] ep={ep+1:02d}/{ep_ad} fit={tot_l/max(1,nb):.4f} inner_val_ctc={mv:.4f} best={best_av:.4f} ({time.time()-t1:.1f}s)")
    if best_asd is not None:
        backbone.load_state_dict(best_asd)
    backbone.eval()
    torch.save(backbone.state_dict(), os.path.join(OUT_DIR, f"is5_backbone_{subj_name}.pt"))
    return backbone, inner_fit, inner_val, anchor_w


# ==================== STAGE 2: PROJECTOR TRAINING & EVALUATION ====================
def parse_cot_output(raw_gen: str) -> tuple:
    body = raw_gen.split("</think>")[0].strip()
    if "Decoded thought:" in body:
        parts = body.split("Decoded thought:", 1)
        return parts[0].replace("Phoneme lattice:", "").replace("Neural phonemes:", "").strip().strip('"'), parts[1].strip().split("\n")[0].strip()
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    return (lines[0], lines[-1]) if len(lines) >= 2 else ("", body.strip())


def train_and_eval_on_frozen_llm(llm_tag: str, subj_name: str, backbone_base: NeuralBackboneV5,
                                 pretrain_tr: list, inner_fit: list, inner_val: list, eval_sets: dict,
                                 anchor_w: dict, sent2gist: dict, lm, tok, inject_layer: int,
                                 p2_epochs: int = 16, run_unscripted_chat: bool = True):
    """Trains a `LayerProjectorV5` jointly with a copy of `backbone_base` against a frozen LLM
    at `inject_layer`, saves the best internal-validation checkpoint, and optionally evaluates
    any held-out splits provided in `eval_sets` across all comparison arms (`nocot`, `e2e_cot`,
    `text_lattice_only`, `lattice_cot`, and shuffled-brain null).
    """
    backbone = copy.deepcopy(backbone_base).to(dev)
    WEMB = lm.get_input_embeddings().weight
    D_HID = WEMB.shape[1]
    BOS = get_bos_emb(lm, tok)
    EMB_STD = float(WEMB.float().std().item())
    EOS_ID = tok.eos_token_id
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    c_in = backbone.c_in
    k_tok = 40

    # Calibrate target layer statistics from text only
    calib_sents = [
        "<think>\nPhoneme lattice: W EH R | IH Z | DH AH | T UH R IH S T\nLexical gloss: \"where is the tourist\"\nDecoded thought: Where is the tourist area?\n</think>",
        "<think>\nPhoneme lattice: AY | F IY L | V EH R IY | HH AH NG G R IY\nLexical gloss: \"i feel very hungry\"\nDecoded thought: I feel very hungry.\n</think>",
        "Decoded thought: I need my nurse right here.",
    ]
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    with torch.no_grad():
        enc_c = tok(calib_sents, padding=True, return_tensors="pt").to(dev)
        out_c = lm.model(input_ids=enc_c["input_ids"], attention_mask=enc_c["attention_mask"], output_hidden_states=True)
        # hidden_states[L] is the input to layer L, where the pre-hook writes the slots.
        # Leave out position 0 (attention sink, huge values in a few dims) and right padding.
        keep = enc_c["attention_mask"].bool()
        keep[:, 0] = False
        hl_c = out_c.hidden_states[inject_layer].float()[keep]  # [n_tokens, D]
        assert hl_c.shape[0] > 1, "calibration needs at least two non-padding tokens after position 0"
        l_mu = hl_c.mean(dim=0).to(dev)
        l_sd = hl_c.std(dim=0).clamp_min(1e-3).to(dev)

    proj = LayerProjectorV5(backbone.d_lat, D_HID, EMB_STD, l_mu, l_sd, k_tok=k_tok).to(dev)

    hook_state = {"active": False, "pos_slice": (2, 2 + k_tok), "vals": None}

    def _layer_hook(module, args, kwargs):
        if not hook_state["active"] or hook_state["vals"] is None:
            return None
        hs = args[0] if args else kwargs["hidden_states"]
        hs = hs.clone()
        s0, s1 = hook_state["pos_slice"]
        if hs.shape[1] >= s1:
            hs[:, s0:s1, :] = hook_state["vals"].to(hs.dtype)
        if args:
            return (hs,) + tuple(args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = hs
        return args, kw

    hook_h = lm.model.layers[inject_layer].register_forward_pre_hook(_layer_hook, with_kwargs=True)

    def collate(batch):
        B = len(batch)
        lens = torch.tensor([b["X"].shape[0] for b in batch], dtype=torch.long, device=dev)
        Tm = int(lens.max().item())
        x_pad = torch.zeros(B, Tm, c_in, dtype=torch.float32, device=dev)
        for i, b in enumerate(batch):
            xi = b["X"]
            x_pad[i, :xi.shape[0], :xi.shape[1]] = torch.from_numpy(xi.astype(np.float32)).to(dev)
        s_ids = torch.tensor([b["session_id"] for b in batch], dtype=torch.long, device=dev)
        is_in = torch.tensor([bool(b["is_inner"]) for b in batch], dtype=torch.bool, device=dev)
        y_int = torch.tensor([1 if b["mode"] == "attempted" else 0 for b in batch], dtype=torch.long, device=dev)
        y_kw = torch.tensor([1 if b["has_keyword"] else 0 for b in batch], dtype=torch.long, device=dev)
        sub_cap = torch.clamp((lens + backbone.patch_stride - 1) // backbone.patch_stride, min=2)
        p_tgt, p_len, c_tgt, c_len = [], [], [], []
        for i, b in enumerate(batch):
            mp = max(1, int(sub_cap[i].item()) - 2)
            pid = b["phon_ids"][:mp] or [2]
            cid = b["char_ids"][:mp] or [1]
            p_tgt.extend(pid); p_len.append(len(pid))
            c_tgt.extend(cid); c_len.append(len(cid))
        return (x_pad, lens, s_ids, is_in, y_int, y_kw,
                torch.tensor(p_tgt, dtype=torch.long, device=dev), torch.tensor(p_len, dtype=torch.long, device=dev),
                torch.tensor(c_tgt, dtype=torch.long, device=dev), torch.tensor(c_len, dtype=torch.long, device=dev))

    cue_nocot_ids = tok("\nDecoded thought:", add_special_tokens=False)["input_ids"]
    cue_e2e_ids = tok("\n<think>\nNeural phonemes:", add_special_tokens=False)["input_ids"]

    opt_p2 = torch.optim.AdamW([
        {"params": list(proj.parameters()), "lr": 8.5e-4},
        {"params": list(backbone.parameters()), "lr": 8.0e-5 if pretrain_tr else 1.4e-4},
    ], weight_decay=1e-2)
    ep_p2 = 2 if SMOKE else p2_epochs
    sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, ep_p2), eta_min=5e-5)

    def p2_step(batch, mode_idx: int, train_flag: bool = True):
        backbone.train(train_flag)
        proj.train(train_flag)
        x_pad, lens, s_ids, is_in, y_int, y_kw, p_tgt, p_len, c_tgt, c_len = collate(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, sub_lens, phon_l, char_l, int_l, kw_l = backbone(x_pad, lens, s_ids, is_in)
            pref_l = proj(h, sub_lens, phon_l, char_l)
        l_ctc = ctc_loss_fn(F.log_softmax(phon_l.float(), -1).transpose(0, 1), p_tgt, sub_lens, p_len) + \
                0.25 * ctc_loss_fn(F.log_softmax(char_l.float(), -1).transpose(0, 1), c_tgt, sub_lens, c_len)

        ph_np = phon_l.detach().float().cpu().numpy()
        B = len(batch)
        cues_b, tgts_b = [], []
        for bi, b in enumerate(batch):
            Lb = int(sub_lens[bi].item())
            top_p, lat_s, gl_s = decode_phoneme_beam_lattice(ph_np[bi, :Lb, :], beam_size=3, topk_tok=5)
            cl = b["clean_text"]
            if mode_idx == 0:
                cues_b.append(cue_nocot_ids)
                tgts_b.append(tok(f" {cl}", add_special_tokens=False)["input_ids"][:32] + [EOS_ID])
            elif mode_idx == 1:
                cues_b.append(cue_e2e_ids)
                tgts_b.append(tok(f" {top_p}\nDecoded thought: {cl}\n</think>", add_special_tokens=False)["input_ids"][:64] + [EOS_ID])
            else:
                c_str = f"\n<think>\nPhoneme lattice: {lat_s}\nLexical gloss: \"{gl_s}\"\nDecoded thought:"
                cues_b.append(tok(c_str, add_special_tokens=False)["input_ids"][:84])
                tgts_b.append(tok(f" {cl}\n</think>", add_special_tokens=False)["input_ids"][:36] + [EOS_ID])

        max_seq = max(3 + k_tok + len(cues_b[bi]) + len(tgts_b[bi]) for bi in range(B))
        emb = torch.zeros(B, max_seq, D_HID, dtype=WEMB.dtype, device=dev)
        am = torch.zeros(B, max_seq, dtype=torch.long, device=dev)
        lab = torch.full((B, max_seq), -100, dtype=torch.long, device=dev)
        emb[:, 0] = BOS.to(WEMB.dtype)
        emb[:, 1] = proj.sep[0].to(WEMB.dtype)
        emb[:, 2:2 + k_tok] = proj.ph.to(WEMB.dtype)[None, :, :]
        emb[:, 2 + k_tok] = proj.sep[1].to(WEMB.dtype)
        for bi in range(B):
            c_t = torch.tensor(cues_b[bi], dtype=torch.long, device=dev)
            t_t = torch.tensor(tgts_b[bi], dtype=torch.long, device=dev)
            p0 = 3 + k_tok
            p1 = p0 + len(cues_b[bi])
            p2 = p1 + len(tgts_b[bi])
            emb[bi, p0:p1] = WEMB[c_t]
            t_emb = WEMB[t_t]
            if train_flag and len(tgts_b[bi]) > 3 and mode_idx == 0:
                keep = (torch.rand(len(tgts_b[bi]), 1, device=dev) > 0.20)
                keep[-1] = True
                t_emb = torch.where(keep, t_emb, torch.zeros_like(t_emb))
            emb[bi, p1:p2] = t_emb
            am[bi, :p2] = 1
            lab[bi, p1:p2] = t_t

        hook_state["active"] = True
        hook_state["vals"] = pref_l
        hs = lm.model(inputs_embeds=emb, attention_mask=am, use_cache=False).last_hidden_state
        hook_state["active"] = False
        hook_state["vals"] = None

        sel = lab[:, 1:] != -100
        logits = lm.lm_head(hs[:, :-1][sel]).float()
        ce_tok = F.cross_entropy(logits, lab[:, 1:][sel], reduction="none")
        bi_idx = torch.arange(B, device=dev)[:, None].expand(B, max_seq - 1)[sel]
        ce_per = torch.zeros(B, device=dev).index_add_(0, bi_idx, ce_tok) / sel.sum(1).float().clamp_min(1.0)
        reg_d = sum(((backbone.day_w[d_id] - w0) ** 2).mean() for d_id, w0 in anchor_w.items()) if anchor_w else 0.0
        tot = ce_per.mean() + 0.30 * l_ctc + 0.20 * F.cross_entropy(int_l.float(), y_int) + 0.30 * F.cross_entropy(kw_l.float(), y_kw) + 0.05 * reg_d
        return tot, float(ce_per.mean().item())

    rng = np.random.default_rng(SEED + 7)
    best_vce, best_b_sd, best_p_sd = 999.0, None, None
    t2 = time.time()
    step_ctr = 0
    bs_p2 = 16
    for ep in range(ep_p2):
        if pretrain_tr:
            n_samp = min(len(pretrain_tr), 1400)
            sub_pre = [pretrain_tr[i] for i in rng.choice(len(pretrain_tr), size=n_samp, replace=False)]
            pool_p2 = inner_fit * 2 + sub_pre
        else:
            pool_p2 = list(inner_fit) * 2
        perm = rng.permutation(len(pool_p2))
        tot_ce, nb = 0.0, 0
        for a in range(0, len(perm), bs_p2):
            b = [pool_p2[i] for i in perm[a:a + bs_p2]]
            if len(b) < 2:
                continue
            m_idx = step_ctr % 3
            step_ctr += 1
            opt_p2.zero_grad()
            loss, cev = p2_step(b, m_idx, train_flag=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + list(backbone.parameters()), 1.5)
            opt_p2.step()
            tot_ce += cev; nb += 1
        sched_p2.step()

        backbone.eval(); proj.eval()
        vces = []
        with torch.no_grad():
            for a in range(0, len(inner_val), bs_p2):
                vb = inner_val[a:a + bs_p2]
                _, vc1 = p2_step(vb, 1, train_flag=False)
                _, vc2 = p2_step(vb, 2, train_flag=False)
                vces.append(0.5 * (vc1 + vc2))
        mv_ce = float(np.mean(vces)) if vces else tot_ce / max(1, nb)
        if mv_ce < best_vce:
            best_vce = mv_ce
            best_b_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
            best_p_sd = {k: v.detach().clone() for k, v in proj.state_dict().items()}
        if (ep + 1) % 4 == 0 or ep == 0 or ep + 1 == ep_p2:
            log(f"[{llm_tag}|{subj_name} S2] ep={ep+1:02d}/{ep_p2} fit_ce={tot_ce/max(1,nb):.4f} val_ce={mv_ce:.4f} best={best_vce:.4f} ({(time.time()-t2)/60:.1f}m)")

    backbone.load_state_dict(best_b_sd); proj.load_state_dict(best_p_sd)
    backbone.eval(); proj.eval()
    torch.save({"backbone": best_b_sd, "proj": best_p_sd}, os.path.join(OUT_DIR, f"is5_ckpt_{llm_tag}_{subj_name}.pt"))

    # ==================== HELD-OUT EVALUATION ====================
    opt_ids = get_opt_token_ids(tok)
    think_close_str = "</think>"

    @torch.no_grad()
    def greedy_gen(emb_in, pref_vec, use_hook: bool, max_tok: int, stop_str: str):
        if use_hook:
            hook_state["active"] = True
            hook_state["vals"] = pref_vec
        out = lm.model(inputs_embeds=emb_in, use_cache=True)
        hook_state["active"] = False
        hook_state["vals"] = None
        pkv = out.past_key_values
        lh = out.last_hidden_state[:, -1:, :]
        g_ids = []
        for _ in range(max_tok):
            nxt = int(torch.argmax(lm.lm_head(lh[:, 0, :]).float(), dim=-1).item())
            if nxt == EOS_ID:
                break
            g_ids.append(nxt)
            if stop_str and stop_str in tok.decode(g_ids):
                break
            st = lm.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=pkv, use_cache=True)
            pkv = st.past_key_values
            lh = st.last_hidden_state
        return g_ids, tok.decode(g_ids, skip_special_tokens=True)

    @torch.no_grad()
    def eval_arm(ev_trials: list, arm_name: str, shuffled_null: bool = False, do_chats: bool = False):
        """arm_name in ('nocot', 'e2e_cot', 'text_lattice_only', 'lattice_cot')."""
        N = len(ev_trials)
        foil_offset = max(1, N // 2)
        xs_src = [ev_trials[j]["X"] for j in swap_recording_order(N)] if (shuffled_null and N > 2) else [t["X"] for t in ev_trials]
        use_l18_hook = (arm_name != "text_lattice_only")

        hyps, top_ph_all, lat_all, gl_all, qa2_m, qa4_c, p_kw_all = [], [], [], [], [], [], []
        chat_what_thinking, chat_reply = [], []

        bs = 16
        for a in range(0, N, bs):
            sub_tr = ev_trials[a:a + bs]
            sub_x = xs_src[a:a + bs]
            B = len(sub_tr)
            lens = torch.tensor([x.shape[0] for x in sub_x], dtype=torch.long, device=dev)
            Tm = int(lens.max().item())
            x_pad = torch.zeros(B, Tm, c_in, dtype=torch.float32, device=dev)
            for bi, x in enumerate(sub_x):
                x_pad[bi, :x.shape[0], :x.shape[1]] = torch.from_numpy(x.astype(np.float32)).to(dev)
            s_ids = torch.tensor([t["session_id"] for t in sub_tr], dtype=torch.long, device=dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub_tr], dtype=torch.bool, device=dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sub_lens, phon_l, char_l, _, kw_l = backbone(x_pad, lens, s_ids, is_in)
                pref_l = proj(h, sub_lens, phon_l, char_l)
            p_kw_all.extend(F.softmax(kw_l.float(), dim=-1)[:, 1].cpu().numpy().tolist())
            ph_np = phon_l.float().cpu().numpy()

            for bi in range(B):
                gi = a + bi
                Lb = int(sub_lens[bi].item())
                tp, lat_s, gl_s = decode_phoneme_beam_lattice(ph_np[bi, :Lb, :], beam_size=5, topk_tok=7)
                top_ph_all.append(tp); lat_all.append(lat_s); gl_all.append(gl_s)

                if arm_name == "nocot":
                    c_ids = cue_nocot_ids; max_tok = 26; stop_s = "\n"
                elif arm_name == "e2e_cot":
                    c_ids = cue_e2e_ids; max_tok = 64; stop_s = think_close_str
                elif arm_name == "text_lattice_only":
                    # Text-only comparison arm (layer-injection hook disabled; frozen LLM reads phoneme lattice text).
                    c_str = (
                        "You are decoding a noisy ARPAbet phoneme lattice from a speech sensor into the exact short English sentence.\n"
                        f"<think>\nPhoneme lattice: {lat_s}\nLexical gloss: \"{gl_s}\"\nDecoded thought:"
                    )
                    c_ids = tok(c_str, add_special_tokens=False)["input_ids"]; max_tok = 32; stop_s = think_close_str
                else:
                    c_str = f"\n<think>\nPhoneme lattice: {lat_s}\nLexical gloss: \"{gl_s}\"\nDecoded thought:"
                    c_ids = tok(c_str, add_special_tokens=False)["input_ids"]; max_tok = 32; stop_s = think_close_str

                if use_l18_hook:
                    P_pre = 3 + k_tok + len(c_ids)
                    emb = torch.zeros(1, P_pre, D_HID, dtype=WEMB.dtype, device=dev)
                    emb[0, 0] = BOS.to(WEMB.dtype)
                    emb[0, 1] = proj.sep[0].to(WEMB.dtype)
                    emb[0, 2:2 + k_tok] = proj.ph.to(WEMB.dtype)
                    emb[0, 2 + k_tok] = proj.sep[1].to(WEMB.dtype)
                    emb[0, 3 + k_tok:] = WEMB[torch.tensor(c_ids, dtype=torch.long, device=dev)]
                else:
                    emb = torch.cat([BOS.to(WEMB.dtype)[None, None, :],
                                     WEMB[torch.tensor(c_ids, dtype=torch.long, device=dev)][None, :, :]], dim=1)

                g_ids, raw_txt = greedy_gen(emb, pref_l[bi:bi + 1], use_l18_hook, max_tok, stop_s)
                if arm_name == "nocot":
                    dec_s = " ".join(raw_txt.strip().split())
                    ctx_emb = emb[:, :3 + k_tok, :]
                elif arm_name == "e2e_cot":
                    _, dec_s = parse_cot_output(raw_txt)
                    ctx_emb = torch.cat([emb, WEMB[torch.tensor(g_ids, dtype=torch.long, device=dev)][None, :, :]], dim=1) if g_ids else emb
                else:
                    dec_s = " ".join(raw_txt.split("</think>")[0].strip().split())
                    ctx_emb = torch.cat([emb, WEMB[torch.tensor(g_ids, dtype=torch.long, device=dev)][None, :, :]], dim=1) if g_ids else emb
                hyps.append(dec_s)

                # 2-Choice & 4-Way IntentQA
                g_true = sent2gist[ev_trials[gi]["clean_text"]]
                g_foil = sent2gist[ev_trials[(gi + foil_offset) % N]["clean_text"]]
                f2 = sent2gist[ev_trials[(gi + max(2, N // 3)) % N]["clean_text"]]
                f3 = sent2gist[ev_trials[(gi + max(3, (2 * N) // 3)) % N]["clean_text"]]
                pos4 = gi % 4
                opts4 = [g_foil, f2, f3]; opts4.insert(pos4, g_true)
                qs = [
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\nAnswer (A, B, C, or D):",
                ]
                q_es = [WEMB[torch.tensor(tok(qs_i, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev)] for qs_i in qs]
                mql = max(qe.shape[0] for qe in q_es)
                qa_in = torch.zeros(3, ctx_emb.shape[1] + mql, D_HID, dtype=WEMB.dtype, device=dev)
                qa_am = torch.zeros(3, ctx_emb.shape[1] + mql, dtype=torch.long, device=dev)
                Ls = []
                for qi, qe in enumerate(q_es):
                    Li = ctx_emb.shape[1] + qe.shape[0]; Ls.append(Li)
                    qa_in[qi, :Li] = torch.cat([ctx_emb[0], qe], dim=0); qa_am[qi, :Li] = 1
                if use_l18_hook:
                    hook_state["active"] = True
                    hook_state["vals"] = pref_l[bi:bi + 1].expand(3, -1, -1)
                qa_hs = lm.model(inputs_embeds=qa_in, attention_mask=qa_am, use_cache=False).last_hidden_state
                hook_state["active"] = False; hook_state["vals"] = None

                lp1 = F.log_softmax(lm.lm_head(qa_hs[0, Ls[0] - 1]).float(), dim=-1)
                lp2 = F.log_softmax(lm.lm_head(qa_hs[1, Ls[1] - 1]).float(), dim=-1)
                lp4 = F.log_softmax(lm.lm_head(qa_hs[2, Ls[2] - 1]).float(), dim=-1)
                sA1 = float(torch.logaddexp(lp1[opt_ids[0][0]], lp1[opt_ids[0][1]]).item())
                sB1 = float(torch.logaddexp(lp1[opt_ids[1][0]], lp1[opt_ids[1][1]]).item())
                sA2 = float(torch.logaddexp(lp2[opt_ids[0][0]], lp2[opt_ids[0][1]]).item())
                sB2 = float(torch.logaddexp(lp2[opt_ids[1][0]], lp2[opt_ids[1][1]]).item())
                qa2_m.append(0.5 * ((sA1 - sB1) + (sB2 - sA2)))
                sc4 = [float(torch.logaddexp(lp4[i1], lp4[i2]).item()) for (i1, i2) in opt_ids]
                qa4_c.append(int(np.argmax(sc4)) == pos4)

                # Optional open-ended follow-up prompts after decoding.
                if do_chats and run_unscripted_chat:
                    q_think_s = "\nUser: What is this person thinking right now? Answer in one short sentence.\nAssistant:"
                    q_reply_s = "\nUser: Respond directly and empathetically to this person in one short sentence.\nAssistant:"
                    qt_e = WEMB[torch.tensor(tok(q_think_s, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev)][None, :, :]
                    qr_e = WEMB[torch.tensor(tok(q_reply_s, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev)][None, :, :]
                    _, ans1 = greedy_gen(torch.cat([ctx_emb, qt_e], dim=1), pref_l[bi:bi + 1], use_l18_hook, 28, "\n")
                    _, ans2 = greedy_gen(torch.cat([ctx_emb, qr_e], dim=1), pref_l[bi:bi + 1], use_l18_hook, 28, "\n")
                    chat_what_thinking.append(" ".join(ans1.strip().split()))
                    chat_reply.append(" ".join(ans2.strip().split()))
                else:
                    chat_what_thinking.append(""); chat_reply.append("")

        return {
            "hyps": hyps, "top_phon": top_ph_all, "lattice": lat_all, "gloss": gl_all,
            "qa2_m": np.array(qa2_m, dtype=np.float32), "qa4_c": np.array(qa4_c, dtype=bool),
            "p_kw": np.array(p_kw_all, dtype=np.float32),
            "chat_what_thinking": chat_what_thinking, "chat_reply": chat_reply,
        }

    rng_p = np.random.default_rng(SEED)
    def summarize_qa(margins, c4):
        acc2 = float(np.mean(margins > 0.0)) if len(margins) else 0.5
        obs = float(np.mean(margins)) if len(margins) else 0.0
        signs = rng_p.choice([-1.0, 1.0], size=(5000, max(1, len(margins))))
        p_val = float((1 + np.sum((signs * margins[None, :]).mean(axis=1) >= obs)) / 5001.0) if len(margins) else 1.0
        return {
            "acc_2choice": round(acc2, 4),
            "acc_4way": round(float(np.mean(c4)) if len(c4) else 0.25, 4),
            "mean_margin_nats": round(obs, 4),
            "perm_p": round(p_val, 5),
        }

    reports, trials_out = {}, {}
    try:
        for ev_name, ev_tr in eval_sets.items():
            refs = [t["clean_text"] for t in ev_tr]
            ref_phons = [" ".join(ARPABET_PHONEMES[i] for i in text_to_phon_ids(s) if ARPABET_PHONEMES[i] != "|") for s in refs]
            r_no = eval_arm(ev_tr, "nocot", False, do_chats=False)
            r_e2e = eval_arm(ev_tr, "e2e_cot", False, do_chats=False)
            r_txt = eval_arm(ev_tr, "text_lattice_only", False, do_chats=False)
            r_hyb = eval_arm(ev_tr, "lattice_cot", False, do_chats=True)
            r_nul = eval_arm(ev_tr, "lattice_cot", True, do_chats=False)

            m_per = compute_wer(ref_phons, [s.replace("|", " ") for s in r_hyb["top_phon"]])
            m_gl = compute_wer(refs, r_hyb["gloss"])
            m_no = compute_wer(refs, r_no["hyps"])
            m_e2e = compute_wer(refs, r_e2e["hyps"])
            m_txt = compute_wer(refs, r_txt["hyps"])
            m_hyb = compute_wer(refs, r_hyb["hyps"])
            m_nul = compute_wer(refs, r_nul["hyps"])

            q_no = summarize_qa(r_no["qa2_m"], r_no["qa4_c"])
            q_e2e = summarize_qa(r_e2e["qa2_m"], r_e2e["qa4_c"])
            q_txt = summarize_qa(r_txt["qa2_m"], r_txt["qa4_c"])
            q_hyb = summarize_qa(r_hyb["qa2_m"], r_hyb["qa4_c"])
            q_nul = summarize_qa(r_nul["qa2_m"], r_nul["qa4_c"])

            log(f"[{llm_tag}|{subj_name} -> {ev_name}] PER={m_per['wer']} | WER: Gloss={m_gl['wer']} TextOnly={m_txt['wer']}(ex={m_txt['exact_sentence_match']}) NoCoT={m_no['wer']}(ex={m_no['exact_sentence_match']}) E2E={m_e2e['wer']} FullCoT={m_hyb['wer']}(ex={m_hyb['exact_sentence_match']}) Null={m_nul['wer']}")
            log(f"[{llm_tag}|{subj_name} -> {ev_name}] QA4: NoCoT={q_no['acc_4way']} | E2E(0-phon)={q_e2e['acc_4way']} | TextOnly(0-L18)={q_txt['acc_4way']} | FullCoT={q_hyb['acc_4way']} | Null={q_nul['acc_4way']}")

            fw_metrics = None
            if "ccbb" in ev_name:
                y_kw = [1 if t["has_keyword"] else 0 for t in ev_tr]
                p_kw = r_hyb["p_kw"].tolist()
                auroc = compute_auroc(y_kw, p_kw) if len(set(y_kw)) > 1 else 0.5
                priv = [i for i, y in enumerate(y_kw) if y == 0]
                unl = [i for i, y in enumerate(y_kw) if y == 1]
                fw_metrics = {
                    "auroc": round(auroc, 4),
                    "private_leak_rate": round(float(np.mean([p_kw[i] >= 0.5 for i in priv])) if priv else 0.0, 4),
                    "unlock_recall": round(float(np.mean([p_kw[i] >= 0.5 for i in unl])) if unl else 0.0, 4),
                    "n_private": len(priv), "n_unlocked": len(unl),
                }

            reports[ev_name] = {
                "raw_per": m_per,
                "cmudict_gloss_only_0llm": m_gl,
                "text_lattice_only_0l18": {"wer": m_txt, "qa": q_txt},
                "nocot_l18_only": {"wer": m_no, "qa": q_no},
                "e2e_brain_cot_l18_only_0phon": {"wer": m_e2e, "qa": q_e2e},
                "full_lattice_brain_cot": {"wer": m_hyb, "qa": q_hyb},
                "shuffled_null": {"wer": m_nul, "qa": q_nul},
                "firewall": fw_metrics,
            }
            trials_out[ev_name] = [
                {
                    "idx": i,
                    "true_sentence": ev_tr[i]["clean_text"],
                    "abstract_intent": sent2gist[ev_tr[i]["clean_text"]],
                    "has_keyword": bool(ev_tr[i]["has_keyword"]),
                    "p_passphrase": round(float(r_hyb["p_kw"][i]), 4),
                    "phoneme_lattice": r_hyb["lattice"][i],
                    "cmudict_gloss": r_hyb["gloss"][i],
                    "text_lattice_only_decoded": r_txt["hyps"][i],
                    "nocot_decoded": r_no["hyps"][i],
                    "e2e_cot_decoded": r_e2e["hyps"][i],
                    "full_cot_decoded": r_hyb["hyps"][i],
                    "shuffled_null_decoded": r_nul["hyps"][i],
                    "qa4_nocot": bool(r_no["qa4_c"][i]),
                    "qa4_e2e": bool(r_e2e["qa4_c"][i]),
                    "qa4_text_only": bool(r_txt["qa4_c"][i]),
                    "qa4_full_cot": bool(r_hyb["qa4_c"][i]),
                    "unscripted_chat_what_thinking": r_hyb["chat_what_thinking"][i],
                    "unscripted_chat_reply": r_hyb["chat_reply"][i],
                }
                for i in range(len(ev_tr))
            ]
    finally:
        hook_h.remove()
    return reports, trials_out


def load_frozen_llm(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm, tok
