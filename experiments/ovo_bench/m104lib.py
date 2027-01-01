"""Shared code: question-only prompt prefix and the reserved-section size used by the 2B Video-MME run (see m153.py)."""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS   # reserved section: 10 entries per 30-s segment, at most 51 segments
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV)   # question-only prompt prefix
def masked_kv(cache, lay):
    """prompt prefix + recent window per full-attention layer (cache layout: prefix | detail store | recent window)."""
    out = {}
    for j, li in enumerate(FULL):
        K, V = cache.layers[li].keys, cache.layers[li].values; P, no = lay[j]['P'], lay[j]['old']; assert K.shape[2] == P + no + lay[j]['rec']
        out[li] = (torch.cat([K[:, :, :P], K[:, :, P + no:]], 2), torch.cat([V[:, :, :P], V[:, :, P + no:]], 2))
    return out
