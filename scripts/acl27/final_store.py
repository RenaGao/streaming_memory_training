"""Job 10 and 11 per-head historical store with a shared chunk boundary."""

import torch
from final_common import ages


class Store:
    def __init__(
        self, policy, prefix, layers, heads, device, budget=8192, window=1024, seed=0
    ):
        self.policy = policy
        self.p = prefix
        self.budget = budget
        self.window = window
        self.start = 0
        self.end = prefix
        self.cut = prefix
        self.widths = []
        self.h = heads
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.ids = {
            i: torch.empty(heads, 0, device=device, dtype=torch.long) for i in layers
        }
        self.old = {i: x.float() for i, x in self.ids.items()}
        self.recent = {i: x.float() for i, x in self.ids.items()}
        self.evictions = 0

    def step(self, width, votes, gather):
        left = self.cut
        prev = self.end - left
        self.widths.append(width)
        self.end += width
        while self.end - self.cut > self.window and self.start < len(self.widths) - 1:
            self.cut += self.widths[self.start]
            self.start += 1
        nf = self.cut - left
        tail = self.end - self.cut
        cap = self.budget - self.p - tail
        assert cap >= 0

        def cols(a, b):
            return torch.arange(a, b, device=self.device).expand(self.h, -1)

        for i, ids in self.ids.items():
            n = ids.size(1)
            old = self.old[i]
            recent = self.recent[i]
            own = recent.new_zeros(self.h, width)
            if self.policy in ("recent", "rand"):
                new = (
                    cols(left, self.cut).float()
                    if self.policy == "recent"
                    else torch.rand(self.h, nf, generator=self.rng, device=self.device)
                )
            else:
                # One tensor per reader. Gemma's final owner serves four global readers.
                if self.policy == "rescore":
                    old = torch.zeros_like(old)
                    recent = torch.zeros_like(recent)
                assert votes[i]
                for w in votes[i]:
                    assert w.shape == (self.h, self.p + n + prev + width)
                    if self.policy == "arrival":
                        own += w[:, -width:]
                    else:
                        recent += w[:, self.p + n : self.p + n + prev]
                        if self.policy in ("sum", "rescore"):
                            old += w[:, self.p : self.p + n]
                recent = torch.cat([recent, own], 1)
                new = recent[:, :nf]
                self.recent[i] = recent[:, nf:]
            scores = torch.cat([old, new], 1)
            candidates = torch.cat([ids, cols(left, self.cut)], 1)
            if n + nf > cap:
                keep = scores.topk(cap, dim=1).indices.sort(dim=1).values
                gather(
                    i,
                    torch.cat(
                        [
                            cols(0, self.p),
                            self.p + keep,
                            cols(self.p + n + nf, self.p + n + nf + tail),
                        ],
                        1,
                    ),
                )
                candidates = candidates.gather(1, keep)
                scores = scores.gather(1, keep)
                self.evictions += 1
            self.ids[i] = candidates
            self.old[i] = scores
        return self.p + tail + next(iter(self.ids.values())).size(1)

    def summary(self):
        assert all(torch.isfinite(x).all() for x in self.old.values())
        return dict(
            age=ages(self.widths, list(self.ids.values()), self.p, self.cut),
            evictions=self.evictions,
        )
