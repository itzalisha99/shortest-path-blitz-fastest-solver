"""Shortest Path Blitz — fastest exact solver.

Reads one case from /input/<id>.in, writes answers to /output/<id>.out.
(For local testing: main.py <input-file> <output-file>.)

Method: Dijkstra with a binary heap, once per distinct query source,
stopping as soon as every target asked from that source is settled.
Distances are exact Python ints (answers can pass 2**53), zero-weight
edges and parallel edges are kept, s == t answers 0, unreachable is -1.

Speed tricks that matter against a plain textbook Dijkstra:
  * one fast C-level parse of the whole file (bytes.split + map(int, ...));
  * queries grouped by source, duplicate (s, t) pairs answered once;
  * versioned distance arrays: no O(N) distance list is built per
    source, which is what makes the many-source cases fast;
  * early stop per source: the search ends the moment the last target
    asked from that source leaves the heap;
  * a versioned target array, so the pop loop skips the dict lookup for
    every node nobody asked about;
  * no edges at all is answered straight from the input: only s == t
    is reachable, at distance 0, with no graph to build or search.
"""

import os
import sys
from heapq import heappop, heappush


def _write_answers(out_path, ans):
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        try:
            os.chmod(out_dir, 0o755)
        except OSError:
            pass
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, ans)))
        if ans:
            f.write("\n")


def solve(in_path, out_path):
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))

    n = nums[0]
    m = nums[1]
    q = nums[2]

    if m == 0:
        # No edges at all: the only reachable target is the source
        # itself, at distance 0; every other query is -1. Answer the
        # queries straight from the input, with no graph to build and
        # no search to run.
        ans = []
        idx = 3
        for _ in range(q):
            ans.append(0 if nums[idx] == nums[idx + 1] else -1)
            idx += 2
        _write_answers(out_path, ans)
        return

    # ---- adjacency: list of lists of (neighbour, weight) ----
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))

    # ---- queries grouped by source; duplicate pairs share one slot ----
    # by_src[s] = {t: [query positions with (s, t)]}
    by_src = {}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)

    ans = [-1] * q

    # ---- versioned distance arrays (no per-source O(N) reset) ----
    seen = [0] * n          # seen[v] == token  <=>  dist[v] is this source's
    dist = [0] * n
    tgt_seen = [0] * n      # tgt_seen[v] == token  <=>  v is a target asked
                            # from this source; lets the pop loop skip the
                            # dict lookup for every node that is not asked
    token = 0

    heappush_local = heappush
    heappop_local = heappop

    for s, targets in by_src.items():
        token += 1
        seen[s] = token
        dist[s] = 0
        for t in targets:
            tgt_seen[t] = token
        heap = [(0, s)]
        remaining = len(targets)
        while heap:
            d, u = heappop_local(heap)
            if seen[u] != token or dist[u] != d:
                continue  # stale heap entry
            if tgt_seen[u] == token:
                for qi in targets[u]:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break  # every target from this source is settled
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != token or nd < dist[v]:
                    seen[v] = token
                    dist[v] = nd
                    heappush_local(heap, (nd, v))

    _write_answers(out_path, ans)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        names = os.listdir("/input")
        in_name = next(nm for nm in names if nm.endswith(".in"))
        in_path = "/input/" + in_name
        out_path = "/output/" + in_name[:-3] + ".out"
    solve(in_path, out_path)


if __name__ == "__main__":
    main(sys.argv)
