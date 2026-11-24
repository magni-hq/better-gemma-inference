"""Read ``g4bench latency_trace`` lines of a server.log: hops from a request's last token to the next request's admission.

    python kernels/trace_arrivals.py results/runs/<run>/points/<point>/server.log --skip 16 --take 40 --conc 4
The client keeps ``conc`` requests in flight, so the (k + conc)-th arrival follows the k-th finish; ``--skip`` drops the 8
probe requests, the warm-up (2 x conc) and earlier points logged by the same server. All times in ms.
"""

from __future__ import annotations

import argparse
import bisect
import json

KEY = "g4bench latency_trace: "


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(int(q * len(xs)), len(xs) - 1)] if xs else float("nan")


def load(path):
    ev = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if KEY in line:
            try:
                d = json.loads(line.split(KEY, 1)[1])
            except ValueError:
                continue
            ev += [(d["p"], *e) for e in d["ev"]]
    return ev


def table(title, rows):
    print(f"\n{title}")
    for name, xs in rows:
        if xs:
            print(f"  {name:58s} n={len(xs):5d}  med {pct(xs, .5):7.2f}  p90 {pct(xs, .9):7.2f}  mean {sum(xs) / len(xs):7.2f}")


def main(path, skip=0, take=10 ** 9, conc=4):
    ev = load(path)
    outs = {}  # rid -> output event
    for e in ev:
        if e[1] == "O":
            for r in e[6]:
                outs[r] = e
    adm = {e[2]: e for e in ev if e[1] == "A"}
    steps = sorted((e[2:] for e in ev if e[1] == "S"), key=lambda s: s[0])
    reqs = {e[2]: (e[3], e[4]) for e in ev if e[1] == "R"}
    both = [r for r in reqs if r in outs and r in adm and len(reqs[r][1]) == 4 and "render0" in reqs[r][0]]
    arr = sorted(both, key=lambda r: reqs[r][0]["data"])[skip:skip + take]
    fin = sorted(arr, key=lambda r: reqs[r][0]["end"])
    # the (k + conc)-th arrival follows the k-th finish; a longer silence is a burst boundary
    pairs = [(f, r) for f, r in zip(fin, arr[conc:]) if 0 < reqs[r][0]["data"] - reqs[f][0]["end"] < 0.2]
    t0, t1 = reqs[arr[0]][0]["data"], max(reqs[r][0]["end"] for r in arr)
    steps = [x for x in steps if t0 <= x[0] <= t1]
    starts = [x[0] for x in steps]
    print(f"{path}\nrequests {len(reqs)} pairs {len(pairs)} steps {len(steps)}")
    h = {k: [] for k in ("put_get", "get_enc", "enc_send", "send_dec", "dec", "dec_proc", "proc", "proc_w", "w_end", "end_conn",
                         "conn_data", "data_body", "body_asgi", "asgi_render", "render", "render_send", "send", "send_cdec",
                         "cdec", "pre", "pre_pull", "pull_sched", "total_put", "total_pull", "srv_out", "client", "srv_in")}
    for f, a in pairs:
        o, (g, fr) = outs[f], reqs[f]
        n, A = reqs[a][0], adm[a]
        tp, tg, te, ts = o[2:6]
        tp = max((x[4] for x in steps[max(bisect.bisect(starts, tg) - 3, 0):bisect.bisect(starts, tg)] if x[4] <= tg), default=tp)
        w = g["w"]
        first_fin_w = next((x for x in w if x >= fr[3]), w[-1])
        seq = [("put_get", tp, tg), ("get_enc", tg, te), ("enc_send", te, ts), ("send_dec", ts, fr[0]), ("dec", fr[0], fr[1]),
               ("dec_proc", fr[1], fr[2]), ("proc", fr[2], fr[3]), ("proc_w", fr[3], first_fin_w), ("w_end", first_fin_w, g["end"]),
               ("end_conn", g["end"], n["conn"]), ("conn_data", n["conn"], n["data"]), ("data_body", n["data"], n["body"]),
               ("body_asgi", n["body"], n["asgi"]), ("asgi_render", n["asgi"], n["render0"]), ("render", n["render0"], n["render1"]),
               ("render_send", n["render1"], n["send0"]), ("send", n["send0"], n["send1"]), ("send_cdec", n["send0"], A[3]),
               ("cdec", A[3], A[4]), ("pre", A[4], A[5]), ("pre_pull", A[5], A[6]), ("pull_sched", A[6], A[7]),
               ("total_put", tp, A[5]), ("total_pull", tp, A[6]), ("srv_out", tp, g["end"]), ("client", g["end"], n["data"]),
               ("srv_in", n["data"], A[5])]
        for k, x, y in seq:
            h[k].append((y - x) * 1e3)
    names = {"put_get": "core: outputs queued -> output thread has them", "get_enc": "core: msgpack encode", "enc_send": "core: zmq send call",
             "send_dec": "zmq -> frontend starts decoding", "dec": "frontend: msgpack decode", "dec_proc": "frontend: -> output_handler",
             "proc": "frontend: process_outputs (detokenize)", "proc_w": "frontend: -> finish chunk write", "w_end": "frontend: usage / [DONE] / end of body",
             "end_conn": "CLIENT + loopback: end of body -> TCP accept", "conn_data": "TCP accept -> first request bytes", "data_body": "first bytes -> body complete",
             "body_asgi": "body complete -> ASGI app", "asgi_render": "ASGI app: routing, parse, validate -> tokenizer", "render": "tokenize (render)",
             "render_send": "-> engine request built, sent", "send": "   (zmq send call)", "send_cdec": "zmq -> core input thread decodes",
             "cdec": "core: msgpack decode", "pre": "core: preprocess -> input queue", "pre_pull": "core: input queue -> pulled", "pull_sched": "core: pulled -> scheduled",
             "srv_out": "SERVER OUT: outputs queued -> end of body", "client": "CLIENT: end of body -> first request bytes", "srv_in": "SERVER IN: first bytes -> input queue",
             "total_put": "TOTAL: outputs queued -> next request in input queue", "total_pull": "TOTAL: outputs queued -> pulled"}
    table("finish -> next arrival", [(names[k], v) for k, v in h.items()])
    hit = sum(x < 10.0 for x in h["total_pull"])
    print(f"  joined the next batch (pulled < 10 ms after the outputs): {hit} of {len(h['total_pull'])}")
    tot = sorted(h["total_put"])
    if tot:
        print("  TOTAL percentiles:", " ".join(f"p{q}={pct(tot, q / 100):.2f}" for q in (5, 10, 25, 50, 75, 90, 95)))
    if pairs and "cc0" in reqs[pairs[0][1]][0]:
        fine = [("ASGI app -> completion handler (routing, parse, validate)", "asgi", "cc0"), ("handler -> render", "cc0", "render0"),
                ("render_prompts", "render0", "rp1"), ("-> tokenizer starts", "rp1", "tok0"), ("tokenizer call", "tok0", "tok1"),
                ("-> process_for_engine", "tok1", "pe0"), ("process_for_engine", "pe0", "pe1"), ("-> render done", "pe1", "render1"),
                ("sampling params .. handler returns", "render1", "cc1"), ("-> response start", "cc1", "start"),
                ("response start write", "start", "start1"), ("-> AsyncLLM.add_request", "start1", "ar0"),
                ("-> process_inputs", "ar0", "pi0"), ("process_inputs", "pi0", "pi1"), ("-> OutputProcessor.add_request", "pi1", "op0"),
                ("OutputProcessor.add_request", "op0", "op1"), ("-> zmq send", "op1", "send0"), ("zmq send", "send0", "send1")]
        table("server in, fine", [(t, [(reqs[r][0][y] - reqs[r][0][x]) * 1e3 for _, r in pairs if x in reqs[r][0] and y in reqs[r][0]])
                                  for t, x, y in fine])
    # request-side TTFT components
    ttft = [(reqs[r][0]["first"] - reqs[r][0]["data"]) * 1e3 for r in arr if "first" in reqs[r][0]]
    conn = [(reqs[r][0]["data"] - reqs[r][0]["conn"]) * 1e3 for r in arr]
    table("all requests", [("server TTFT: first bytes -> first chunk write", ttft), ("accept -> first bytes", conn)])
    mode = {}
    for p, s in zip(steps, steps[1:]):
        if s[0] - p[0] > 0.5:
            continue
        key = ("mixed" if s[8] else "decode", "c<=1" if s[7] <= 1 else "c2-4" if s[7] <= 4 else "c5+")
        m = mode.setdefault(key, {k: [] for k in ("gap", "sched", "prep", "target", "update", "post", "drafter_left", "slack", "step")})
        m["gap"].append((s[0] - p[4]) * 1e3)
        m["sched"].append((s[1] - s[0]) * 1e3)
        m["prep"].append((s[2] - s[1]) * 1e3)
        m["target"].append((s[3] - s[2]) * 1e3)
        m["update"].append((s[4] - s[3]) * 1e3)
        m["step"].append((s[0] - p[0]) * 1e3)
        if p[6]:
            m["drafter_left"].append((p[6] - p[4]) * 1e3)
            m["slack"].append((p[6] - s[2]) * 1e3)
    for key, m in sorted(mode.items()):
        table(f"steps {key}", [("previous outputs queued -> step start", m["gap"]), ("schedule()", m["sched"]),
                               ("schedule done -> forward launch (host prep)", m["prep"]), ("launch -> tokens on host", m["target"]),
                               ("tokens -> outputs ready (update_from_output)", m["update"]), ("prev outputs ready -> drafter end on GPU", m["drafter_left"]),
                               ("slack: forward launch -> previous drafter end", m["slack"]), ("step", m["step"])])
    for proc in ("core", "frontend"):
        g = [e[3] for e in ev if e[0] == proc and e[1] == "G" and t0 <= e[2] <= t1]
        if g:
            print(f"GC pauses > 0.5 ms, {proc}: n={len(g)} med {pct(g, .5):.2f} p90 {pct(g, .9):.2f} max {max(g):.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="+")
    ap.add_argument("--skip", type=int, default=0, help="requests to skip (probes, warm-up, earlier points of the log)")
    ap.add_argument("--take", type=int, default=10 ** 9)
    ap.add_argument("--conc", type=int, default=4)
    a = ap.parse_args()
    for p in a.log:
        main(p, a.skip, a.take, a.conc)
