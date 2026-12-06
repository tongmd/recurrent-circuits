"""Train looped transformer on the easy-to-hard prefix-sums benchmark
(Schwarzschild et al.): official 32-bit training set, official 512-bit test
set, plus intermediate lengths from a matched generator.

Community protocol: train n=32, extrapolate to n=512.
Arms: tsched prop (T=n) / log; seeds.
"""

import argparse, json, os, time
import torch
import torch.nn.functional as F

from tasks import BIT0, BOS, PAD, VOCAB_SIZE
from model import LoopedTransformer
from train2 import SCALES, loops_for, evaluate as ev_gen, make_gen


def load_eth(num_bits, root="eth_data"):
    from easy_to_hard_data import PrefixSumDataset
    ds = PrefixSumDataset(root, num_bits=num_bits, download=True)
    xs = (ds.inputs.squeeze(1) > 0).long()   # (N,1,n) ±0.5 -> (N,n) 0/1
    ys = ds.targets.long()                   # (N, n) prefix sums mod 2
    B, n = xs.shape
    inp = torch.full((B, n + 1), PAD, dtype=torch.long)
    inp[:, 0] = BOS
    inp[:, 1:] = xs + BIT0
    tgt = torch.full_like(inp, -100)
    tgt[:, 1:] = ys + BIT0
    return inp, tgt


@torch.no_grad()
def eval_fixed(model, inp, tgt, T, device, batch=64):
    accs, ptoks = [], []
    for i in range(0, min(len(inp), 512), batch):
        x, y = inp[i:i + batch].to(device), tgt[i:i + batch].to(device)
        lg = model(x, T)
        m = y != -100
        hit = lg.argmax(-1) == y
        accs.append(((hit | ~m).all(1)).float().mean().item())
        ptoks.append(((hit & m).sum() / m.sum()).item())
    return sum(accs) / len(accs), sum(ptoks) / len(ptoks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tsched", choices=["prop", "log"], default="prop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.outdir, exist_ok=True)
    tr_inp, tr_tgt = load_eth(32)
    model = LoopedTransformer(VOCAB_SIZE, d=128, heads=4, layers=2,
                              pos="nope", inject=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    N = len(tr_inp)
    log, t0 = [], time.time()
    for step in range(args.steps):
        idx = torch.randint(0, N, (args.batch,))
        x, y = tr_inp[idx].to(device), tr_tgt[idx].to(device)
        # random prefix crop for length curriculum within 32
        n = int(torch.randint(4, 33, (1,)))
        x, y = x[:, :n + 1], y[:, :n + 1]
        T = n if args.tsched == "prop" else loops_for("log", n)
        lg = model(x, T)
        loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), y.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0 or step == args.steps - 1:
            T32 = 32 if args.tsched == "prop" else loops_for("log", 32)
            acc, ptok = eval_fixed(model, tr_inp[:512], tr_tgt[:512], T32, device)
            log.append({"step": step, "loss": round(loss.item(), 5),
                        "acc32": round(acc, 4), "ptok32": round(ptok, 4),
                        "sec": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)

    evals = {}
    # official 512-bit test set
    te_inp, te_tgt = load_eth(512)
    T512 = 512 if args.tsched == "prop" else loops_for("log", 512)
    acc, ptok = eval_fixed(model, te_inp, te_tgt, T512, device, batch=16)
    evals["eth512"] = acc
    evals["eth512_ptok"] = round(ptok, 4)
    # intermediate lengths from matched generator
    gen, _ = make_gen("parity")
    for n in (64, 128, 256):
        T = n if args.tsched == "prop" else loops_for("log", n)
        acc, ptok = ev_gen(model, gen, n, T, device, False, batch=64, iters=2)
        evals[f"n{n}"] = acc
        evals[f"n{n}_ptok"] = round(ptok, 4)
    result = {"args": vars(args), "log": log, "evals": evals}
    with open(os.path.join(args.outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    torch.save(model.state_dict(), os.path.join(args.outdir, "model.pt"))
    print("EVALS", json.dumps(evals), flush=True)


if __name__ == "__main__":
    main()
