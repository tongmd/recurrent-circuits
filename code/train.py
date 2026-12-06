"""Train one looped transformer on one recipe; save metrics + checkpoint.

Usage:
  python train.py --task parity --inject 1 --pos learned --tsched prop \
      --seed 0 --outdir runs/parity_inj1_learned_prop_s0

Train lengths 2..16; eval lengths {16, 24, 32, 48, 64} x loop counts
{T_alg, T_alg+8} where T_alg = length (parity) or max carry chain (carry).
"""

import argparse, json, os, time
import torch
import torch.nn.functional as F

from tasks import TASKS, VOCAB_SIZE
from model import LoopedTransformer


def loops_for(task, n, tsched, train_max_n):
    if tsched == "prop":
        return n
    return train_max_n  # fixed


@torch.no_grad()
def evaluate(model, task, n, T, device, batch=256, iters=4):
    gen = TASKS[task]
    accs = []
    for _ in range(iters):
        inp, tgt = gen(batch, n, device=device)
        logits = model(inp, T)
        pred = logits.argmax(-1)
        m = tgt != -100
        # sequence-level exact match on supervised positions
        ok = ((pred == tgt) | ~m).all(dim=1)
        accs.append(ok.float().mean().item())
    return sum(accs) / len(accs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["parity", "carry"], required=True)
    p.add_argument("--inject", type=int, default=1)
    p.add_argument("--pos", choices=["learned", "nope"], default="learned")
    p.add_argument("--tsched", choices=["prop", "fixed"], default="prop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-max-n", type=int, default=16)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.outdir, exist_ok=True)

    model = LoopedTransformer(VOCAB_SIZE, d=args.d, layers=args.layers,
                              pos=args.pos, inject=bool(args.inject)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    gen = TASKS[args.task]

    log = []
    t0 = time.time()
    for step in range(args.steps):
        n = int(torch.randint(2, args.train_max_n + 1, (1,)))
        T = loops_for(args.task, n, args.tsched, args.train_max_n)
        inp, tgt = gen(args.batch, n, device=device)
        logits = model(inp, T)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tgt.view(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            acc16 = evaluate(model, args.task, args.train_max_n,
                             loops_for(args.task, args.train_max_n, args.tsched,
                                       args.train_max_n), device, iters=2)
            log.append({"step": step, "loss": loss.item(), "acc_id": acc16,
                        "sec": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)

    # final eval: length generalization x loop extrapolation
    evals = {}
    for n in [args.train_max_n, 24, 32, 48, 64]:
        T_alg = loops_for(args.task, n, args.tsched, args.train_max_n)
        for T in sorted({T_alg, T_alg + 8, max(T_alg // 2, 1)}):
            evals[f"n{n}_T{T}"] = evaluate(model, args.task, n, T, device)
    result = {"args": vars(args), "log": log, "evals": evals}
    with open(os.path.join(args.outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    torch.save(model.state_dict(), os.path.join(args.outdir, "model.pt"))
    print("EVALS", json.dumps(evals), flush=True)


if __name__ == "__main__":
    main()
