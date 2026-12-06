"""Stage 1A: prosody projector + input-token row on a frozen Qwen3.5-4B.

Trainable: 2-layer MLP projector (with zero-init gate) + one <|prosody|> bias row.
Everything else is frozen, so the text-only path is bit-identical to the base
model -- intelligence on plain text cannot regress in this stage.

Run:  qwen_env/bin/python -u stage1/train_stage1a.py [--smoke] --out stage1/checkpoints/stage1a
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_data import PROSODY, JsonlReader, MimiStore, build_item, collate  # noqa: E402

MODEL = Path('/workspace/chroma_duplex_demo/models/qwen3.5-4b')
MIMI_ROOT = Path('/workspace/chroma_duplex_demo/dataset_features/mimi_user')


class Projector(nn.Module):
    def __init__(self, d_in=512, d_out=2560):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_out)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_out, d_out)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.gate * self.fc2(self.act(self.fc1(self.norm(x))))


def embed_batch(model, proj, bias, batch):
    emb = model.model.embed_tokens(batch['input_ids'])
    if batch['pos'].numel():
        v = proj(batch['vecs']) + bias
        emb = emb.clone()
        emb[batch['item_idx'], batch['pos']] = v.to(emb.dtype)
    return emb


def sched_scale(step, warmup, total, floor=0.1):
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def evaluate(model, proj, bias, tok, pid, store, reader, idxs, max_len, et, view):
    model.eval()
    tot, ntok, n = 0.0, 0, 0
    with torch.no_grad():
        for i in idxs:
            ex = reader.get(i)
            if ex.get('stale_conflict') or not ex.get('user_last'):
                continue
            item, err = build_item(ex, tok, pid, store, max_len, view, et)
            if err:
                continue
            batch = collate([item], tok.pad_token_id or tok.eos_token_id)
            batch = {k: v.cuda() for k, v in batch.items()}
            emb = embed_batch(model, proj, bias, batch)
            out = model(inputs_embeds=emb, attention_mask=batch['attention_mask'],
                        labels=batch['labels'])
            nt = int((batch['labels'] != -100).sum())
            ntok += nt
            tot += float(out.loss) * nt
            n += 1
    model.train()
    return {'loss': round(tot / max(1, ntok), 4), 'items': n, 'label_tokens': ntok}


def latency_probe(model, proj, bias, tok, pid, store, reader, idx, max_len, et, max_new=24):
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    ex = reader.get(idx)
    res = {}
    for view in ('speech', 'text'):
        item, err = build_item(ex, tok, pid, store, max_len, view, et)
        if err:
            res[view] = {'error': err}
            continue
        batch = collate([item], tok.pad_token_id or tok.eos_token_id)
        batch = {k: v.cuda() for k, v in batch.items()}
        emb = embed_batch(model, proj, bias, batch)
        with torch.no_grad():
            out = model(inputs_embeds=emb, attention_mask=batch['attention_mask'],
                        use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            lat, toks = [], []
            eos = tok.eos_token_id
            for _ in range(max_new):
                t0 = time.time()
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                lat.append((time.time() - t0) * 1000)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(-1)
                toks.append(int(nxt))
                if nxt.item() == eos:
                    break
        lat.sort()
        res[view] = {'step_ms_p50': round(lat[len(lat) // 2], 1),
                     'step_ms_p95': round(lat[int(len(lat) * 0.95)], 1),
                     'n_tokens': len(toks),
                     'text': tok.decode(toks)[:120],
                     'n_prosody_tokens': len(item['pos'])}
    torch.cuda.reset_peak_memory_stats()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='stage1/examples/train.jsonl')
    ap.add_argument('--val', default='stage1/examples/val.jsonl')
    ap.add_argument('--out', default='stage1/checkpoints/stage1a')
    ap.add_argument('--max-len', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bias-lr', type=float, default=3e-3)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--samples', type=int, default=20000)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--text-ratio', type=float, default=0.4)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--eval-n', type=int, default=64)
    ap.add_argument('--save-every', type=int, default=2000)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--max-hours', type=float, default=0)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--no-think', action='store_true', default=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.samples, args.epochs, args.batch, args.accum = 24, 1, 2, 2
        args.eval_every, args.eval_n, args.save_every, args.log_every = 8, 8, 1000, 2
        args.warmup, args.lr, args.bias_lr = 4, 1e-3, 3e-3

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train.jsonl', 'a')

    def log(rec):
        rec['t'] = round(time.time(), 1)
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        print(json.dumps(rec), flush=True)

    log({'event': 'start', 'args': {k: v for k, v in vars(args).items()}})

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.add_special_tokens({'additional_special_tokens': [PROSODY]})
    pid = tok.convert_tokens_to_ids(PROSODY)
    pad = tok.pad_token_id or tok.eos_token_id
    et = not args.no_think

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map='cuda', low_cpu_mem_usage=True)
    model.resize_token_embeddings(len(tok))
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()

    hidden = getattr(model.config, 'hidden_size', None) or \
        model.config.get_text_config().hidden_size
    proj = Projector(512, hidden).cuda()
    bias = torch.zeros(hidden, device='cuda', requires_grad=True)
    opt = torch.optim.AdamW([
        {'params': proj.parameters(), 'lr': args.lr, 'weight_decay': 0.01, '_lr': args.lr},
        {'params': [bias], 'lr': args.bias_lr, 'weight_decay': 0.0, '_lr': args.bias_lr},
    ])

    train = JsonlReader(args.train)
    val = JsonlReader(args.val)
    store = MimiStore(MIMI_ROOT)
    eval_idxs = random.Random(7).sample(range(len(val)), min(args.eval_n * 2, len(val)))

    total_opt = max(1, (args.samples * args.epochs) // (args.batch * args.accum))
    log({'event': 'data', 'train_items': len(train), 'val_items': len(val),
         'est_opt_steps': total_opt, 'pid': pid, 'pad': pad})

    step_micro = 0
    opt_step = 0
    t0 = time.time()
    tok_seen = 0
    skip = {}
    running = []

    for epoch in range(args.epochs):
        idxs = random.sample(range(len(train)), min(args.samples, len(train)))
        log({'event': 'epoch', 'epoch': epoch, 'items': len(idxs)})
        for chunk_start in range(0, len(idxs), args.batch):
            chunk = idxs[chunk_start:chunk_start + args.batch]
            items = []
            for i in chunk:
                ex = train.get(i)
                if ex.get('stale_conflict'):
                    skip['stale_conflict'] = skip.get('stale_conflict', 0) + 1
                    continue
                if not ex.get('user_last') or not ex['target'].get('text', '').strip():
                    skip['empty'] = skip.get('empty', 0) + 1
                    continue
                view = 'text' if random.random() < args.text_ratio else 'speech'
                item, err = build_item(ex, tok, pid, store, args.max_len, view, et)
                if err:
                    skip[err.split(':')[0]] = skip.get(err.split(':')[0], 0) + 1
                    continue
                items.append(item)
            if not items:
                continue
            batch = collate(items, pad)
            batch = {k: v.cuda() for k, v in batch.items()}
            emb = embed_batch(model, proj, bias, batch)
            outm = model(inputs_embeds=emb, attention_mask=batch['attention_mask'],
                         labels=batch['labels'])
            loss = outm.loss / args.accum
            loss.backward()
            running.append(float(outm.loss.detach()))
            tok_seen += int((batch['labels'] != -100).sum())
            step_micro += 1

            if step_micro % args.accum == 0:
                for g in opt.param_groups:
                    g['lr'] = g['_lr'] * sched_scale(opt_step, args.warmup, total_opt)
                torch.nn.utils.clip_grad_norm_(
                    list(proj.parameters()) + [bias], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0:
                    el = time.time() - t0
                    log({'event': 'step', 'step': opt_step, 'epoch': epoch,
                         'loss': round(float(np.mean(running[-50:])), 4),
                         'gate': round(float(proj.gate), 4),
                         'lr': opt.param_groups[0]['lr'],
                         'tok_s': round(tok_seen / max(el, 1), 1),
                         'elapsed_min': round(el / 60, 1),
                         'skip': skip})
                if opt_step % args.eval_every == 0:
                    ev_s = evaluate(model, proj, bias, tok, pid, store, val,
                                    eval_idxs, args.max_len, et, 'speech')
                    ev_t = evaluate(model, proj, bias, tok, pid, store, val,
                                    eval_idxs, args.max_len, et, 'text')
                    log({'event': 'eval', 'step': opt_step, 'speech': ev_s, 'text': ev_t,
                         'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)})
                if opt_step % args.save_every == 0:
                    torch.save({'projector': proj.state_dict(), 'bias': bias.detach().cpu(),
                                'pid': pid, 'step': opt_step, 'args': vars(args)},
                               out / f'projector_step{opt_step}.pt')
                if args.max_steps and opt_step >= args.max_steps:
                    break
                if args.max_hours and (time.time() - t0) / 3600 > args.max_hours:
                    break
        if args.max_steps and opt_step >= args.max_steps:
            break
        if args.max_hours and (time.time() - t0) / 3600 > args.max_hours:
            break

    ev_s = evaluate(model, proj, bias, tok, pid, store, val,
                    eval_idxs, args.max_len, et, 'speech')
    ev_t = evaluate(model, proj, bias, tok, pid, store, val,
                    eval_idxs, args.max_len, et, 'text')
    log({'event': 'final_eval', 'speech': ev_s, 'text': ev_t})

    probe = latency_probe(model, proj, bias, tok, pid, store, val,
                          eval_idxs[0] if eval_idxs else 0, args.max_len, et)
    log({'event': 'latency_probe', 'probe': probe,
         'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)})

    torch.save({'projector': proj.state_dict(), 'bias': bias.detach().cpu(),
                'pid': pid, 'step': opt_step, 'args': vars(args)},
               out / 'projector_final.pt')
    log({'event': 'done', 'opt_steps': opt_step, 'elapsed_min': round((time.time() - t0) / 60, 1),
         'skip': skip})


if __name__ == '__main__':
    main()
