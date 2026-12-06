"""Stage 2 teacher-forced validation + greedy tool exactness + prosody ablation."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_data import PROSODY, MimiStore  # noqa: E402
from stage2_data import CTRL_TOKENS, build_item, collate  # noqa: E402
from train_stage1a import Projector  # noqa: E402
from train_stage2 import AuxHead, embed  # noqa: E402

import os as _os  # noqa: E402
MODEL = Path(_os.environ.get('AIDEN_BASE_MODEL',
                             '/workspace/chroma_duplex_demo/models/qwen3.5-4b'))
MIMI = Path('/workspace/chroma_duplex_demo/dataset_features/mimi_user')
IM_START = '<|im_start|>'

CALL_RE = re.compile(r'<function=([^>]+)>(.*?)</function>', re.S)
PARAM_RE = re.compile(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>', re.S)


def load_all(ckpt):
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.add_special_tokens({'additional_special_tokens': [PROSODY] + CTRL_TOKENS})
    pid = tok.convert_tokens_to_ids(PROSODY)
    ctrl_ids = [tok.convert_tokens_to_ids(t) for t in CTRL_TOKENS]
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map='cuda', low_cpu_mem_usage=True)
    vocab = model.get_input_embeddings().weight.shape[0]
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = ck['lora_cfg']
    model = get_peft_model(model, LoraConfig(r=cfg['r'], lora_alpha=cfg['lora_alpha'],
                                             lora_dropout=0.0, bias='none',
                                             task_type='CAUSAL_LM',
                                             target_modules=cfg['target_modules']))
    model.load_state_dict(ck['lora'], strict=False)
    model.eval()
    hidden = ck['bias'].shape[0]
    proj = Projector(512, hidden).cuda()
    proj.load_state_dict(ck['projector'])
    proj.eval()
    bias = ck['bias'].cuda()
    ctrl_emb = ck['ctrl_emb'].cuda()
    ctrl_norm = torch.nn.LayerNorm(hidden).cuda()
    ctrl_norm.load_state_dict(ck['ctrl_norm'])
    ctrl_out = torch.nn.Linear(hidden, len(CTRL_TOKENS), bias=False).cuda()
    ctrl_out.load_state_dict(ck['ctrl_out'])
    aux_head = AuxHead(hidden).cuda()
    aux_head.load_state_dict(ck['aux_head'])
    return (tok, pid, ctrl_ids, model, vocab, proj, bias, ctrl_emb, ctrl_norm,
            ctrl_out, aux_head, ck)


def parse_calls(text):
    out = []
    for name, body in CALL_RE.findall(text):
        args = {k.strip(): v.strip() for k, v in PARAM_RE.findall(body)}
        out.append({'name': name.strip(), 'arguments': args})
    return out


def norm_args(args):
    return {k: str(v).strip().lower() for k, v in (args or {}).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val', default='stage2/examples/val.jsonl')
    ap.add_argument('--ckpt', default='stage2/checkpoints/c/stage2_final.pt')
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--gen-n', type=int, default=500)
    ap.add_argument('--ablate-n', type=int, default=1200)
    ap.add_argument('--tool-all', action='store_true')
    ap.add_argument('--max-new', type=int, default=96)
    ap.add_argument('--out', default='stage2/validation/tf_val.json')
    args = ap.parse_args()

    (tok, pid, ctrl_ids, model, vocab, proj, bias, ctrl_emb, ctrl_norm, ctrl_out,
     aux_head, ck) = load_all(args.ckpt)
    pad = tok.pad_token_id or tok.eos_token_id
    store = MimiStore(MIMI)
    rows = [json.loads(l) for l in Path(args.val).read_text().splitlines() if l.strip()]

    confusion = [[0] * len(CTRL_TOKENS) for _ in CTRL_TOKENS]
    per_dec = defaultdict(lambda: [0, 0])
    text_tot = text_n = 0
    text_tot_tb = text_n_tb = 0
    skipped = Counter()
    t0 = time.time()

    @torch.no_grad()
    def predict(batch):
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        emb = embed(model, proj, bias, ctrl_emb, batch, vocab)
        out = model(inputs_embeds=emb, attention_mask=batch['attention_mask'],
                    labels=batch['labels'], output_hidden_states=True, use_cache=False)
        nt = int((batch['labels'] != -100).sum())
        loss = float(out.loss.detach())
        pred = None
        if batch['ctrl_pos'].numel():
            hs = out.hidden_states[-1][0, batch['ctrl_pos'] - 1].float()
            pred = int(ctrl_out(ctrl_norm(hs)).argmax(-1))
        return loss, nt, pred

    with torch.no_grad():
        for i, win in enumerate(rows):
            item, err = build_item(win, tok, pid, ctrl_ids, store, args.max_len)
            if err:
                skipped[err.split(':')[0]] += 1
                continue
            batch = collate([item], pad)
            loss, nt, pred = predict(batch)
            if nt == 0:
                continue
            text_tot += loss * nt
            text_n += nt
            if nt > 1:
                text_tot_tb += loss * nt
                text_n_tb += nt
            if pred is not None and win['target']['control']:
                gold = ctrl_ids.index(tok.convert_tokens_to_ids(win['target']['control']))
                confusion[gold][pred] += 1
                per_dec[win['decision']][0] += int(pred == gold)
                per_dec[win['decision']][1] += 1
            if i % 500 == 0:
                print(json.dumps({'i': i, 'seen': sum(sum(r) for r in confusion),
                                  'elapsed_min': round((time.time() - t0) / 60, 1)}), flush=True)

    n = sum(sum(r) for r in confusion)
    corr = sum(confusion[c][c] for c in range(len(CTRL_TOKENS)))
    tf = {'ckpt': args.ckpt, 'step': ck.get('step'), 'windows': len(rows),
          'skipped': dict(skipped), 'ctrl_n': n,
          'ctrl_acc': round(corr / max(1, n), 4),
          'per_class': {CTRL_TOKENS[c]: {'n': sum(confusion[c]),
                                         'acc': round(confusion[c][c] / max(1, sum(confusion[c])), 3)}
                        for c in range(len(CTRL_TOKENS))},
          'per_decision': {k: {'acc': round(v[0] / max(1, v[1]), 3), 'n': v[1]}
                           for k, v in sorted(per_dec.items())},
          'confusion': confusion,
          'text_loss_all': round(text_tot / max(1, text_n), 4),
          'text_loss_textbearing': round(text_tot_tb / max(1, text_n_tb), 4),
          'label_tokens': text_n, 'label_tokens_textbearing': text_n_tb}

    # ---- prosody ablation on control accuracy (teacher forced)
    idxs = random.Random(3).sample(range(len(rows)), min(args.ablate_n, len(rows)))
    abl = {}
    for mode in ('zero', 'shuffle'):
        conf = [[0] * len(CTRL_TOKENS) for _ in CTRL_TOKENS]
        for i in idxs:
            win = rows[i]
            if not win['target']['control']:
                continue
            item, err = build_item(win, tok, pid, ctrl_ids, store, args.max_len,
                                   prosody_mode=mode)
            if err:
                continue
            batch = collate([item], pad)
            _, _, pred = predict(batch)
            gold = ctrl_ids.index(tok.convert_tokens_to_ids(win['target']['control']))
            if pred is not None:
                conf[gold][pred] += 1
        nn = sum(sum(r) for r in conf)
        cc = sum(conf[c][c] for c in range(len(CTRL_TOKENS)))
        abl[mode] = {'n': nn, 'acc': round(cc / max(1, nn), 4),
                     'per_class': {CTRL_TOKENS[c]: {'n': sum(conf[c]),
                                                    'acc': round(conf[c][c] / max(1, sum(conf[c])), 3)}
                                   for c in range(len(CTRL_TOKENS))}}
    tf['ablation'] = abl

    # ---- greedy tool exactness / no-call (free decode of the answer after the decision)
    if args.tool_all:
        cand = [w for w in rows if w['target']['tool_calls']]
    else:
        cand = [w for w in rows if w['target']['tool_calls'] or w.get('no_call')]
        random.Random(5).shuffle(cand)
        cand = cand[:args.gen_n]
    tool = {'n': 0, 'exact': 0, 'name_ok': 0, 'args_ok': 0, 'nocall_n': 0,
            'false_calls': 0, 'samples': [], 'rows': [],
            'by_stratum': {'first_request': {'n': 0, 'call': 0, 'exact': 0},
                           'prior_result': {'n': 0, 'call': 0, 'exact': 0}}}
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    with torch.no_grad():
        for win in cand:
            item, err = build_item(win, tok, pid, ctrl_ids, store, args.max_len)
            if err or not item['ctrl_pos']:
                continue
            cp = item['ctrl_pos'][0]
            prompt = item['ids'][:cp]
            ids = torch.tensor([prompt], device='cuda')
            emb = embed(model, proj, bias, ctrl_emb,
                        {'input_ids': ids,
                         'pos': torch.tensor(item['pos'], device='cuda'),
                         'vecs': torch.tensor(item['vecs'], device='cuda')}, vocab)
            ctrl_vec = ctrl_emb[
                ctrl_ids.index(tok.convert_tokens_to_ids(win['target']['control']))]
            emb = torch.cat([emb, ctrl_vec.view(1, 1, -1).to(emb.dtype)], dim=1)
            gen = []
            past = None
            for _ in range(args.max_new):
                o = model(inputs_embeds=emb, use_cache=True) if past is None else \
                    model(input_ids=torch.tensor([[gen[-1]]], device='cuda'),
                          past_key_values=past, use_cache=True)
                past = o.past_key_values
                nxt = int(o.logits[0, -1].argmax(-1))
                if nxt == im_end:
                    break
                gen.append(nxt)
                emb = None
            text = tok.decode(gen)
            calls = parse_calls(text)
            gold = win['target']['tool_calls']
            if gold:
                tool['n'] += 1
                prior = bool(win.get('tool_ctx'))
                stratum = 'prior_result' if prior else 'first_request'
                st = tool['by_stratum'][stratum]
                st['n'] += 1
                st['call'] += int(bool(calls))
                tool['rows'].append({'id': win['id'], 'stratum': stratum,
                                     'gold': [g['name'] for g in gold],
                                     'gen': [c['name'] for c in calls]})
                if len(calls) == len(gold):
                    pairs = list(zip(calls, gold))
                    name_ok = all(c['name'] == g['name'] for c, g in pairs)
                    args_ok = all(norm_args(c['arguments']) == norm_args(g['arguments'])
                                  for c, g in pairs)
                    tool['name_ok'] += int(name_ok)
                    tool['args_ok'] += int(args_ok)
                    tool['exact'] += int(name_ok and args_ok)
                    st['exact'] += int(name_ok and args_ok)
                    if len(tool['samples']) < 8:
                        tool['samples'].append({'id': win['id'], 'gold': gold,
                                                'gen': calls, 'text': text[:200]})
                elif len(tool['samples']) < 8:
                    tool['samples'].append({'id': win['id'], 'gold': gold,
                                            'gen': calls, 'text': text[:200]})
            else:
                tool['nocall_n'] += 1
                if calls:
                    tool['false_calls'] += 1
                    if len(tool['samples']) < 8:
                        tool['samples'].append({'id': win['id'], 'gold': None,
                                                'gen': calls, 'text': text[:200]})
    tf['tool'] = tool
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(tf, indent=1) + '\n')
    print(json.dumps(tf, indent=1))


if __name__ == '__main__':
    main()
