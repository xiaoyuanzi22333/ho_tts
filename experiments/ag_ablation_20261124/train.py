"""Four matched single-GPU runs. Checkpoints/logs use optimizer update as step."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from model import AblationModel
from src.pinyin_vocab import encode

ROOT = Path(__file__).resolve().parent
LOGS = ROOT.parent.parent / 'logs' / ROOT.name


def chunks(items, size):
    return [items[i:i+size] for i in range(0, len(items), size)]


def metric_sums():
    return dict(audio_sum=0., audio_count=0, text_sum=0., text_count=0,
                first_sum=0., first_correct=0, audio_correct=0, count=0)


def add(totals, values):
    for key in totals:
        value = values[key]
        totals[key] += float(value.detach()) if torch.is_tensor(value) else value


def means(t):
    return dict(audio_loss=t['audio_sum']/t['audio_count'], text_loss=t['text_sum']/t['text_count'],
                first_audio_loss=t['first_sum']/t['count'], first_audio_accuracy=t['first_correct']/t['count'],
                audio_accuracy=t['audio_correct']/t['audio_count'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=['baseline', 'text', 'tokens', 'both'])
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--micro-batch', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = (ROOT / 'smoke' if args.smoke else LOGS) / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume to continue; refusing to overwrite an existing run')
    samples = torch.load(ROOT/'data/samples.pt', weights_only=True)
    train = [x for x in samples if x['split']=='train']
    val = [x for x in samples if x['split']=='val']
    model = AblationModel(ROOT/'src/agtts_config.yaml', args.variant).cuda()
    # Hash only original backbone/head rows. All arms must have identical initialization.
    sha = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        sha.update(key.encode()); sha.update(value.cpu().numpy().tobytes())
    initialization = sha.hexdigest()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.1)
    groups = chunks(train, 64)
    config = dict(variant=args.variant, seed=42, steps=args.steps, global_batch=64,
                  micro_batch=args.micro_batch, optimizer='Adam', lr=5e-4, precision='bf16',
                  scheduler='StepLR: every 50 completed epochs, gamma=0.1', shuffle=False,
                  text_loss_weight=.01 if model.text_loss_enabled else 0., speaker=False,
                  dropout=False, train_count=len(train), val_count=len(val),
                  updates_per_epoch=len(groups), initialization_sha256=initialization,
                  dataset=json.loads((ROOT/'data/manifest.json').read_text()))
    (folder/'config.json').write_text(json.dumps(config, indent=2))
    step = 0
    if args.resume:
        saved = torch.load(folder/'last.pt', map_location='cpu', weights_only=True)
        assert saved['config']==config, 'Resume config differs'
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); step=saved['step']
        torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state(saved['cuda_rng'])
    writer = SummaryWriter(str(folder/'tensorboard'))
    log = (folder/'metrics.jsonl').open('a', buffering=1)
    print('RUN_READY', json.dumps(config), flush=True)

    def record(split, values):
        row = dict(step=step, epoch=step/len(groups), split=split, **values)
        log.write(json.dumps(row)+'\n')
        for key, value in values.items():
            writer.add_scalar(split+'/'+key, value, step)
        writer.flush()
        print(json.dumps(row), flush=True)

    def save():
        payload = dict(step=step, config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(payload, folder/'last.tmp'); os.replace(folder/'last.tmp', folder/'last.pt')
        # Preserve matching-step weights for all arms, rather than overwriting the evidence.
        torch.save(dict(step=step, config=config, model=model.state_dict()), folder/f'model_{step:06d}.pt')

    @torch.inference_mode()
    def evaluate():
        model.eval()
        for split, subset in [('train_probe', train[:32]), ('val', val)]:
            totals = metric_sums()
            for batch in chunks(subset, args.micro_batch):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    add(totals, model.losses(batch))
            record(split, means(totals))
        model.train()

    codec = None

    @torch.inference_mode()
    def generate():
        nonlocal codec
        import sys
        import torchaudio
        sys.path.insert(0, '/mnt/data1/ho/tts/WavTokenizer')
        from decoder.pretrained import WavTokenizer
        if codec is None:
            ckpt = Path('/mnt/data1/ho/tts/ckpt_codec')
            codec = WavTokenizer.from_pretrained0802(str(ckpt/'wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml'),
                         str(ckpt/'WavTokenizer_small_320_24k_4096.ckpt')).cuda().eval()
        bandwidth = torch.tensor([0], device='cuda')
        output = folder/'generation'/f'{step:06d}'; output.mkdir(parents=True, exist_ok=True)
        model.eval()
        probes = [next(x for x in train if x['id']==name) for name in ['000001', '000048', '001042']]
        probes += [next(x for x in val if x['id']=='000025')] + [x for x in val if x['id']!='000025'][:2]
        for name, text in [('novel_short','你好，很高兴认识你。'), ('novel_medium','今天下午天气不错，我们一起去公园散步吧。')]:
            phone = [x['id'] for x in encode(text)]
            assert None not in phone
            probes.append(dict(id=name, text=text, phone=torch.tensor(phone), split='novel'))
        reports = []

        def audio(codes, path):
            if not codes:
                return
            ids = torch.tensor([codes], device='cuda')
            # Use the same codec precision as the established decoder, not AR autocast.
            wave = codec.decode(codec.codes_to_features(ids), bandwidth_id=bandwidth).reshape(1,-1).float().cpu()
            torchaudio.save(str(path), wave, 24000, encoding='PCM_S', bits_per_sample=16, backend='soundfile')

        for index, x in enumerate(probes):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                codes, stop = model.generate(x['phone'].tolist())
            row = dict(id=x['id'], text=x['text'], split=x['split'], codes=codes, stop=stop,
                       ended=stop==4097, length=len(codes))
            if 'audio' in x:
                truth = x['audio'].tolist()
                row.update(target_length=len(truth), exact=codes==truth and stop==4097,
                           first_token_correct=bool(codes) and codes[0]==truth[0])
                if step==1000:
                    audio(truth, output/(x['id']+'_target.wav'))
                if index==0:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        seeded, end = model.generate(x['phone'].tolist(), seed=truth[:1])
                    row['gt_first_token_seeded_exact'] = seeded==truth and end==4097
                    audio(seeded, output/(x['id']+'_gt_seed1.wav'))
            audio(codes, output/(x['id']+'.wav'))
            reports.append(row)
        (output/'report.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2))
        print('GENERATION', step, [(x['id'], x.get('exact'), x['length'], x['ended']) for x in reports], flush=True)
        model.train()

    if step==0 and not args.smoke:
        evaluate()
    started = time.monotonic(); started_step=step
    while step < args.steps:
        batch = groups[step % len(groups)]
        totals = metric_sums(); optimizer.zero_grad(set_to_none=True)
        na=sum(len(x['audio'])+1 for x in batch); nt=model.text_count(batch)
        for micro in chunks(batch, args.micro_batch):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = model.losses(micro)
                loss=result['audio_sum']/na
                if model.text_loss_enabled:
                    loss=loss+.01*result['text_sum']/nt
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            loss.backward(); add(totals, result)
        optimizer.step(); step+=1
        if step % len(groups)==0:
            scheduler.step()
        values=means(totals)
        values.update(lr=optimizer.param_groups[0]['lr'], seconds_per_step=(time.monotonic()-started)/(step-started_step))
        record('train', values)
        if not args.smoke and (step%500==0 or step==args.steps):
            evaluate()
        if not args.smoke and (step%1000==0 or step==args.steps):
            save()
            if not args.smoke:
                generate()
    print('TRAINING_DONE', args.variant, step, flush=True)
    writer.close(); log.close()


if __name__=='__main__':
    main()
