"""Course Step 3: decoders, evaluation-only judges and latent analysis.
All model selection uses validation data. No judge/probe gradients train decoders.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STYLE_NAMES = {'mnist': ['ink', 'slant', 'width'],
               'svhn': ['brightness', 'contrast', 'red', 'green', 'blue']}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def write_json(path, obj):
    path = Path(path); temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save_torch(path, obj):
    path = Path(path); temp = path.with_suffix('.tmp.pt')
    torch.save(obj, temp); temp.replace(path)


def load(path):
    # These project-owned checkpoints contain NumPy/Python RNG states.
    return torch.load(path, map_location='cpu', weights_only=False)


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else [])


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if torch.cuda.is_available() and s['cuda']: torch.cuda.set_rng_state_all(s['cuda'])


def domain_architecture(domain):
    # Separate random, trainable copy for q(z|x,e), not the frozen contrastive encoder.
    if domain == 'mnist':
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(),
                             nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 64))
    layers = []
    for a, b in zip((3, 32, 64, 128), (32, 64, 128, 256)):
        layers += [nn.Conv2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(1024, 64))


class Decoder(nn.Module):
    def __init__(self, domain, kind='D2'):
        super().__init__()
        self.domain, self.kind = domain, kind
        self.fc = nn.Linear(64 + (16 if kind == 'D2' else 0), 128 * 4 * 4)
        self.up = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
                                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                                nn.ConvTranspose2d(32, 1 if domain == 'mnist' else 3,
                                                   4, 2, 1), nn.Sigmoid())
        if kind == 'D2':
            self.q_features = domain_architecture(domain)
            self.q_head = nn.Linear(128, 32)

    def posterior(self, x, e):
        return self.q_head(torch.cat((self.q_features(x), e), 1)).chunk(2, 1)

    def decode(self, e, z=None):
        if self.kind == 'D2':
            if z is None: raise ValueError('D2 requires z')
            e = torch.cat((e, z), 1)
        x = self.up(self.fc(e).reshape(-1, 128, 4, 4))
        return x[:, :, 2:30, 2:30] if self.domain == 'mnist' else x

    def forward(self, x, e, sample=True):
        if self.kind == 'D1':
            return self.decode(e), None, None
        mu, logvar = self.posterior(x, e)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu) if sample else mu
        return self.decode(e, z), mu, logvar


class Judge(nn.Module):
    """Implementation choice: small CNN, trained ONLY as an evaluation classifier."""
    def __init__(self, domain):
        super().__init__()
        c = 1 if domain == 'mnist' else 3
        self.net = nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(2048, 128),
            nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x): return self.net(x)


def reconstruction(pred, target, domain):
    per_pixel = (F.binary_cross_entropy(pred, target, reduction='none')
                 if domain == 'mnist' else (pred - target).square())
    return per_pixel.flatten(1).sum(1)


def kl_dimensions(mu, logvar):
    return 0.5 * (mu.square() + logvar.exp() - 1 - logvar)


def style_stats(x, domain):
    if domain == 'svhn':
        return torch.cat((x.mean((1, 2, 3))[:, None],
                          x.std((1, 2, 3), unbiased=False)[:, None], x.mean((2, 3))), 1)
    w = x[:, 0]; mass = w.sum((1, 2)).clamp_min(1e-8)
    xx = torch.arange(w.shape[2], device=x.device, dtype=x.dtype)[None, None, :]
    yy = torch.arange(w.shape[1], device=x.device, dtype=x.dtype)[None, :, None]
    cx = (w * xx).sum((1, 2)) / mass; cy = (w * yy).sum((1, 2)) / mass
    dx = xx - cx[:, None, None]; dy = yy - cy[:, None, None]
    mu11 = (w * dx * dy).sum((1, 2)) / mass
    mu02 = (w * dy.square()).sum((1, 2)) / mass
    width = ((w * dx.square()).sum((1, 2)) / mass).clamp_min(0).sqrt()
    return torch.stack((w.mean((1, 2)), mu11 / mu02.clamp_min(1e-8), width), 1)


def image_batch(split, ids):
    return split['x'][ids].to(DEVICE, dtype=torch.float32) / 255


def prepare(args):
    from torchvision.datasets import MNIST, SVHN
    manifest = json.loads((args.indices / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        if fingerprint(args.indices / name) != expected:
            raise ValueError(f'Index checksum mismatch: {name}')
    cp = args.encoder_run / 'frozen_encoders.pt'
    checkpoint = load(cp)
    if checkpoint['step'] != 30000: raise ValueError('Expected final 30,000-step encoder')
    spec = importlib.util.spec_from_file_location('original_training', args.encoder_run / 'train_embedding.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    net = module.ContrastiveEncoders().to(DEVICE)
    net.load_state_dict(checkpoint['model']); net.eval().requires_grad_(False)
    cp_hash = fingerprint(cp)
    args.cache.mkdir(parents=True, exist_ok=True)
    for domain in ('mnist', 'svhn'):
        path = args.cache / f'{domain}.pt'
        key = dict(encoder=cp_hash, indices=fingerprint(args.indices / f'{domain}_splits.npz'))
        if path.exists() and load(path)['key'] == key:
            print('Using verified cache:', domain, flush=True); continue
        ids = np.load(args.indices / f'{domain}_splits.npz')
        result = dict(key=key, domain=domain)
        for official in ('train', 'test'):
            ds = (MNIST(str(args.raw), train=official == 'train', download=True)
                  if domain == 'mnist' else SVHN(str(args.raw / 'SVHN'), split=official, download=True))
            x = ds.data[:, None] if domain == 'mnist' else torch.from_numpy(ds.data)
            y = torch.as_tensor(ds.targets if domain == 'mnist' else ds.labels).long()
            embeds, stats = [], []
            encoder = net.mnist if domain == 'mnist' else net.svhn
            with torch.inference_mode():
                for start in range(0, len(x), 512):
                    batch = x[start:start + 512].to(DEVICE, dtype=torch.float32) / 255
                    embeds.append(F.normalize(encoder(batch), dim=1).cpu())
                    stats.append(style_stats(batch, domain).cpu())
            embeds, stats = torch.cat(embeds), torch.cat(stats)
            for split in (('train', 'val') if official == 'train' else ('test',)):
                select = torch.as_tensor(ids[split].copy())
                result[split] = dict(x=x[select], y=y[select], e=embeds[select],
                                     style=stats[select], original_indices=select)
        mean = result['train']['style'].mean(0)
        std = result['train']['style'].std(0, unbiased=False).clamp_min(1e-6)
        result['style_mean'], result['style_std'] = mean, std
        save_torch(path, result)
        print('Prepared frozen embeddings and uint8 images:', domain, flush=True)


def config_for(args, domain, kind, seed, data):
    return dict(domain=domain, kind=kind, seed=seed, data=data['key'],
        lr=0.001, batch=128, kl_weight=1.0, latent=16, patience=4,
        max_epochs=args.epochs if kind != 'judge' else args.judge_epochs,
        precision='float32', stop_metric='val_accuracy' if kind == 'judge' else 'val_reconstruction_posterior_mean',
        source_sha256=fingerprint(Path(__file__)))


def train_one(args, domain, kind, seed):
    seed_all(seed)
    data = load(args.cache / f'{domain}.pt')
    out = args.output / domain / f'{kind}_seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    config = config_for(args, domain, kind, seed, data)
    model = (Judge(domain) if kind == 'judge' else Decoder(domain, kind)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    state = dict(epoch=0, best=-1.0 if kind == 'judge' else float('inf'), bad=0,
                 history=[], done=False)
    if (out / 'latest.pt').exists():
        ck = load(out / 'latest.pt')
        if ck['config'] != config: raise ValueError(f'Configuration changed at {out}; use a new output folder')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if isinstance(value, torch.Tensor) and key != 'step': opt_state[key] = value.to(DEVICE)
        state = ck['state']; restore_rng(ck['rng'])
    write_json(out / 'config.json', dict(config, trainable_parameters=sum(p.numel() for p in model.parameters())))
    if state['done']:
        print('Already complete:', out, flush=True); return
    train, val = data['train'], data['val']
    max_epochs = config['max_epochs']
    for epoch in range(state['epoch'] + 1, max_epochs + 1):
        model.train(); order = torch.randperm(len(train['x']))
        totals = np.zeros(3)
        for start in range(0, len(order), 128):
            ids = order[start:start + 128]; x = image_batch(train, ids)
            optimizer.zero_grad(set_to_none=True)
            if kind == 'judge':
                loss = F.cross_entropy(model(x), train['y'][ids].to(DEVICE))
                rec, kl = loss, loss.new_zeros(())
            else:
                e = train['e'][ids].to(DEVICE)
                pred, mu, logvar = model(x, e, sample=True)
                rec = reconstruction(pred, x, domain).mean()
                kl = kl_dimensions(mu, logvar).sum(1).mean() if kind == 'D2' else rec.new_zeros(())
                loss = rec + kl
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss; resume last completed epoch')
            loss.backward(); optimizer.step()
            totals += np.array([loss.item(), rec.item(), kl.item()]) * len(ids)
        model.eval(); val_sum, count = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(val['x']), 128):
                ids = slice(start, start + 128); x = image_batch(val, ids)
                if kind == 'judge':
                    val_sum += (model(x).argmax(1).cpu() == val['y'][ids]).sum().item()
                else:
                    pred, _, _ = model(x, val['e'][ids].to(DEVICE), sample=False)
                    val_sum += reconstruction(pred, x, domain).sum().item()
                count += len(x)
        score = val_sum / count
        improved = score > state['best'] if kind == 'judge' else score < state['best']
        state['bad'] = 0 if improved else state['bad'] + 1
        if improved:
            state['best'] = score
            save_torch(out / 'best.pt', dict(model=model.state_dict(), config=config, epoch=epoch,
                       validation_score=score, trainable_parameters=sum(p.numel() for p in model.parameters())))
        state['history'].append(dict(epoch=epoch, train_loss=totals[0]/len(order),
            train_reconstruction=totals[1]/len(order), train_KL=totals[2]/len(order), validation=score))
        state['epoch'] = epoch
        state['done'] = state['bad'] >= 4 or epoch == max_epochs
        save_torch(out / 'latest.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   config=config, state=copy.deepcopy(state), rng=rng_state()))
        write_json(out / 'history.json', state['history'])
        print(f'{domain} {kind} seed={seed} epoch={epoch} train={totals[0]/len(order):.3f} '
              f'validation={score:.5f} patience={state["bad"]}/4', flush=True)
        if state['done']: break


def plot_grid(images, rows, cols, path, title, rowlabels=None, collabels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.35), squeeze=False)
    for i, ax in enumerate(axes.flat):
        im = images[i].detach().cpu().permute(1, 2, 0).numpy().squeeze()
        ax.imshow(im, cmap='gray' if images.shape[1] == 1 else None, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if rowlabels and i % cols == 0: ax.set_ylabel(rowlabels[i//cols], fontsize=8)
        if collabels and i < cols: ax.set_title(collabels[i], fontsize=8)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def latent_probes(args, domain, model, data, out):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, r2_score
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    mu_sets = {}
    for split in ('train', 'val', 'test'):
        mu = []
        with torch.inference_mode():
            for start in range(0, len(data[split]['x']), 256):
                ids = slice(start, start+256)
                m, _ = model.posterior(image_batch(data[split], ids), data[split]['e'][ids].to(DEVICE))
                mu.append(m.cpu().numpy())
        mu_sets[split] = np.concatenate(mu)
    rows, selection = [], {}
    with threadpool_limits(limits=2):
        scaler = StandardScaler().fit(mu_sets['train'])
        a, b, c = [scaler.transform(mu_sets[s]).astype(np.float64) for s in ('train', 'val', 'test')]
        candidates = []
        for C in (0.001, 0.01, 0.1, 1., 10., 100.):
            probe = LogisticRegression(C=C, max_iter=5000, tol=1e-5, random_state=2026)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning); probe.fit(a, data['train']['y'].numpy())
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                raise RuntimeError('Latent logistic probe did not converge; increase max_iter in a new evaluation')
            candidates.append((float(accuracy_score(data['val']['y'], probe.predict(b))), C, probe))
        v, C, best = max(candidates, key=lambda r:r[0])
        rows.append(dict(metric='z_digit_accuracy', value=float(accuracy_score(data['test']['y'], best.predict(c))),
                         selected_regularization=C))
        selection['digit'] = [dict(C=C, validation_accuracy=v) for v,C,_ in candidates]
        mean, std = data['style_mean'].numpy(), data['style_std'].numpy()
        targets = {s:(data[s]['style'].numpy()-mean)/std for s in ('train','val','test')}
        for j, name in enumerate(STYLE_NAMES[domain]):
            candidates = []
            for alpha in (0.001, 0.01, 0.1, 1., 10., 100., 1000.):
                probe = Ridge(alpha=alpha).fit(a, targets['train'][:,j])
                candidates.append((float(r2_score(targets['val'][:,j], probe.predict(b))), alpha, probe))
            _, alpha, best = max(candidates, key=lambda r:r[0])
            rows.append(dict(metric=f'z_style_{name}_R2', value=float(r2_score(targets['test'][:,j], best.predict(c))),
                             selected_regularization=alpha))
            selection[name] = [dict(alpha=a, validation_R2=v) for v,a,_ in candidates]
    np.savez_compressed(out / 'posterior_means.npz', **mu_sets)
    write_json(out / 'probe_validation_selection.json', selection)
    return rows


def evaluate_one(args, domain, kind, seed, judge, data):
    model_path = args.output / domain / f'{kind}_seed_{seed}' / 'best.pt'
    if not load(model_path.parent / 'latest.pt')['state']['done']:
        raise ValueError(f'Training is not complete: {model_path.parent}')
    ck = load(model_path)
    model = Decoder(domain, kind).to(DEVICE); model.load_state_dict(ck['model'])
    model.eval().requires_grad_(False)
    out = model_path.parent / 'evaluation'; out.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = json.loads((model_path.parent / 'history.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot([h['epoch'] for h in history], [h['train_reconstruction'] for h in history], label='Train reconstruction')
    axes[0].plot([h['epoch'] for h in history], [h['validation'] for h in history], label='Validation: posterior mean')
    axes[0].set(xlabel='Epoch', ylabel='Pixel-summed reconstruction'); axes[0].legend()
    axes[1].plot([h['epoch'] for h in history], [h['train_KL'] for h in history])
    axes[1].set(xlabel='Epoch', ylabel='Training KL (sum over dimensions)')
    fig.tight_layout(); fig.savefig(out / 'training_curves.png', dpi=150); plt.close(fig)
    metrics = []
    def add(name, value): metrics.append(dict(domain=domain, kind=kind, seed=seed, metric=name, value=float(value)))
    test = data['test']
    original = np.load(args.indices / f'{domain}_evaluation.npy')
    mapping = {int(v):i for i,v in enumerate(test['original_indices'])}
    eval_ids = np.array([mapping[int(v)] for v in original])
    figure_original = np.load(args.indices / f'{domain}_figures.npy')
    efig = np.array([mapping[int(v)] for v in figure_original[:,0]])
    zfig = np.array([mapping[int(v)] for v in figure_original[:,1]])
    np.savez_compressed(out/'evaluation_indices.npz', evaluation=original,
                        embedding_rows=figure_original[:,0], z_columns=figure_original[:,1])
    seed_all(92026)  # Fixed evaluation randomness independent of model training seed.
    prior_z = torch.randn(1000, 8, 16)
    np.save(out/'prior_z.npy', prior_z.numpy())
    sums = dict(rec=0., zero=0., variation_rec=0., retention=0., change=0., pixel_std=0.)
    kl_list, style_list = [], []
    with torch.inference_mode():
        for start in range(0,1000,64):
            ids = eval_ids[start:start+64]; x = image_batch(test, ids); e = test['e'][ids].to(DEVICE)
            reconstruction_mean, mu, lv = model(x,e,sample=False)
            sums['rec'] += reconstruction(reconstruction_mean,x,domain).sum().item()
            if kind == 'D2':
                zero = model.decode(e,torch.zeros_like(mu))
                kl_list.append(kl_dimensions(mu,lv).cpu())
                z = prior_z[start:start+len(ids)].reshape(-1,16).to(DEVICE)
                varied = model.decode(e.repeat_interleave(8,0),z)
            else:
                zero = reconstruction_mean
                varied = reconstruction_mean.repeat_interleave(8,0)
            sums['zero'] += reconstruction(zero,x,domain).sum().item()
            sums['variation_rec'] += reconstruction(varied,x.repeat_interleave(8,0),domain).sum().item()
            sums['retention'] += (judge(varied).argmax(1).cpu()==test['y'][ids].repeat_interleave(8)).sum().item()
            grouped = varied.reshape(len(ids),8,*x.shape[1:])
            sums['change'] += (grouped-zero[:,None]).abs().flatten(2).mean((1,2)).sum().item()
            sums['pixel_std'] += grouped.std(1,unbiased=False).flatten(1).mean(1).sum().item()
            standardized = (style_stats(varied,domain).cpu()-data['style_mean'])/data['style_std']
            style_list.append(standardized.reshape(len(ids),8,-1).std(1,unbiased=False))
        add('reconstruction_posterior_mean_pixel_sum',sums['rec']/1000)
        add('reconstruction_z_zero_pixel_sum',sums['zero']/1000)
        add('prior_variation_reconstruction_pixel_sum',sums['variation_rec']/8000)
        add('digit_retention',sums['retention']/8000)
        add('z_change_mean_abs_vs_zero',sums['change']/1000)
        add('variation_pixel_std',sums['pixel_std']/1000)
        spread = torch.cat(style_list).mean(0)
        for name,value in zip(STYLE_NAMES[domain],spread): add(f'style_spread_{name}',value)
        if kind == 'D2':
            kldim = torch.cat(kl_list).mean(0)
            for j,value in enumerate(kldim): add(f'KL_dim_{j}',value)
            add('KL_total',kldim.sum()); add('active_dimensions_KL_gt_0.01',(kldim>0.01).sum())
        add('trainable_parameter_count',ck['trainable_parameters'])
        x = image_batch(test,efig); e = test['e'][efig].to(DEVICE)
        pred,mu,lv = model(x,e,sample=False)
        zero = model.decode(e,torch.zeros_like(mu)) if kind=='D2' else pred
        plot_grid(torch.cat((x,pred,zero)),3,10,out/'reconstructions.png',
                  f'{domain} {kind} seed {seed}', ['Original','Posterior mean' if kind=='D2' else 'D1','z=0' if kind=='D2' else 'D1 repeated'])
        if kind == 'D2':
            z = prior_z[:10].to(DEVICE).reshape(-1,16)
            variations = model.decode(e.repeat_interleave(8,0),z)
            plot_grid(variations,10,8,out/'variations.png','Fixed embedding per row; eight independent prior z',
                      [f'digit {d}' for d in range(10)])
            zx = image_batch(test,zfig)
            zmean,_ = model.posterior(zx,test['e'][zfig].to(DEVICE))
            swapped = model.decode(e.repeat_interleave(10,0),zmean.repeat(10,1))
            plot_grid(swapped,10,10,out/'swap_grid.png','Rows: embedding digit; columns: posterior z digit',
                      [f'e: {d}' for d in range(10)],[f'z: {d}' for d in range(10)])
            plot_grid(torch.cat((x,zx)),2,10,out/'swap_sources.png','Fixed sources for the swap grid', ['e source','z source'])
            output_stats = style_stats(swapped,domain).cpu().numpy()
            source_stats = style_stats(zx,domain).cpu().numpy()
            source_stats = np.tile(source_stats,(10,1))
            correlation_rows=[]
            for j,name in enumerate(STYLE_NAMES[domain]):
                if np.std(output_stats[:,j])<1e-12 or np.std(source_stats[:,j])<1e-12:
                    correlation_rows.append(dict(statistic=name,pearson_r=None,reason='constant statistic'))
                else:
                    corr=float(np.corrcoef(output_stats[:,j],source_stats[:,j])[0,1])
                    add(f'swap_source_correlation_{name}',corr)
                    correlation_rows.append(dict(statistic=name,pearson_r=corr))
            write_json(out/'swap_correlations.json',correlation_rows)
            np.savez_compressed(out/'swap_style_values.npz',output=output_stats,z_source=source_stats)
            # Plot KL and save exact values for collapse diagnosis.
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,3)); ax.bar(range(16),kldim.numpy())
            ax.axhline(.01,color='red',linestyle='--'); ax.set(xlabel='z dimension',ylabel='Mean KL')
            fig.tight_layout(); fig.savefig(out/'KL_dimensions.png',dpi=150); plt.close(fig)
    if kind=='D2':
        probe_rows = latent_probes(args,domain,model,data,out)
        for row in probe_rows:
            add(row['metric'],row['value'])
        write_json(out/'z_probe_metrics.json',probe_rows)
    write_json(out/'metrics.json',metrics)
    write_json(out/'evaluation_config.json',dict(checkpoint_sha256=fingerprint(model_path),
        embedding_sha256=data['key']['encoder'],evaluation_seed=92026,examples=1000,variations=8,
        style_std='population',style_scaling='project training images only',
        reconstruction='pixel sum; BCE MNIST, squared error SVHN',
        posterior_probes='posterior means; train fit, validation selection, final full-test score',
        correlation='signed Pearson r across fixed 100-cell swap grid',
        selected_epoch=ck['epoch'],selected_validation_reconstruction=ck['validation_score']))
    return metrics


def evaluate(args):
    import pandas as pd
    all_metrics=[]; judge_rows=[]
    for domain in ('mnist','svhn'):
        data=load(args.cache/f'{domain}.pt')
        judge=Judge(domain).to(DEVICE)
        if not load(args.output/domain/'judge_seed_2026'/'latest.pt')['state']['done']:
            raise ValueError(f'Judge training is incomplete: {domain}')
        jck=load(args.output/domain/'judge_seed_2026'/'best.pt')
        judge.load_state_dict(jck['model']); judge.eval().requires_grad_(False)
        correct=0
        with torch.inference_mode():
            for start in range(0,len(data['test']['x']),256):
                ids=slice(start,start+256)
                correct+=(judge(image_batch(data['test'],ids)).argmax(1).cpu()==data['test']['y'][ids]).sum().item()
        judge_rows.append(dict(domain=domain,real_test_accuracy=correct/len(data['test']['x']),
                               selected_epoch=jck['epoch'],validation_accuracy=jck['validation_score']))
        for kind,seeds in (('D1',[2026]),('D2',[2026,2027])):
            for seed in seeds:
                print('Evaluating',domain,kind,seed,flush=True)
                all_metrics+=evaluate_one(args,domain,kind,seed,judge,data)
                pd.DataFrame(all_metrics).to_csv(args.output/'step3_metrics_per_seed.csv',index=False)
    table=pd.DataFrame(all_metrics)
    grouped=table.groupby(['domain','kind','metric'])['value'].agg(['mean','std','count']).reset_index()
    grouped.to_csv(args.output/'step3_metrics_summary.csv',index=False)
    pd.DataFrame(judge_rows).to_csv(args.output/'judge_reference_accuracy.csv',index=False)
    write_json(args.output/'step3_metrics_per_seed.json',all_metrics)
    print(grouped.to_string(index=False)); print('STEP 3 EVALUATION COMPLETE:',args.output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','judges','decoders','evaluate','all'])
    p.add_argument('--encoder-run',type=Path,required=True)
    p.add_argument('--indices',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('/content/unclip_step3_cache'))
    p.add_argument('--raw',type=Path,default=Path('/content/unclip_eval_data'))
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--judge-epochs',type=int,default=20)
    args=p.parse_args()
    if not 1<=args.epochs<=30: p.error('decoder epochs must be 1..30')
    if not torch.cuda.is_available(): raise SystemExit('Select a Colab GPU runtime')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action in ('prepare','all'): prepare(args)
    if args.action in ('judges','all'):
        for d in ('mnist','svhn'): train_one(args,d,'judge',2026)
    if args.action in ('decoders','all'):
        for d in ('mnist','svhn'):
            train_one(args,d,'D1',2026)
            for seed in (2026,2027): train_one(args,d,'D2',seed)
    if args.action in ('evaluate','all'): evaluate(args)


if __name__=='__main__': main()
