"""Opt-in inference checkpoints and sharded MT50 observation collection."""
from pathlib import Path
import json
import os

import torch
from omegaconf import OmegaConf
from rl_games.common.algo_observer import AlgoObserver


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


class DiversityCheckpointObserver(AlgoObserver):
    """Save at frame boundaries, independent of reward/best-policy gating."""
    def __init__(self, cfg):
        self.cfg = OmegaConf.to_container(cfg, resolve=True)
        self.interval = int(cfg.diversity_checkpoint_every_frames)
        if self.interval <= 0:
            raise ValueError('Checkpoint interval must be positive')
        self.directory = Path(cfg.diversity_checkpoint_dir)
        self.bucket = 0

    def after_clear_stats(self):
        pass

    def after_init(self, algo):
        self.algo = algo
        self.save(0, 0)

    def save(self, frames, epoch):
        # model state includes all per-task observation/value normalizers.
        payload = {'format': 'mtbench_ppo_diversity_v1',
                   'model': getattr(self.algo.model, '_orig_mod', self.algo.model).state_dict(), 'cfg': self.cfg,
                   'frames': int(frames), 'frame': int(frames), 'epoch': int(epoch)}
        path = self.directory / f'frames_{frames:012d}.pt'
        atomic_save(payload, path)
        print(f'[diversity] checkpoint saved: {path}', flush=True)

    def after_print_stats(self, frame, epoch_num, total_time):
        # rl_games passes the previous frame into logging, but increments
        # algo.frame after training and before calling write_stats.
        frames = int(self.algo.frame)
        final = ((self.algo.max_epochs > 0 and epoch_num >= self.algo.max_epochs)
                 or (self.algo.max_frames > 0 and frames >= self.algo.max_frames))
        if frames // self.interval > self.bucket or final:
            self.save(frames, epoch_num)
            self.bucket = frames // self.interval


class StateWriter:
    """Write unnormalized observation features, excluding the task one-hot.

    These are policy observations (subject to the environment's observation
    clipping), not serialized simulator states. IDs support grouped splits.
    Output must be a fresh directory so exports cannot silently mix.
    """
    def __init__(self, settings, metadata, num_tasks):
        self.directory = Path(settings.output)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.target = int(settings.num_states)
        self.shard_size = int(settings.shard_size)
        self.stride = int(settings.stride)
        self.warmup = int(settings.warmup_steps)
        if min(self.target, self.shard_size, self.stride) <= 0 or self.warmup < 0:
            raise ValueError('Invalid collection size, stride, or warmup')
        self.num_tasks = num_tasks
        self.total = 0
        self.step = 0
        self.pending = []
        self.pending_size = 0
        self.shards = []
        self.episodes = None
        self.rng = torch.Generator().manual_seed(int(settings.seed))
        self.metadata = dict(metadata, settings=OmegaConf.to_container(settings, resolve=True),
                             features='unnormalized_clipped_observation_without_task_onehot',
                             num_tasks=num_tasks, complete=False)
        self.write_manifest()

    @property
    def done(self):
        return self.total >= self.target

    def record(self, obs, task_ids, actions, progress, head_ids=None, excess=None):
        if self.episodes is None:
            self.episodes = torch.zeros(obs.shape[0], dtype=torch.int64)
        if self.done or self.step < self.warmup or (self.step - self.warmup) % self.stride:
            return
        remaining = self.target - self.total
        ids = torch.arange(obs.shape[0])
        if remaining < len(ids):
            ids = torch.randperm(len(ids), generator=self.rng)[:remaining]
        gpu_ids = ids.to(obs.device)
        features = obs[gpu_ids, :-self.num_tasks].detach().float().cpu().clone()
        if not torch.isfinite(features).all():
            raise ValueError('Nonfinite observations in state export')
        batch = {'states': features, 'task_ids': task_ids[gpu_ids].detach().cpu().long(),
                 'env_ids': ids, 'episode_ids': self.episodes[ids].clone(),
                 'episode_steps': progress[gpu_ids].detach().cpu().long(),
                 'collection_steps': torch.full((len(ids),), self.step, dtype=torch.int64),
                 'actions': actions[gpu_ids].detach().float().cpu().clone()}
        if head_ids is not None:
            batch['head_task_ids'] = head_ids[gpu_ids].detach().cpu().long()
        if excess is not None:
            batch['is_excess'] = excess[gpu_ids].detach().cpu().bool()
        self.pending.append(batch)
        self.pending_size += len(ids)
        self.total += len(ids)
        if self.pending_size >= self.shard_size or self.done:
            self.flush()

    def advance(self, dones):
        if self.episodes is not None:
            self.episodes += dones.detach().cpu().long().reshape(-1)
        self.step += 1

    def flush(self):
        if not self.pending:
            return
        data = {key: torch.cat([b[key] for b in self.pending]) for key in self.pending[0]}
        for start in range(0, self.pending_size, self.shard_size):
            part = {k: v[start:start+self.shard_size] for k, v in data.items()}
            name = f'states_{len(self.shards):05d}.pt'
            atomic_save(part, self.directory / name)
            self.shards.append({'file': name, 'num_states': len(part['states'])})
        self.pending.clear()
        self.pending_size = 0
        self.write_manifest()

    def write_manifest(self):
        manifest = dict(self.metadata, num_states=self.total, shards=self.shards)
        tmp = self.directory / 'manifest.json.tmp'
        tmp.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, self.directory / 'manifest.json')

    def finish(self):
        self.flush()
        self.metadata['complete'] = self.done
        self.write_manifest()
        print(f'[diversity] saved {self.total:,} states to {self.directory}', flush=True)


def _is_complete(output_dir):
    m = Path(output_dir) / 'manifest.json'
    if not m.exists():
        return False
    try:
        return bool(json.loads(m.read_text()).get('complete'))
    except Exception:
        return False


def collect_ppo_states(player, cfg):
    import shutil
    if player.is_rnn:
        raise ValueError('This collector currently supports feedforward PPO only')
    items = cfg.state_collection.get('items') or [
        {'checkpoint': cfg.checkpoint, 'output': cfg.state_collection.output}
    ]
    env = player.env.env
    num_tasks = len(cfg.task_id)
    for item in items:
        ckpt_path = str(item['checkpoint'])
        out_dir = str(item['output'])
        if _is_complete(out_dir):
            print(f'[diversity] skipping already-complete export: {out_dir}', flush=True)
            continue
        shutil.rmtree(out_dir, ignore_errors=True)
        payload = torch.load(ckpt_path, map_location=player.device, weights_only=False)
        weights = {(k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k): v for k, v in payload['model'].items()}
        player.model.load_state_dict(weights, strict=True)
        player.model.eval()
        player.states = None
        sub_settings = OmegaConf.create({
            'output': out_dir,
            'num_states': int(cfg.state_collection.num_states),
            'shard_size': int(cfg.state_collection.shard_size),
            'stride': int(cfg.state_collection.stride),
            'warmup_steps': int(cfg.state_collection.warmup_steps),
            'seed': int(cfg.state_collection.seed),
        })
        writer = StateWriter(sub_settings,
                             {'method': 'random' if cfg.state_collection.get('uniform_random') else 'ppo',
                              'checkpoint': ckpt_path,
                              'checkpoint_frames': payload['frames'],
                              'task_list': list(cfg.task_id)}, num_tasks)
        obs = player.env_reset(player.env)
        player.get_batch_size(obs, 1)
        act_rng = torch.Generator(device=player.device).manual_seed(int(cfg.state_collection.seed) + 999)
        act_dim = int(player.actions_num)
        with torch.no_grad():
            while not writer.done:
                x = obs['obs'] if isinstance(obs, dict) else obs
                if cfg.state_collection.get('uniform_random'):
                    actions = torch.empty((x.shape[0], act_dim), device=x.device).uniform_(-1.0, 1.0, generator=act_rng)
                else:
                    actions = player.get_action(x, is_deterministic=False)
                writer.record(x, player.all_task_indices, actions, env.progress_buf)
                obs, _, dones, _ = player.env_step(player.env, actions)
                writer.advance(dones)
        writer.finish()

