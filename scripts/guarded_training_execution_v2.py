"""Execution observations for user-authorized training with unresolved fault history.

Delegates the original numeric optimizer method once. Ordinary AMP skip/backoff
is recorded. No extra unscale, changed scale, precision, update or loss operation.
"""
import hashlib
import json
import math
import os
from pathlib import Path


def adjudicate_step(loss_finite, unscaled_finite, clipped_finite, found_inf,
                    genuine_delta, scale_before, scale_after, same_parameters,
                    model_finite, buffers_finite, EMA_finite):
    common = (loss_finite and model_finite and buffers_finite and EMA_finite
              and math.isfinite(found_inf) and found_inf >= 0
              and math.isfinite(scale_before) and math.isfinite(scale_after)
              and scale_before > 0 and scale_after > 0)
    if genuine_delta == 1:
        return bool(common and unscaled_finite and clipped_finite
                    and found_inf == 0 and scale_after > 0)
    return bool(common and genuine_delta == 0 and not unscaled_finite
                and found_inf > 0 and same_parameters
                and scale_after == scale_before * .5)


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def make_trainer(out, expected_nc, expected_size, expected_stems):
    import torch
    from ultralytics.models.yolo.segment import SegmentationTrainer

    def finite(tensors):
        tensors = list(tensors)
        return bool(tensors) and bool(torch.stack([
            torch.isfinite(t.detach()).all() for t in tensors
        ]).all().item())

    def parameter_SHA(model):
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            h.update(name.encode()); h.update(str(p.dtype).encode())
            h.update(str(tuple(p.shape)).encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    class ObservedOriginalTrainer(SegmentationTrainer):
        def _setup_train(self):
            from ultralytics.utils import LOGGER
            messages = []
            original_info = LOGGER.info
            def observed_info(msg, *args, **kwargs):
                if 'AMP:' in str(msg):
                    messages.append(str(msg))
                return original_info(msg, *args, **kwargs)
            LOGGER.info = observed_info
            try:
                super()._setup_train()
            finally:
                LOGGER.info = original_info
            assert self.world_size == 1 and self.amp and self.args.amp
            assert any('checks passed' in x for x in messages)
            assert not any('skipped' in x.lower() for x in messages)
            assert self.model.model[-1].nc == expected_nc
            assert self.args.imgsz == expected_size and self.args.batch == 4
            assert self.args.workers == 4 and self.args.epochs == 120
            assert isinstance(self.optimizer, torch.optim.AdamW)
            assert sorted(Path(x).stem for x in self.train_loader.dataset.im_files) == sorted(expected_stems)
            assert self.train_loader.num_workers == 4
            assert self.scaler.get_scale() == 65536
            self.actual_genuine_calls = 0
            self.original_attempts = 0
            self.original_skips = 0
            self.optimizer.register_step_post_hook(self._genuine)
            unscale = self.scaler.unscale_
            step = self.scaler.step

            def observed_unscale(optimizer):
                value = unscale(optimizer)
                self.unscaled_finite = finite(p.grad for p in self.model.parameters() if p.grad is not None)
                self.skip_before_SHA = None if self.unscaled_finite else parameter_SHA(self.model)
                return value

            def observed_scaler_step(optimizer, *args, **kwargs):
                self.clipped_finite = finite(p.grad for p in self.model.parameters() if p.grad is not None)
                state = self.scaler._per_optimizer_states[id(optimizer)]
                self.observed_found_inf = sum(float(v.item()) for v in state['found_inf_per_device'].values())
                if self.observed_found_inf == 0:
                    assert self.unscaled_finite and self.clipped_finite, 'Nonfinite genuine update refused'
                return step(optimizer, *args, **kwargs)

            self.scaler.unscale_ = observed_unscale
            self.scaler.step = observed_scaler_step
            children = []
            for role in ('train_loader', 'test_loader'):
                loader = getattr(self, role, None)
                iterator = getattr(loader, 'iterator', None)
                for worker in getattr(iterator, '_workers', []):
                    proc = Path('/proc') / str(worker.pid)
                    argv = [x.decode(errors='replace') for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
                    stat = (proc / 'stat').read_text().split(') ', 1)[1].split()
                    children.append(dict(role=role, pid=worker.pid, owner_pid=os.getpid(),
                        start_ticks=stat[19], uid=(proc / 'status').read_text().split('Uid:',1)[1].split()[0], argv=argv))
            dump(out / 'actual_loader_and_AMP_setup.json', dict(
                actual_AMP_pass=True, actual_AMP_skipped=False, messages=messages,
                loader_images=len(self.train_loader.dataset),
                loader_batches=len(self.train_loader),
                warmup_iterations=max(round(self.args.warmup_epochs * len(self.train_loader)), 100),
                fit_stems=sorted(Path(x).stem for x in self.train_loader.dataset.im_files),
                actual_args=vars(self.args),
                initial_scaler_state=self.scaler.state_dict(),
                genuine_optimizer_calls=0, unresolved_memory_history=True,
                owned_loader_children=children))

        def _genuine(self, optimizer, args, kwargs):
            self.actual_genuine_calls += 1

        def optimizer_step(self):
            self.original_attempts += 1
            self.unscaled_finite = self.clipped_finite = None
            self.observed_found_inf = None
            self.skip_before_SHA = None
            before = self.actual_genuine_calls
            scale_before = float(self.scaler.get_scale())
            loss_finite = finite([self.loss, self.loss_items])
            try:
                assert loss_finite, 'Nonfinite original loss'
                super().optimizer_step()
                delta = self.actual_genuine_calls - before
                scale_after = float(self.scaler.get_scale())
                same = self.skip_before_SHA is not None and self.skip_before_SHA == parameter_SHA(self.model)
                params = finite(self.model.parameters())
                buffers = finite(self.model.buffers())
                ema = self.ema is not None and finite(self.ema.ema.parameters()) and finite(self.ema.ema.buffers())
                passed = adjudicate_step(loss_finite, self.unscaled_finite, self.clipped_finite,
                    self.observed_found_inf, delta, scale_before, scale_after, same, params, buffers, ema)
                record = dict(attempt=self.original_attempts, epoch=self.epoch + 1,
                    genuine_delta=delta, genuine_calls=self.actual_genuine_calls,
                    scale_before=scale_before, scale_after=scale_after,
                    found_inf=self.observed_found_inf, unscaled_finite=self.unscaled_finite,
                    clipped_finite=self.clipped_finite, finite_loss=loss_finite,
                    finite_parameters=params, finite_buffers=buffers, finite_EMA=ema,
                    skipped_parameters_unchanged=same if delta == 0 else None, passed=passed)
                with (out / 'original_optimizer_execution.jsonl').open('a', encoding='utf8') as f:
                    f.write(json.dumps(record, allow_nan=False) + '\n')
                assert passed, 'Original optimizer execution observation failed'
                if delta == 0:
                    self.original_skips += 1
            except BaseException:
                raw = {name: p.grad.detach().cpu() for name, p in self.model.named_parameters() if p.grad is not None}
                torch.save(dict(gradients=raw, loss=self.loss.detach().cpu(),
                    loss_items=self.loss_items.detach().cpu(), attempt=self.original_attempts,
                    genuine_calls=self.actual_genuine_calls, scale_before=scale_before),
                    out / f'fault_original_attempt_{self.original_attempts}.pt')
                raise

    return ObservedOriginalTrainer
