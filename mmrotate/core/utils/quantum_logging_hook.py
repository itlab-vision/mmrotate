# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.runner import HOOKS, Hook, get_dist_info

from mmrotate.models.utils.quantum_layer import QuantumLayer


@HOOKS.register_module()
class QuantumLoggingHook(Hook):
    """Log branch scales and the last output vectors alongside training logs.

    Metrics come from the last forward call of each branch in the current
    batch. Distributed training uses the local values from rank zero.
    """

    def __init__(self):
        self._handles = []
        self._metrics = {}
        self._active = False

    def before_run(self, runner):
        if get_dist_info()[0] != 0:
            return
        layers = [(name, layer)
                  for name, layer in runner.model.named_modules()
                  if isinstance(layer, QuantumLayer)]
        for index, (name, layer) in enumerate(layers):
            prefix = 'quantum' if len(layers) == 1 else f'quantum/{index}'
            branches = [('quantum', layer.out)]
            if layer.residual:
                branches.append(('classical', layer.residual_layer))
            for branch, module in branches:
                self._handles.append(
                    module.register_forward_hook(
                        self._collector(prefix, layer, branch)))

    def _collector(self, key, layer, branch):

        def collect(module, inputs, output):
            if not self._active or not module.training:
                return
            if output.numel() == 0:
                return
            values = output.detach().reshape(-1, output.shape[-1])[-1].clone()
            label = 'q' if branch == 'quantum' else 'c'
            if layer.residual:
                scale = layer.q_scale if branch == 'quantum' else layer.c_scale
                coefficient = (
                    values.new_tensor(1.0)
                    if scale is None else scale.detach().to(values).clone())
                self._metrics[f'{key}/{label}_scale'] = coefficient
            self._metrics[f'{key}/{label}_out'] = values

        return collect

    def before_train_iter(self, runner):
        self._metrics.clear()
        runner.log_buffer.output.pop('quantum', None)
        self._active = get_dist_info()[0] == 0

    def after_train_iter(self, runner):
        self._active = False
        if not self._metrics:
            return
        metrics = {
            key: ([round(v, 5) for v in value.tolist()]
                  if key.endswith('_out') else value.item())
            for key, value in self._metrics.items()
        }
        runner.log_buffer.output['quantum'] = self._format_metrics(
            metrics, runner)
        self._metrics.clear()

    def after_run(self, runner):
        self._active = False
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._metrics.clear()

    def _format_metrics(self, log_dict, runner):
        blocks = []
        layers = [(name, layer)
                  for name, layer in runner.model.named_modules()
                  if isinstance(layer, QuantumLayer)]
        for index, (name, _) in enumerate(layers):
            prefix = 'quantum' if len(layers) == 1 else f'quantum/{index}'
            lines = []
            for field in ('q_scale', 'c_scale', 'q_out', 'c_out'):
                key = f'{prefix}/{field}'
                if key in log_dict:
                    value = log_dict[key]
                    text = f'{value:.8f}' if isinstance(value,
                                                        float) else str(value)
                    lines.append(f'  {field}: {text}')
            if lines:
                blocks.append(f'{name or "QuantumLayer"}:\n' +
                              '\n'.join(lines))
        return '\n' + '\n'.join(blocks) + '\n'
