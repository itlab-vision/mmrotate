# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.runner import HOOKS, Hook, get_dist_info

from mmrotate.models.utils.quantum_layer import QuantumLayer


@HOOKS.register_module()
class QuantumLoggingHook(Hook):
    """Expose the latest branch scales and L2 norms to the standard logger.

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
        for name, layer in runner.model.named_modules():
            if not isinstance(layer, QuantumLayer):
                continue
            prefix = f'quantum/{name or "layer"}'
            branches = [('quantum', layer.out)]
            if layer.residual:
                branches.append(('classical', layer.residual_layer))
            for branch, module in branches:
                self._handles.append(
                    module.register_forward_hook(
                        self._collector(f'{prefix}/{branch}', layer, branch)))

    def _collector(self, key, layer, branch):

        def collect(module, inputs, output):
            if not self._active or not module.training:
                return
            values = output.detach().float()
            scale = layer.q_scale if branch == 'quantum' else layer.c_scale
            coefficient = (
                values.new_tensor(1.0)
                if scale is None else scale.detach().to(values).clone())
            effective = coefficient if layer.residual else 1.0
            norm = values.norm()
            self._metrics[f'{key}/scale'] = coefficient
            self._metrics[f'{key}/norm'] = norm
            self._metrics[f'{key}/weighted_norm'] = (norm * effective).abs()

        return collect

    def before_train_iter(self, runner):
        for key in list(runner.log_buffer.output):
            if key.startswith('quantum/'):
                del runner.log_buffer.output[key]
        self._metrics.clear()
        self._active = True

    def after_train_iter(self, runner):
        self._active = False
        # LoggerHook emits the current metrics at its configured interval.
        runner.log_buffer.output.update(
            {key: value.item()
             for key, value in self._metrics.items()})
        self._metrics.clear()

    def after_run(self, runner):
        self._active = False
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._metrics.clear()
