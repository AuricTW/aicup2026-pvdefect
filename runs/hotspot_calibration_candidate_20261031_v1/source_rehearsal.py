"""Only change: apply the same rotation family to source rehearsal images."""
from rehearsal import Rehearsal
from source_rotation import install


class SourceRotatedRehearsal(Rehearsal):
    def __init__(self,scope,bare_prepare,source):
        source_scope=dict(scope)
        source_scope['prepare_batch']=bare_prepare
        self.source_rotator=install(source_scope)
        super().__init__(scope,source_scope['prepare_batch'],source)

    def reset(self):
        super().reset()
        self.source_rotator.reset()

    def train_epoch(self,*args,**kwargs):
        result=super().train_epoch(*args,**kwargs)
        assert self.source_rotator.draws==self.draws
        self.last_epoch.update(source_rotation_draws=self.source_rotator.draws,
            source_rotation_angles_sha256=self.source_rotator.digest.hexdigest(),
            source_rotation_seed=20261045)
        return result
