"""Restricted loading of our own checkpoint's NumPy string group IDs."""
def load(path,torch,np):
    unsafe=set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    allowed={'numpy._core.multiarray.scalar','numpy.dtype'}
    assert unsafe<=allowed,('Unexpected checkpoint globals',unsafe)
    types=[np._core.multiarray.scalar,np.dtype,type(np.dtype('U3'))]
    with torch.serialization.safe_globals(types):
        result=torch.load(path,map_location='cpu',weights_only=True)
    assert set(result)=={'delta','fit_EO_mean','context_mode','epochs','fit_groups'}
    assert result['epochs']==8 and result['context_mode'] in ['actual','constant']
    assert [str(x) for x in result['fit_groups']]==[f'G{i:02}' for i in range(1,13)]
    result['fit_groups']=[str(x) for x in result['fit_groups']]
    assert all(type(x) is str for x in result['fit_groups'])
    assert all(isinstance(v,torch.Tensor) and v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in result['delta'].values())
    assert isinstance(result['fit_EO_mean'],torch.Tensor) and result['fit_EO_mean'].shape==(1536,)
    return result
