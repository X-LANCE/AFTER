def load_model(base, *, device, dtype):
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    model = VoxCPM2Model.from_local(str(base), optimize=False, device=str(device))
    model.base_lm.to(dtype=dtype)
    return model.eval().requires_grad_(False)
