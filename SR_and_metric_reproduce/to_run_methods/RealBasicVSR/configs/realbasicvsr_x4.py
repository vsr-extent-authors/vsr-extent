exp_name = 'realbasicvsr_x4'

scale = 4

# Inference-oriented config for the orchestrator.
#
# Notes:
#   - We intentionally do not build discriminator/perceptual/GAN losses here.
#     They are not needed for inference and can trigger extra dependency/weight
#     loading paths.
#   - spynet_pretrained=None is important: the checkpoint already contains
#     the needed weights, and runtime downloads are not allowed.
#   - is_use_ema=True keeps the EMA generator branch available for checkpoints
#     that provide generator_ema weights.

model = dict(
    type='RealBasicVSR',
    generator=dict(
        type='RealBasicVSRNet',
        spynet_pretrained=None,
        is_sequential_cleaning=True,
    ),
    pixel_loss=dict(type='L1Loss', loss_weight=1.0, reduction='mean'),
    cleaning_loss=dict(type='L1Loss', loss_weight=1.0, reduction='mean'),
    is_use_sharpened_gt_in_pixel=True,
    is_use_ema=True,
)

train_cfg = dict()

# The batch wrapper sets metrics=None again at runtime to avoid metric paths.
test_cfg = dict(metrics=[])

dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = f'./experiments/{exp_name}'
load_from = None
resume_from = None
workflow = [('train', 1)]