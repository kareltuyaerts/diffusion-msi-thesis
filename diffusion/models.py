# models.py

from denoising_diffusion_pytorch import Unet, GaussianDiffusion

def get_models():
    model = Unet(
        dim=64,
        channels=20,
        dim_mults=(1, 2, 4, 8),
        full_attn=[False, False, False, True],
        dropout=0.1
    )

    diffusion = GaussianDiffusion(
        model,
        image_size=16,
        timesteps=250,
        objective='pred_v',
        beta_schedule='sigmoid'
    )

    return model, diffusion
