# Transformation des données (exemple)
import torch
def add_noise(images, noise_factor=0.2):
    noisy = images + noise_factor * torch.randn_like(images)
    noisy = torch.clamp(noisy, 0., 1.)
    return noisy

def transform_data(data, noise=False, noise_factor=0.2):
    if noise:
        return add_noise(data, noise_factor)
    return data
# Transformation des données (exemple)
import torch
def add_noise(images, noise_factor=0.2):
    noisy = images + noise_factor * torch.randn_like(images)
    noisy = torch.clamp(noisy, 0., 1.)
    return noisy

def transform_data(data, noise=False, noise_factor=0.2):
    if noise:
        return add_noise(data, noise_factor)
    return data
