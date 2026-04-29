import torch
import torch.nn as nn
from src.config.config import IMG_SIZE

class DenoiseAutoencoder(nn.Module):
    def __init__(self, latent_dim=128, input_shape=(3, IMG_SIZE, IMG_SIZE)):
        super().__init__()
        self.target_shape = input_shape
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            enc_out = self.encoder_cnn(dummy)
            self.flat_dim = enc_out.view(1, -1).shape[1]
            self.enc_out_shape = enc_out.shape[1:]
        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, latent_dim),
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, self.flat_dim),
            nn.ReLU()
        )
        self.decoder_cnn = nn.Sequential(
            nn.Unflatten(1, (16, self.enc_out_shape[1], self.enc_out_shape[2])),
            nn.ConvTranspose2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        z = self.encoder_cnn(x)
        z = self.encoder_fc(z)
        out = self.decoder_fc(z)
        out = self.decoder_cnn(out)
        out = out[..., :self.target_shape[1], :self.target_shape[2]]
        return out
import torch
import torch.nn as nn
from src.config.config import IMG_SIZE

class DenoiseAutoencoder(nn.Module):
    def __init__(self, latent_dim=128, input_shape=(3, IMG_SIZE, IMG_SIZE)):
        super().__init__()
        self.target_shape = input_shape
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            enc_out = self.encoder_cnn(dummy)
            self.flat_dim = enc_out.view(1, -1).shape[1]
            self.enc_out_shape = enc_out.shape[1:]
        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, latent_dim),
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, self.flat_dim),
            nn.ReLU()
        )
        self.decoder_cnn = nn.Sequential(
            nn.Unflatten(1, (16, self.enc_out_shape[1], self.enc_out_shape[2])),
            nn.ConvTranspose2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        z = self.encoder_cnn(x)
        z = self.encoder_fc(z)
        out = self.decoder_fc(z)
        out = self.decoder_cnn(out)
        out = out[..., :self.target_shape[1], :self.target_shape[2]]
        return out
