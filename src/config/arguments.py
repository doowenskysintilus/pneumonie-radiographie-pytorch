import argparse

def get_args():
    parser = argparse.ArgumentParser(description='ml-project - Pneumonia Detection')

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/raw', help='Path to raw data directory')
    parser.add_argument('--processed_dir', type=str, default='data/processed', help='Path to processed data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training and evaluation')
    parser.add_argument('--img_size', type=int, default=150, help='Image size (height and width)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Model arguments
    parser.add_argument('--model', type=str, default='autoencoder', choices=['autoencoder', 'denoise_autoencoder', 'gan', 'vae', 'cnn'], help='Model type to use')
    parser.add_argument('--latent_dim', type=int, default=64, help='Latent dimension size for autoencoder/gan')
    parser.add_argument('--noise_dim', type=int, default=100, help='Noise dimension for GAN')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of DataLoader workers')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cpu, cuda, or auto)')

    # GAN-specific arguments
    parser.add_argument('--gan_lr', type=float, default=1e-4, help='Learning rate for GAN')
    parser.add_argument('--gan_epochs', type=int, default=10, help='Number of epochs for GAN')

    # Logging and saving
    parser.add_argument('--save_dir', type=str, default='models', help='Directory to save models')
    parser.add_argument('--log_interval', type=int, default=1, help='Interval (epochs) for logging')
    parser.add_argument('--save_interval', type=int, default=1, help='Interval (epochs) for saving models')
    parser.add_argument('--load_model', type=str, default=None, help='Path to a model to load')

    # Evaluation
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')
    parser.add_argument('--metrics', type=str, nargs='+', default=['mse', 'accuracy', 'confusion_matrix'], help='Metrics to compute')

    args = parser.parse_args()
    return args
import argparse

def get_args():
    parser = argparse.ArgumentParser(description='ml-project - Pneumonia Detection')

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/raw', help='Path to raw data directory')
    parser.add_argument('--processed_dir', type=str, default='data/processed', help='Path to processed data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training and evaluation')
    parser.add_argument('--img_size', type=int, default=150, help='Image size (height and width)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Model arguments
    parser.add_argument('--model', type=str, default='autoencoder', choices=['autoencoder', 'denoise_autoencoder', 'gan', 'vae', 'cnn'], help='Model type to use')
    parser.add_argument('--latent_dim', type=int, default=64, help='Latent dimension size for autoencoder/gan')
    parser.add_argument('--noise_dim', type=int, default=100, help='Noise dimension for GAN')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of DataLoader workers')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cpu, cuda, or auto)')

    # GAN-specific arguments
    parser.add_argument('--gan_lr', type=float, default=1e-4, help='Learning rate for GAN')
    parser.add_argument('--gan_epochs', type=int, default=10, help='Number of epochs for GAN')

    # Logging and saving
    parser.add_argument('--save_dir', type=str, default='models', help='Directory to save models')
    parser.add_argument('--log_interval', type=int, default=1, help='Interval (epochs) for logging')
    parser.add_argument('--save_interval', type=int, default=1, help='Interval (epochs) for saving models')
    parser.add_argument('--load_model', type=str, default=None, help='Path to a model to load')

    # Evaluation
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')
    parser.add_argument('--metrics', type=str, nargs='+', default=['mse', 'accuracy', 'confusion_matrix'], help='Metrics to compute')

    args = parser.parse_args()
    return args
