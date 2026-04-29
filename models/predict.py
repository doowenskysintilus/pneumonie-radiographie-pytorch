# Prédiction (exemple)
import torch
def predict(model, data):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        data = data.to(device)
        outputs = model(data)
    return outputs.cpu()
# Prédiction (exemple)
import torch
def predict(model, data):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        data = data.to(device)
        outputs = model(data)
    return outputs.cpu()
