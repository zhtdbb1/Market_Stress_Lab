"""CPU conditional variational autoencoder for 63-session joint paths."""
from pathlib import Path
import numpy as np

HORIZON = 63
REGIMES = ("normal", "high_volatility", "selloff")
ASSETS = ("NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
          "Telcm", "Utils", "Shops", "Hlth", "Money", "Other")
DIM = HORIZON * len(ASSETS)
DECODER_SD = 0.40
LATENT_DIM = 24
BETA = 1.0


def generate(weights, regime, count, rng):
    """Decode independent standard-normal latent draws and observation noise."""
    condition = np.repeat(np.eye(len(REGIMES))[regime:regime+1], count, axis=0)
    latent = rng.standard_normal((count, LATENT_DIM))
    hidden = np.tanh(np.column_stack((latent, condition)) @ weights["decoder"]
                     + weights["decoder_bias"])
    standardized = hidden @ weights["output"] + weights["output_bias"]
    standardized += DECODER_SD * rng.standard_normal(standardized.shape)
    log_returns = standardized * weights["scale"] + weights["mean"]
    return log_returns.reshape(count, HORIZON, len(ASSETS))


def objective(weights, x, condition, noise, gradients=False):
    """Evaluate the Gaussian reconstruction and KL losses and their gradients."""
    encoder_input = np.column_stack((x, condition))
    hidden = np.tanh(encoder_input @ weights["encoder"] + weights["encoder_bias"])
    mu = hidden @ weights["mu"] + weights["mu_bias"]
    log_variance = hidden @ weights["lv"] + weights["lv_bias"]
    sd = np.exp(0.5 * log_variance)
    latent_input = np.column_stack((mu + sd * noise, condition))
    decoder_hidden = np.tanh(latent_input @ weights["decoder"] + weights["decoder_bias"])
    reconstruction = decoder_hidden @ weights["output"] + weights["output_bias"]
    residual = reconstruction - x
    variance = sd**2
    loss = (np.mean(np.sum(residual**2, axis=1)) / (2 * DECODER_SD**2)
            + 0.5 * BETA * np.mean(np.sum(mu**2 + variance - log_variance - 1, axis=1))) / DIM
    if not gradients:
        return float(loss)
    out = residual / (len(x) * DIM * DECODER_SD**2)
    decoder_grad = (out @ weights["output"].T) * (1 - decoder_hidden**2)
    latent_grad = (decoder_grad @ weights["decoder"].T)[:, :LATENT_DIM]
    mu_grad = latent_grad + BETA * mu / (len(x) * DIM)
    lv_grad = 0.5 * (latent_grad * sd * noise + BETA * (variance - 1) / (len(x) * DIM))
    encoder_grad = (mu_grad @ weights["mu"].T + lv_grad @ weights["lv"].T) * (1 - hidden**2)
    return float(loss), {
        "output": decoder_hidden.T @ out, "output_bias": out.sum(axis=0),
        "decoder": latent_input.T @ decoder_grad, "decoder_bias": decoder_grad.sum(axis=0),
        "mu": hidden.T @ mu_grad, "mu_bias": mu_grad.sum(axis=0),
        "lv": hidden.T @ lv_grad, "lv_bias": lv_grad.sum(axis=0),
        "encoder": encoder_input.T @ encoder_grad, "encoder_bias": encoder_grad.sum(axis=0),
    }


def fit(train, labels, validation, validation_labels, seed=420, epochs=65):
    """Train with Adam and return the checkpoint with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    data = train.reshape(-1, DIM)
    # A shared sector scale preserves pooling across the 63 relative sessions.
    mean = np.tile(train.mean(axis=(0, 1)), HORIZON)
    scale = np.tile(train.std(axis=(0, 1)), HORIZON)
    x = (data - mean) / scale
    valid = (validation.reshape(-1, DIM) - mean) / scale
    c, cv = np.eye(3)[labels], np.eye(3)[validation_labels]
    valid_noise = rng.standard_normal((len(valid), LATENT_DIM))
    shapes = {"encoder": (DIM+3, 96), "mu": (96, LATENT_DIM),
              "lv": (96, LATENT_DIM), "decoder": (LATENT_DIM+3, 96),
              "output": (96, DIM)}
    weights = {}
    for name, (fan_in, fan_out) in shapes.items():
        weights[name] = rng.normal(0, np.sqrt(2/(fan_in+fan_out)), (fan_in, fan_out))
        weights[name+"_bias"] = np.zeros(fan_out)
    first = {key: np.zeros_like(value) for key, value in weights.items()}
    second = {key: np.zeros_like(value) for key, value in weights.items()}
    best, best_loss, best_epoch, step = None, np.inf, 0, 0
    history = []
    for epoch in range(1, epochs+1):
        permutation = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            idx = permutation[start:start+64]
            _, grads = objective(weights, x[idx], c[idx],
                                 rng.standard_normal((len(idx), LATENT_DIM)), True)
            step += 1
            for key, grad in grads.items():
                first[key] = .9*first[key]+.1*grad
                second[key] = .999*second[key]+.001*grad**2
                weights[key] -= .001 * (first[key]/(1-.9**step)) / (
                    np.sqrt(second[key]/(1-.999**step)) + 1e-8)
        val_loss = objective(weights, valid, cv, valid_noise)
        history.append({"epoch": epoch, "validation_negative_elbo": val_loss})
        if val_loss < best_loss:
            best = {key: value.copy() for key, value in weights.items()}
            best_loss, best_epoch = val_loss, epoch
        if epoch - best_epoch >= 12:
            break
    return {**best, "mean": mean, "scale": scale}, history, best_epoch


def load_artifacts(root):
    """Load immutable NumPy artifacts with pickle deserialization disabled."""
    with np.load(Path(root) / "cvae.npz", allow_pickle=False) as model:
        weights = dict(model)
    with np.load(Path(root) / "training_paths.npz", allow_pickle=False) as paths:
        return weights, paths["paths"], paths["labels"]
