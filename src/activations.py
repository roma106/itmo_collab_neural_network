import torch
import torch.nn as nn


class PerovskiteActivationFunction(torch.autograd.Function):
    """Аналитическая модель нелинейного отклика перовскита:
    P_out = P_in * (T0 + delta_T * P_in / (P_in + P_sat))
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, T0: torch.Tensor, delta_T: torch.Tensor, P_sat: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, T0, delta_T, P_sat)
        x_pos = torch.clamp(x, min=0.0)
        eps = 1e-7
        transmittance = T0 + delta_T * (x_pos / (x_pos + P_sat + eps))
        return x_pos * transmittance

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, T0, delta_T, P_sat = ctx.saved_tensors
        x_pos = torch.clamp(x, min=0.0)
        eps = 1e-7
        denom = (x_pos + P_sat + eps) ** 2
        deriv = T0 + delta_T * (x_pos * (2.0 * P_sat + x_pos) / denom)
        deriv = torch.where(x > 0.0, deriv, torch.zeros_like(deriv))
        return grad_output * deriv, None, None, None


class PerovskiteActivation(nn.Module):
    def __init__(self, T0: float = 0.15, delta_T: float = 0.75, P_sat: float = 4.2) -> None:
        super().__init__()
        self.register_buffer("T0", torch.tensor(T0, dtype=torch.float32))
        self.register_buffer("delta_T", torch.tensor(delta_T, dtype=torch.float32))
        self.register_buffer("P_sat", torch.tensor(P_sat, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return PerovskiteActivationFunction.apply(x, self.T0, self.delta_T, self.P_sat)


class HardwareNoiseLayer(nn.Module):
    """Эмуляция шума лазера, потерь волновода и квантования (STE)."""

    def __init__(self, laser_noise_std: float = 0.01, loss_db: float = 0.0, quant_bits: int | None = None) -> None:
        super().__init__()
        self.laser_noise_std = laser_noise_std
        self.loss_factor = 10.0 ** (-loss_db / 10.0)
        self.quant_bits = quant_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.loss_factor

        if self.training and self.laser_noise_std > 0.0:
            noise = torch.randn_like(x) * self.laser_noise_std
            x = x * (1.0 + noise)

        if self.quant_bits is not None:
            levels = (2 ** self.quant_bits) - 1
            x_max = torch.max(torch.abs(x)).clamp(min=1e-7)
            x_norm = torch.clamp(x / x_max, -1.0, 1.0)
            x_q = torch.round(x_norm * levels) / levels
            # Straight-Through Estimator для сохранения градиента
            x = ((x_q - x_norm).detach() + x_norm) * x_max

        return x


def get_activation(
    name: str,
    T0: float = 0.15,
    delta_T: float = 0.75,
    P_sat: float = 4.2,
) -> nn.Module:
    name_l = name.lower()
    if name_l == "relu":
        return nn.ReLU()
    if name_l == "tanh":
        return nn.Tanh()
    if name_l == "elu":
        return nn.ELU()
    if name_l == "perovskite":
        return PerovskiteActivation(T0=T0, delta_T=delta_T, P_sat=P_sat)
    raise ValueError(f"Unknown activation: {name}")