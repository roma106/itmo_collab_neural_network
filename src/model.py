import torch
import torch.nn as nn

from activations import HardwareNoiseLayer, get_activation


class PhotonicMLP(nn.Module):
    def __init__(
        self,
        activation_name: str = "perovskite",
        hidden_dim: int = 128,
        use_hardware_noise: bool = False,
        laser_noise_std: float = 0.01,
        loss_db: float = 0.0,
        quant_bits: int | None = None,
        T0: float = 0.15,
        delta_T: float = 0.75,
        P_sat: float = 4.2,
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.act1 = get_activation(activation_name, T0=T0, delta_T=delta_T, P_sat=P_sat)
        self.noise1 = (
            HardwareNoiseLayer(laser_noise_std=laser_noise_std, loss_db=loss_db, quant_bits=quant_bits)
            if use_hardware_noise
            else nn.Identity()
        )
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = get_activation(activation_name, T0=T0, delta_T=delta_T, P_sat=P_sat)
        self.noise2 = (
            HardwareNoiseLayer(laser_noise_std=laser_noise_std, loss_db=loss_db, quant_bits=quant_bits)
            if use_hardware_noise
            else nn.Identity()
        )
        self.fc3 = nn.Linear(hidden_dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.noise1(self.act1(self.fc1(x)))
        x = self.noise2(self.act2(self.fc2(x)))
        return self.fc3(x)