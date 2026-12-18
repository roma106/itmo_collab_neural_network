from pathlib import Path

<<<<<<< HEAD
import matplotlib.pyplot as plt
import torch

from dataset import load_mnist
from fit_activation import fit_perovskite_curve
from model import PhotonicMLP
from train import ExperimentResult, run_experiment, set_seed


def save_plots(results: list[ExperimentResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # График 1: Сходимость точности на валидации
    for res in results:
        epochs = list(range(1, len(res.val_acc_history) + 1))
        axes[0].plot(epochs, res.val_acc_history, marker="o", label=res.name)
    axes[0].set_title("Сходимость (Validation Accuracy)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Точность (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # График 2: Сравнение FP32 vs INT8 на тесте
    names = [r.name for r in results]
    x = range(len(names))
    w = 0.35
    axes[1].bar([i - w / 2 for i in x], [r.test_acc_fp32 for r in results], width=w, label="FP32")
    axes[1].bar([i + w / 2 for i in x], [r.test_acc_int8 for r in results], width=w, label="INT8")
    axes[1].set_title("Тестовая точность: FP32 vs INT8")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("Точность (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    data_dir = root_dir / "data"
    results_dir = root_dir / "results"
    exp_csv = data_dir / "raw" / "perovskite_curve.csv"

    # Если уже есть CSV с установки — подбираем параметры автоматически
    if exp_csv.exists():
        T0, delta_T, P_sat = fit_perovskite_curve(exp_csv)
        print(f"Fitted perovskite params: T0={T0:.4f}, delta_T={delta_T:.4f}, P_sat={P_sat:.4f}")
    else:
        T0, delta_T, P_sat = 0.15, 0.75, 4.2
        print(f"Using default perovskite params: T0={T0}, delta_T={delta_T}, P_sat={P_sat}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = load_mnist(data_dir, batch_size=128, seed=42)

    configs = [
        ("ReLU", dict(activation_name="relu", use_hardware_noise=False)),
        ("Tanh", dict(activation_name="tanh", use_hardware_noise=False)),
        ("ELU", dict(activation_name="elu", use_hardware_noise=False)),
        ("Perovskite", dict(activation_name="perovskite", use_hardware_noise=False, T0=T0, delta_T=delta_T, P_sat=P_sat)),
        (
            "Perovskite+Noise",
            dict(
                activation_name="perovskite",
                use_hardware_noise=True,
                laser_noise_std=0.01,
                quant_bits=8,
                T0=T0,
                delta_T=delta_T,
                P_sat=P_sat,
            ),
        ),
    ]

    results: list[ExperimentResult] = []
    for name, kwargs in configs:
        print(f"\n--- Running: {name} ---")
        set_seed(42)
        model = PhotonicMLP(**kwargs)
        res = run_experiment(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=5,
            lr=1e-3,
        )
        results.append(res)

    print("\n=== Итоговые результаты (MNIST Test) ===")
    print(f"{'Модель':<20} | {'FP32 (%)':>9} | {'INT8 (%)':>9}")
    print("-" * 44)
    for r in results:
        print(f"{r.name:<20} | {r.test_acc_fp32:>9.2f} | {r.test_acc_int8:>9.2f}")

    save_plots(results, results_dir)
    print(f"\nГрафик сохранён в: {results_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
=======
from dataset import load_mnist


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    train_loader, validation_loader, test_loader = load_mnist(data_dir)

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(validation_loader.dataset)}")
    print(f"Test images: {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))

    print(f"Images shape: {list(images.shape)}")
    print(f"Labels shape: {list(labels.shape)}")
    print(f"Pixel range: {images.min().item():.1f} - {images.max().item():.1f}")
    print(f"First label: {labels[0].item()}")


if __name__ == "__main__":
    main()
>>>>>>> 49187a4bb54050d83e320bd7d562e23ee20c573b
