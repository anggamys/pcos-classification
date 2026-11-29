from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional
from torch.utils.data import DataLoader


class GradCAM:
    """Heatmap Grad-CAM kustom untuk interpretasi keputusan model.

    Args:
        model (torch.nn.Module): Model yang divisualisasi.
        target_layer (torch.nn.Module): Lapisan konvolusi target heatmap.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self, module: torch.nn.Module, input: tuple, output: torch.Tensor
    ) -> None:
        """Simpan aktivasi lapisan target saat forward pass."""
        self.activations = output.detach()

    def _backward_hook(
        self, _module: torch.nn.Module, _grad_input: Any, grad_output: Any
    ) -> None:
        """Simpan gradien lapisan target saat backward pass."""
        self.gradients = grad_output[0].detach()

    def generate(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> np.ndarray:
        """Hasilkan heatmap Grad-CAM ternormalisasi [0, 1].

        Args:
            input_tensor (torch.Tensor): Batch satu citra (1, C, H, W).
            target_class (int atau None): Kelas target; kelas prediksi bila None.
                Pada model biner satu-logit, prediksi Normal dijelaskan lewat
                ``-logit`` karena hanya ada satu keluaran positif (PCOS).

        Returns:
            numpy.ndarray: Heatmap 2D seukuran citra masukan.

        Raises:
            ValueError: Jika masukan bukan tepat satu citra, atau
                target_class di luar rentang keluaran model (model biner
                satu-logit: hanya 0 yang valid).
        """
        if input_tensor.dim() != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                "Grad-CAM butuh tepat satu citra (1, C, H, W); "
                f"diterima bentuk {tuple(input_tensor.shape)}"
            )

        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            if output.shape[1] == 1:
                # Model biner satu-logit: logit positif menjelaskan PCOS dan
                # logit negatif menjelaskan Normal. Menargetkan logit positif
                # untuk prediksi Normal menghasilkan gradien negatif yang
                # dipotong ReLU, sehingga heatmap menjadi kosong.
                score = output[0, 0]
                predicted_positive = torch.sigmoid(score).item() > 0.5
                target_score = score if predicted_positive else -score
            else:
                target_score = output[0, output.argmax(dim=1).item()]
        else:
            if not 0 <= target_class < output.shape[1]:
                raise ValueError(
                    f"target_class={target_class} di luar rentang keluaran model "
                    f"(model menghasilkan {output.shape[1]} nilai; model biner "
                    "satu-logit hanya valid untuk 0)"
                )

            target_score = output[0, target_class]

        self.model.zero_grad()
        target_score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Grad-CAM hooks did not capture gradients and activations"
            )

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = functional.relu(cam)

        cam = functional.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.squeeze().cpu().numpy()

    def visualize(
        self,
        input_tensor: torch.Tensor,
        image: Image.Image | np.ndarray,
        target_class: int | None = None,
        save_path: str | None = None,
    ) -> None:
        """Tampilkan panel asli, heatmap, dan overlay Grad-CAM.

        Args:
            input_tensor (torch.Tensor): Batch satu citra untuk model.
            image (PIL.Image atau numpy.ndarray): Citra untuk panel asli.
            target_class (int atau None): Kelas target heatmap.
            save_path (str atau None): Path PNG tujuan; tampilkan bila None.
        """
        cam = self.generate(input_tensor, target_class)

        if isinstance(image, Image.Image):
            image = np.array(image)

        _, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(cam, cmap="jet")
        axes[1].set_title("Grad-CAM")
        axes[1].axis("off")

        axes[2].imshow(image)
        axes[2].imshow(cam, cmap="jet", alpha=0.5)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        plt.show()


def get_gradcam_target_layer(model: torch.nn.Module) -> torch.nn.Module | None:
    """Cari lapisan konvolusi terakhir backbone untuk Grad-CAM.

    Args:
        model (torch.nn.Module): Model klasifikasi (DenseNet-121 + Attention).

    Returns:
        torch.nn.Module atau None: Lapisan target; None bila tak ditemukan.
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, torch.nn.Module):
        return None

    features = getattr(backbone, "features", None)
    if not isinstance(features, torch.nn.Module):
        return None

    denseblock4 = getattr(features, "denseblock4", None)
    if isinstance(denseblock4, torch.nn.Module):
        return denseblock4

    norm5 = getattr(features, "norm5", None)
    if isinstance(norm5, torch.nn.Module):
        return norm5

    return None


def visualize_gradcam(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_samples: int = 5,
    save_dir: str = "checkpoints",
) -> None:
    """Hasilkan figure Grad-CAM beberapa sampel test ke direktori run.

    Args:
        model (torch.nn.Module): Model terlatih.
        dataloader (DataLoader): DataLoader test.
        device (torch.device): CPU atau CUDA.
        num_samples (int): Jumlah sampel divisualisasi.
        save_dir (str): Direktori keluaran figure.
    """
    model.eval()
    target_layer = get_gradcam_target_layer(model)

    if target_layer is None:
        print("Could not find target layer for Grad-CAM")
        return

    gradcam = GradCAM(model, target_layer)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    _, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    count = 0
    for images, labels in dataloader:
        for sample_index in range(min(images.size(0), num_samples - count)):
            img_tensor = images[sample_index : sample_index + 1].to(device)
            label = labels[sample_index].item()

            with torch.no_grad():
                output = model(img_tensor)
                prediction = (torch.sigmoid(output) > 0.5).long().item()

            cam = gradcam.generate(img_tensor)

            img_display = images[sample_index].cpu() * std + mean
            img_display = img_display.permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)

            axes[count, 0].imshow(img_display)
            axes[count, 0].set_title(f"Original\nTrue: {'PCOS' if label else 'Normal'}")
            axes[count, 0].axis("off")

            axes[count, 1].imshow(cam, cmap="jet")
            axes[count, 1].set_title(
                f"Grad-CAM\nPred: {'PCOS' if prediction else 'Normal'}"
            )

            axes[count, 1].axis("off")

            axes[count, 2].imshow(img_display)
            axes[count, 2].imshow(cam, cmap="jet", alpha=0.5)
            axes[count, 2].set_title("Overlay")
            axes[count, 2].axis("off")

            count += 1
            if count >= num_samples:
                break

        if count >= num_samples:
            break

    if count == 0:
        plt.close()
        raise RuntimeError(
            "Dataloader kosong: tidak ada sampel untuk divisualisasi; "
            "figure tidak disimpan."
        )

    plt.tight_layout()
    plt.savefig(f"{save_dir}/gradcam_visualization.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Grad-CAM saved to {save_dir}/gradcam_visualization.png")
