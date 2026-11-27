
import segmentation_models_pytorch as smp


def build_model():

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    return model
