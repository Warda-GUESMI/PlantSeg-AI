import segmentation_models_pytorch as smp


def build_model(encoder_weights=None):
    """Build a U-Net with a ResNet-18 encoder.

    encoder_weights: None for random initialisation, or "imagenet" to start
    from ImageNet-pretrained encoder weights.
    """

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None
    )

    return model
