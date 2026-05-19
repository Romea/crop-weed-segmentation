import segmentation_models_pytorch as smp


def get_model(cfg):
    model_name = cfg.model.name.lower()
    encoder_name = cfg.model.encoder
    encoder_weights = cfg.model.encoder_weights
    in_channels = cfg.model.in_channels
    num_classes = cfg.model.num_classes

    if model_name == "deeplabv3plus":
        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif model_name == "upernet":
        model = smp.UPerNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif model_name == "segformer":
        model = smp.Segformer(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            img_size=cfg.model.img_size,  # img_size passed to timm 'create_model' function
        )
    elif model_name == "dpt":
        model = smp.DPT(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            img_size=cfg.model.img_size  # img_size passed to timm 'create_model' function
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model
