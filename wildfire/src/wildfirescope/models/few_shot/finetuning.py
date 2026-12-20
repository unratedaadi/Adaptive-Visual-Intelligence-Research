"""Helpers for parameter-efficient target-event fine-tuning."""


def freeze_encoder(model, encoder_attribute="encoder"):
    encoder = getattr(model, encoder_attribute)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return model
