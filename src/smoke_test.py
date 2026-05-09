from transformers import AutoConfig


MODEL_ID = "A2H0H0R1/resnet-50-plant-disease"


def main() -> None:
    config = AutoConfig.from_pretrained(MODEL_ID)
    print(f"Model: {MODEL_ID}")
    print(f"Architecture: {config.model_type}")
    print(f"Labels: {config.num_labels}")
    assert config.num_labels == 38
    print("Smoke test passed.")


if __name__ == "__main__":
    main()

