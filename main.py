import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    parser = argparse.ArgumentParser(description="Churn Modelling - ML Pipeline")

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument("--prepare", action="store_true", help="Prepare the data")

    group.add_argument("--train", action="store_true", help="Train the model")

    group.add_argument("--evaluate", action="store_true", help="Evaluate the model")

    args = parser.parse_args()

    if args.prepare:

        X_train, X_test, y_train, y_test = prepare_data()

        print(f"Data prepared. Train: {X_train.shape}, " f"Test: {X_test.shape}")

    elif args.train:

        X_train, X_test, y_train, y_test = prepare_data()

        model, run_id = train_model(X_train, y_train)

        save_model(model)

        evaluate_model(model, X_test, y_test, run_id=run_id)

        print("Model trained and saved.")

    elif args.evaluate:

        X_train, X_test, y_train, y_test = prepare_data()

        model = load_model()

        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
