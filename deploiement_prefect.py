"""Étape 5 : planification des flows (une fois par jour). Sert de worker."""
from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(name="all-daily", cron="0 8 * * *"),
        train_flow.to_deployment(name="train-daily", cron="0 9 * * *"),
        evaluate_flow.to_deployment(name="evaluate-manual"),
    )
