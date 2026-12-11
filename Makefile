VENV = venv/bin
MLFLOW_PORT = 5000

.PHONY: mlflow mlflow-stop train

mlflow:
	nohup $(VENV)/mlflow server \
		--backend-store-uri sqlite:///mlflow.db \
		--host 0.0.0.0 --port $(MLFLOW_PORT) > mlflow.log 2>&1 &
	@sleep 5
	@curl -s http://127.0.0.1:$(MLFLOW_PORT)/health && echo " -> MLflow sur http://127.0.0.1:$(MLFLOW_PORT)"

mlflow-stop:
	-pkill -f "[m]lflow server"

train:
	$(VENV)/python pipeline_prefect.py --flow train
