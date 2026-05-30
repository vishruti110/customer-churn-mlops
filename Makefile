# Convenience commands so the whole pipeline is reproducible with one word.
# Run `make all` to go from nothing -> trained model + evaluation report.

.PHONY: install data train evaluate api test all clean

install:        ## Install all Python dependencies
	pip install -r requirements.txt

data:           ## Generate the synthetic churn dataset -> data/churn.csv
	python -m data.generate_data

train:          ## Train + tune models, save best to models/
	python -m src.train

evaluate:       ## Evaluate the saved model, write plots to reports/
	python -m src.evaluate

api:            ## Launch the FastAPI prediction server on :8000
	uvicorn api.app:app --reload

test:           ## Run the unit test suite
	pytest -q

all: data train evaluate   ## End-to-end: data -> model -> report

clean:          ## Remove generated artifacts
	rm -f data/*.csv models/*.joblib models/*.json reports/*.png
