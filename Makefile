.PHONY: install lint type test test-fast run-api docker-build ab clean

install:
	pip install -e ".[dev,torch]"

lint:
	ruff check src tests scripts

type:
	mypy src

test:
	pytest

test-fast:
	pytest -m "not slow"

run-api:
	uvicorn recsys.api.app:create_app --factory --reload --port 8000

docker-build:
	docker build -t recsys-online-eval .

ab:
	docker compose --profile sim run --rm simulate

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build src/*.egg-info

# AWS free-tier guard: this project never leaves an instance running unattended.
# Deploy targets are manual and documented in README "Deployment design".
aws-hint:
	@echo "EC2 t3.micro (750h/mo free tier): stop the instance after the demo session."
	@echo "S3 (5GB standard), ECR (500GB-month), CloudWatch Logs (5GB/mo ingest) stay inside free tier at this scale."
