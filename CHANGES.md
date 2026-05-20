# CHANGES

## Files Modified and Fixes

- `app.py`: moved model loading to startup lifespan; `/datasets` now returns a list; `/predict_image` rejects non-image uploads with `422`.
- `paths.py`: added `atomic_write_json()` and shared path-safe helpers.
- `dataset_preprocessor.py`: expanded all task branches, stricter validations, quarantine behaviors, richer `PreprocessingReport`.
- `auto_train_pipeline.py`: retry loop rewritten per config slot/attempt; robust promotion to `registry/production/<task_type>/`; atomic production manifest updates.
- `trainers/image_trainer.py`: normalized model lookup with fallback, config-driven input shape, proper multiclass/binary head/loss, run-scoped progress path, class names artifact writing.
- `trainers/tabular_trainer.py`: full RF classifier/regressor flow, categorical encoding, numeric scaling, run artifact saves.
- `trainers/nlp_trainer.py`: HuggingFace Trainer implementation for `distilbert-base-uncased` with lazy import safety and run artifact saves.
- `dataset_uploader.py`: atomic manifest writes.
- `model_registry.py`: atomic manifest and metadata writes.
- `dataset_analyzer.py`: removed silent exception handling and added safe empty-dataset guards.
- `training_progress.py`: removed deprecated tracker usage path; run-scoped callback behavior.
- `dashboard.py`: deploy tab upgraded with HuggingFace/Render/Local Docker/Jenkins tabs and deployment history.
- `check_status.py`, `main.py`, `train_pipeline.py`: fixed broken scripts and routed to supported pipeline entrypoint.

## New Files and Purpose

- `models.py`: shared exceptions/types (`PreprocessingError`, `TrainingFailure`).
- `trainers/__init__.py`: package marker.
- `Dockerfile.api`, `Dockerfile.dashboard`, `Dockerfile.ollama`: container images for API, dashboard, and local LLM.
- `docker-compose.yml`: multi-service orchestration (ollama, api, dashboard, jenkins).
- `requirements.api.txt`, `requirements.dashboard.txt`: split runtime dependencies.
- `.dockerignore`, `.env.example`: container build hygiene and env template.
- `Jenkinsfile`: CI/CD pipeline (lint, test, build, integration, push, deploy).
- `deploy_ci.py`: Render/HuggingFace deployment utility for CI.
- `scripts/setup_jenkins.sh`, `scripts/start_dev.sh`: local Jenkins and development startup helpers.
- `tests/`: initial automated test suite for paths, preprocessor, tracker, watchdog, API, and replanner.
- `README.md`: project overview, architecture, quick start, env table, CI/CD summary.

## Known Remaining Limitations

- Full detection trainer is still minimal and should be expanded beyond placeholder mAP reporting.
- Some integration tests depend on local GPU/TF/Torch availability and may be environment-sensitive.
- Dashboard/API tabular/NLP inference serving paths are still lighter than image inference path.

## Run Locally (3 commands)

```bash
cp .env.example .env
docker compose up -d
pytest tests/ -v
```

## Jenkins Setup

Use:

```bash
bash scripts/setup_jenkins.sh
```

Then add required credentials in Jenkins and create a pipeline job pointing to `Jenkinsfile`.

## Free Tier Limits

- **Render free**: ~750 hours/month, service spins down after inactivity.
- **HuggingFace Spaces free**: CPU tier with resource limits; suitable for lightweight/demo inference.
