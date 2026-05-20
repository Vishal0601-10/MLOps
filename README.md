# AutoVision

AutoVision is an end-to-end MLOps project that ingests datasets, preprocesses them by task type, trains candidate models, and promotes the best run to production artifacts.  
It includes a FastAPI inference service, a Streamlit dashboard for operations, and a CI/CD path with Jenkins + Docker.  
The repository now supports image, tabular, NLP, object detection, and segmentation preprocessing workflows with deploy targets for Render and HuggingFace Spaces.

## Architecture

```text
                 +----------------------+
                 |  Streamlit Dashboard |
                 +----------+-----------+
                            |
                            v
 +----------------+   +-----+------+   +-------------------+
 | Dataset Upload |-->| Preprocessor |->| Train Pipeline    |
 +----------------+   +------------+   | (retry/replan)    |
                                        +---------+---------+
                                                  |
                                                  v
                                         +--------+---------+
                                         | ExperimentTracker |
                                         +--------+---------+
                                                  |
                                                  v
                                         +--------+--------+
                                         | Model Registry  |
                                         +--------+--------+
                                                  |
                             +--------------------+--------------------+
                             v                                         v
                     +-------+--------+                        +-------+-------+
                     | FastAPI Inference|                      | Deploy Targets |
                     +------------------+                      | Render / HF    |
                                                               +---------------+
```

## Quick Start

```bash
git clone <repo-url>
cd autovision-agent
docker compose up -d
```

Open:
- Dashboard: `http://localhost:8501`
- API: `http://localhost:8000`
- Jenkins: `http://localhost:8080`

## Environment Variables

| Variable | Purpose | Example |
|---|---|---|
| `OLLAMA_URL` | LLM endpoint used by replanner/selector | `http://localhost:11434` |
| `API_BASE_URL` | Dashboard API URL | `http://localhost:8000` |
| `HF_TOKEN` | HuggingFace token for Spaces deployment | `hf_xxx` |
| `RENDER_API_KEY` | Render deploy API key | `rnd_xxx` |
| `SECRET_KEY` | App secret placeholder | `change_me` |

## CI/CD Flow

1. Jenkins polls SCM every 5 minutes.
2. It checks out code, runs lint/type checks and tests.
3. It builds API and dashboard Docker images in parallel.
4. On `main`, it pushes images and calls `deploy_ci.py` for Render deployment.
5. Build cleanup runs in post steps.

## Add a New Model Architecture

1. Add the backbone mapping in `trainers/image_trainer.py` under `MODEL_REGISTRY`.
2. Ensure the model key is normalized and reachable through config.
3. Validate input shape compatibility and run a training smoke test.

## Add a New Task Type

1. Add detection logic in `task_router.py`.
2. Implement preprocessing branch in `dataset_preprocessor.py`.
3. Implement trainer and wire it in `auto_train_pipeline.py`.
4. Add tests under `tests/` for preprocessing + trainer + API behavior.
