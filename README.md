# Self-Regulating ML Inference Service

A containerized machine-learning service that does more than serve predictions —
it **monitors its own performance, evaluates its own reliability, and regulates
its own behavior** when it detects that it may be wrong.

This project is an engineering exploration of a question from my research on
self-regulating cognitive architectures: *what would it take for a system to
maintain its own operational coherence?* Here, that idea is applied concretely
to a deployed ML model.

## What it does

The service classifies the sentiment of input text (positive / negative), but
its focus is the **infrastructure around the model**, not the model itself:

- **Serving** — the trained model is exposed through a FastAPI REST API.
- **Self-monitoring** — the service tracks its own request count, prediction
  distribution, and response latency in real time.
- **Self-regulation** — on each prediction it inspects its own *confidence*. If
  confidence falls below a threshold, it returns an `"uncertain"` response
  instead of a confident guess, protecting against low-quality predictions.
- **Self-assessment** — a `/health` endpoint reports whether the service judges
  itself healthy or *degraded* (e.g. consistently low confidence → flags itself
  as needing retraining).

## Architecture

The system is organized as a feedback loop: **observe → evaluate → respond.**

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Liveness check |
| `/predict` | POST | Classify text; regulates response based on confidence |
| `/metrics` | GET | Reports the service's self-tracked activity |
| `/health` | GET | The service's self-assessment of its own reliability |

The trained model is decoupled from serving: training happens once (offline) and
produces a saved model artifact, which the API loads at startup. The model is a
**swappable component** — it can be replaced with a more capable model without
changing the surrounding self-regulation infrastructure.

## Tech stack

- **Python**, **FastAPI** (API), **scikit-learn** (model), **Docker** (containerization)

## Running it

```bash
# Build the image
docker build -t ml-service .

# Run the container
docker run -d -p 8000:8000 --name ml-app ml-service
```

Then open **http://127.0.0.1:8000/docs** for the interactive API.

Example — a confident prediction vs. a regulated (uncertain) one:

```json
POST /predict   { "text": "i love this" }
→ { "sentiment": "positive", "confidence": 0.74 }

POST /predict   { "text": "the delivery was yesterday afternoon" }
→ { "sentiment": "uncertain", "confidence": 0.58,
    "note": "Below confidence threshold - flagged for review" }
```

## Design notes & limitations

The classifier is deliberately small (trained on a minimal dataset), because the
purpose of this project is the **self-regulating system**, not state-of-the-art
accuracy. This is intentional: the model's limited generalization is precisely
what the confidence-based regulation layer is designed to detect and handle
gracefully — a system that recognizes the edges of its own competence.

## Background

This project operationalizes ideas from my independent research paper,
*Self-Regulating Cognitive Architecture (SRCA)*, which argues that a key property
of robust systems is the ability to monitor and regulate their own internal
states. [(https://philpapers.org/rec/ASGSCA)]

---
**Author:** Danial Asgari · [GitHub](https://github.com/daniasg) · [Website](https://danialasgari.com)
