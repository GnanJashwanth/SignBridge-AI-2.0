# SignBridge AI 2.0

SignBridge AI 2.0 is a learning project for recognizing sign-language hand
gestures from a webcam and converting them into text.

## Planned technology

- Python, OpenCV, and MediaPipe for video and hand-landmark processing
- A CNN + LSTM model for gesture recognition
- FastAPI for a Python backend
- React for a web frontend

These are project goals, not features that have been implemented yet.

## Project status

Day 1 is project setup only. No dataset has been collected or added, no model
has been built or trained, and no backend or frontend has been implemented.
Dependencies have not been installed.

## Folder guide

| Folder | Purpose |
| --- | --- |
| `dataset/` | Future location for collected or approved training and test data. |
| `notebooks/` | Experiments, data exploration, and model-development notebooks. |
| `models/` | Saved model definitions and trained model files. |
| `backend/` | Future FastAPI application and Python server code. |
| `frontend/` | Future React user interface. |
| `tests/` | Automated tests for project code. |

## Files

- `requirements.txt` is reserved for Python dependencies. Packages will be
  selected and pinned after compatibility is checked; nothing is installed yet.
- `.gitignore` excludes local environments, caches, data, and generated model
  files from Git.

## Next steps

Build the project one phase at a time. Before using any dataset, check its
license and suitability for the intended sign language and gestures.
