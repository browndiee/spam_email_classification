# SMS Spam Classifier

An end-to-end text classification project by [Trần Khánh Duyên](https://github.com/browndiee). The project trains two scikit-learn models, evaluates them on held-out SMS messages, and serves the selected model through FastAPI with a browser demo.

## Results

After normalization and deduplication, 5,135 of 5,574 source messages remained. The split contains 3,081 training, 1,027 validation, and 1,027 test messages. Spam is the positive class.

| Model | Spam precision | Spam recall | Spam F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Most-frequent-class baseline | 0.0% | 0.0% | 0.0% | 12.1% |
| **TF-IDF + logistic regression** | **95.6%** | **87.9%** | **91.6%** | **96.7%** |

| Actual label | Predicted ham | Predicted spam |
| --- | ---: | ---: |
| Ham | 898 | 5 |
| Spam | 15 | 109 |

The held-out test set contains 124 spam messages. The model caught 109 and flagged 5 legitimate messages as spam. Full counts, dataset fingerprint and exact scores are in [metrics.json](metrics.json).

## Run the demo

Use Python 3.11 or later and run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-access-log
```

On macOS or Linux, use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Then open the [browser demo](http://127.0.0.1:8000/) or use the [interactive API docs](http://127.0.0.1:8000/docs). The demo includes a legitimate sample and a spam sample. Both are synthetic.

Training retrieves the UCI archive and saves a local model under `.artifacts/`. If you already downloaded the dataset, run `python train.py --data path/to/SMSSpamCollection` in the virtual environment. The API loads the trusted model produced by that training command on startup.

`POST /predict` accepts a JSON body with a `text` field and returns a `ham` or `spam` label, the model's spam score, and the decision threshold. `GET /health` checks readiness and `GET /metrics` returns the evaluation for the loaded model. Treat the spam score as a model output, with calibration and evaluation on current SMS traffic left for future work.

### Tests and Docker

Run the tests in the same virtual environment.

```text
python -m pip install pytest httpx
python -m pytest -q
```

Docker builds the model inside the image. With Docker running, use `docker build -t sms-spam-classifier .` followed by `docker run --rm -p 127.0.0.1:8000:8000 sms-spam-classifier`.

## Evaluation design

1. Normalize case and whitespace and replace URLs, email addresses and digit sequences with tokens. Remove duplicates by normalized text and drop groups with conflicting labels before splitting.
2. Make stratified train, validation and test splits with seed 42. Fit the TF-IDF vocabulary and logistic regression on the training set. The baseline predicts the majority class.
3. Pick the threshold that maximizes spam F1 on validation data, preferring higher precision when F1 is tied. Apply that threshold to the held-out test set.

The corpus is older and primarily English. Evaluation on recent or Vietnamese messages is a separate task. Closely related campaign variants may still appear across splits after exact normalized deduplication. Training text and learned model files stay outside the committed project files.

## Data attribution

Tiago Almeida and José Hidalgo (2011), *SMS Spam Collection*, UCI Machine Learning Repository, DOI `10.24432/C5CC84`. The dataset page reports a CC BY 4.0 license. [Dataset and license](https://doi.org/10.24432/C5CC84)
