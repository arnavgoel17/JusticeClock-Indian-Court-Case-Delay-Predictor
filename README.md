# JusticeClock — Indian Court Case Delay Predictor

**How long will a case take?** JusticeClock uses survival analysis to explore
historical case-duration patterns in India's lower courts. The current demo is
for Rajasthan and uses generated synthetic records; it is not an analysis of
real court cases.

**Live demo:**

## What it does

- Cleans case records and retains undecided cases as right-censored observations.
- Compares survival models using a chronological train/test split.
- Presents historical duration patterns, district comparisons, model context,
  and ethics notes in a multi-page Streamlit app.

JusticeClock is a research and demonstration project, not legal advice or a
tool for predicting an individual case's outcome. Synthetic data is artificial
and must not be presented as real-world evidence.

## Results

**Synthetic demo only.** `reports/metrics.json` sets
`synthetic_demo_data` to `true`; these numbers verify the pipeline and are not
empirical results about courts.

| Evaluation item | Value |
|---|---:|
| Synthetic records | 20,000 |
| Chronological training rows | 13,443 (2010–2011) |
| Held-out test rows | 6,557 (2012) |
| Selected model | Random Survival Forest |
| Held-out Harrell's C-index | 0.5027 |
| Held-out Uno's C-index | 0.5027 |
| Held-out integrated Brier score | 0.1861 |
| Calibration mean absolute gap | 0.0196 |

The model was selected using inner-validation Harrell's C-index. See
[`reports/metrics.json`](reports/metrics.json) for the full metrics and
calibration results.

## Run locally

Use Python 3.11 to match the pinned dependencies. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src

python scripts/make_sample_data.py
python scripts/build_dataset.py --sample
python scripts/train.py --sample
python scripts/export_app_data.py --sample
streamlit run app/Home.py
```

Run the focused tests with:

```bash
PYTHONPATH=src pytest
```

The app and its predictor need generated app data, model artifacts, and the
SHAP reports. The commands above create these locally. Raw source data is not
needed for the synthetic demo.

To process real data, first inspect the downloaded CSV headers and state
lookup. Set the source-column mappings, `TARGET_STATE_CODE`, and
`SOURCE_DATE_FORMAT` in [`src/justiceclock/config.py`](src/justiceclock/config.py).
The loader intentionally refuses to guess these values.

## Deploy to Streamlit Community Cloud

### Prepare the repository

1. Push the complete app source, `.streamlit` configuration, and the root
   [`requirements.txt`](requirements.txt) to the GitHub branch you plan to
   deploy. The manifest already includes `joblib==1.4.2`, which is imported by
   the app. Community Cloud accepts a dependency file in the repository root
   or beside the app entrypoint; keep one authoritative dependency file so a
   second file cannot override it.
2. Generate and provide the runtime assets described in
   [Run locally](#run-locally). `data/app/` and `models/` are ignored by Git,
   so they will not be present in a fresh Cloud checkout unless you deliberately
   make them available. Include the generated SHAP reports needed by the app.
   Do not commit raw source data.
3. Check artifact sizes before choosing how to provide them. Community Cloud
   checks out the GitHub repository; it does not remove GitHub's file limits.
   GitHub blocks regular Git files larger than 100 MiB and recommends keeping
   repositories below 1 GB. The current
   `models/best_survival_model.joblib` is 2,090,608,418 bytes, so it cannot be
   pushed as a normal Git file. Git LFS may work for eligible plan limits, but
   this artifact is above the documented 2 GB per-file limit for GitHub Free
   and Pro. Reduce the model artifact or use an artifact host and update the
   app to retrieve it securely before deploying. See GitHub's documentation
   on [large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
   and [Git LFS limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage).

### Create the Cloud app

1. Sign in at [share.streamlit.io](https://share.streamlit.io) and choose
   **Create app** → **Yup, I have an app**.
2. Select the GitHub repository and branch containing the app.
3. Set **Main file path** to `app/Home.py`.
4. In **Advanced settings**, choose Python 3.11 to match the pinned project
   dependencies. Add secrets only if a future version of the app needs them.
5. Choose **Deploy** and watch the build logs until the app starts.
6. Open the app URL and verify the overview and each page. If a dependency
   error appears, confirm that the selected branch/commit contains the root
   `requirements.txt` with `joblib==1.4.2`, then reboot or redeploy the app so
   Community Cloud rebuilds its environment.

Community Cloud currently defaults to Python 3.12; select the project version
in **Advanced settings**. Its deployment docs explain
[dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies),
[file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization),
and [creating an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Repository overview

```text
app/                  Streamlit pages and shared UI
src/justiceclock/     Data loading, cleaning, features, modeling, evaluation
scripts/              Sample generation and pipeline entry points
notebooks/            Analysis and model exploration
tests/                Focused pipeline tests
data/                 Raw, processed, sample, and app-ready data
models/               Trained model artifacts
reports/              Metrics and explainability outputs
requirements.txt      Pinned Python dependencies
```

## Data, licensing, and limitations

The planned real-data source is
[Development Data Lab Judicial Data](https://devdatalab.org/judicial-data),
based on anonymized e-Courts lower-court records and distributed under
**CC BY-NC-SA 4.0** for non-commercial use. Review its terms and attribution
requirements before using or redistributing data or data-derived artifacts.
Raw source files are excluded from Git.

The project's code license has not been selected; see [`LICENSE`](LICENSE).
Historical court records can reflect systemic and recording biases, and model
outputs may not generalize to other periods or courts. Never use JusticeClock
to advise litigants or predict the outcome of an individual case.
