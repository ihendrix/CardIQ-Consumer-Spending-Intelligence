# CardIQ: Streamlit Cloud + Hugging Face Spaces deployment

## 1. Public Streamlit

- Existing deployment failed **during dependency installation**; it did not reach your application code. Logs showed pandas 2.2.3 downloaded as a source archive.
- In Streamlit Community Cloud, delete **only the failed deployment**, then create a new public app connected to `ihendrix/CardIQ-Consumer-Spending-Intelligence`, branch `main`, entrypoint `app.py`.
- Under **Advanced settings**, choose **Python 3.13** before deploying. This matches the environment used to save the model artifacts.
- Verify the logs show successful installation, then open the public URL in a private browser window. If installation fails, capture the **first package/build error**, not only the generic final line.
- Do not install `tabpfn` in deployment requirements unless runtime inference specifically needs it: the project can show a saved evaluated score without forcing each visitor to install heavyweight foundation-model dependencies.

## 2. Verify TabPFN honestly

- In GitHub Codespaces, run `python check_cardiq.py` to see which artifacts are already present.
- In `results/model_scores.csv`, an actual TabPFN row needs `status=evaluated` and nonempty `val_mae`, `test_mae`, `test_rmse`, `test_r2`. A mention of TabPFN or a `NOT EVALUATED` status is **not** enough.
- If not evaluated, from Codespaces install `python -m pip install -r requirements_optional.txt`, then run `python train_models.py --fast --tabpfn`. This script **re-runs and overwrites** the five existing model artifacts and scores, so first save/commit your current project state. The TabPFN run may need weight downloads, network access, and additional CPU/RAM. Check the final output carefully.
- Commit updated `results/model_scores.csv` and any required artifacts. The foundation model currently uses just 1,000 training rows, so comparisons have unequal training budgets.
- If TabPFN installation fails, disclose it and keep the status incomplete rather than inventing an outcome.

## 3. Weights & Biases

- Screenshot evidence already shows eight successful CardIQ-Final runs.
- Create `results/wandb_project_url.txt` containing only your public project address, such as a URL you copy from your own W&B browser (not an API key). Commit that file.
- Updated `app.py` will link the tracking project on the tuning page and conclusion page, and avoids an incorrect blanket statement that W&B isn't configured.

## 4. Hugging Face Spaces (separate public app)

- Go to https://huggingface.co/new-space, create a **Public** Space, choose **Docker** SDK and Streamlit template if offered. Hugging Face recommends Docker for Streamlit Spaces; use port **8501**.
- Copy the application project into the Space root: `app.py`, `requirements.txt`, `models/`, `results/`, `data/processed/` and `Dockerfile` from this kit. Do **not** upload ZIPs as the only files.
- The Space root must have `README.md` with YAML front matter. Use `HF_SPACE_README.md` from this kit **renamed to `README.md` inside the Hugging Face Space**, not in the original GitHub repository.
- Use **Files → Add file / Upload files** in the Space repo; maintain relative folder paths. Large files may be subject to browser upload/storage limits; if so use Git/LFS or Hugging Face's approved upload workflow rather than corrupting or dropping model artifacts.
- The Dockerfile pins Python 3.13 and starts `streamlit run app.py` on port 8501. On the Space page open **Build logs** to diagnose installs, then verify every app page and predictor. Hugging Face and Streamlit Community Cloud deployments are separate and do not automatically sync.
- Share both the `.streamlit.app` URL and the `huggingface.co/spaces/<account>/<space>` URL only after opening them in an incognito browser session.

## 5. Minimum release test

1. Confirm app loads and executive KPIs display.
2. Open all eight navigation pages without exceptions.
3. Run the five-model predictor; check numerical, nonnegative forecast outputs.
4. Open model benchmark and confirm five actual scores and foundation-model status.
5. Open explainability and tuning pages; verify W&B project link.
6. Test churn predictor on Page 07.
7. Check public anonymous access and package logs on both hosts.

Never post passwords or W&B API keys in the GitHub or Hugging Face repo.
