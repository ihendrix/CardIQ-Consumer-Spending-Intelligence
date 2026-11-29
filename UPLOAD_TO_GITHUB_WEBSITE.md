# Upload CardIQ using GitHub website only

1. Download and unzip `CardIQ_GitHub_Web_Upload.zip`.
2. In your GitHub repository select **Add file > Upload files**.
3. Drag the **contents** of this folder (including `app.py`, folders `models`, `results`, `data`) into the upload area, **not the ZIP file**.
4. Review the file paths and commit. If the browser does not preserve folder hierarchy, use GitHub's web editor to create paths or upload files folder by folder.
5. Deploy at https://share.streamlit.io/ with `app.py` as the entry point.

## Compression changes
- Full model training and three-source union data have been preserved as `.csv.gz` (pandas loads these directly).
- The large Random Forest model has been recompressed with joblib; it can still be loaded with normal `joblib.load`.
- Every individual file is under GitHub's browser 25 MiB limit.
- Documentation retains the original CSV filenames as references to the original local project.

## Incomplete rubric items
TabPFN evaluation, authenticated W&B, and production deployment must still be completed and verified.
