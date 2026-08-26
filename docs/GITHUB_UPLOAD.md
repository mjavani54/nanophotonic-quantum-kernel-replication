# Upload this repository using the GitHub website

## Before uploading

Replace these placeholders:

- `OWNER/REPOSITORY` in `README.md` and `CITATION.cff`
- corresponding-author email in `README.md` and the manuscript
- funding and acknowledgments in the manuscript

Do not upload generated `outputs/` directories through the GitHub website. The raw
datasets are large and are already excluded by `.gitignore`.

## Create the repository

1. Sign in to GitHub and select **New repository**.
2. Use a concise repository name, such as
   `nanophotonic-quantum-kernel-replication`.
3. Suggested description:

   > Independent replication and classical-equivalence analysis of quantum kernels for nanophotonic spectral-state decoding.

4. Choose **Public** when you are ready to make the research visible.
5. Do not initialize the repository with another README, license, or `.gitignore`;
   this package already contains them.
6. Create the repository.

## Upload the files

1. On the empty repository page, choose **uploading an existing file**.
2. Open the extracted repository package on your computer.
3. Drag the contents of the repository folder into the GitHub upload area. Upload
   the contents, not the outer ZIP file.
4. Confirm that hidden files and folders are included, especially `.github`,
   `.gitignore`, and `.gitattributes`.
5. Use this commit message:

   `Initial reproducibility release for nanophotonic quantum-kernel study`

6. Select **Commit directly to the main branch** and commit.

The GitHub Actions workflow should start automatically. Open the **Actions** tab
and confirm that tests pass for Python 3.10 and 3.12.

## Create the first release

1. Select **Releases**, then **Draft a new release**.
2. Create tag `v0.6.0`.
3. Release title: `v0.6.0 - Independent replication release`.
4. Paste the contents of `RELEASE_NOTES_v0.6.0.md` into the description.
5. Attach the original repository ZIP if desired.
6. Publish the release.

## Archive with Zenodo

After the GitHub repository is public:

1. Sign in to Zenodo using GitHub.
2. Enable the repository under Zenodo's GitHub settings.
3. Create or republish the GitHub release.
4. Zenodo will archive it and assign a DOI.
5. Add the DOI to `CITATION.cff`, `README.md`, and the manuscript.

## Public-release caution

The repository contains the submission manuscript. Confirm the target journal's
preprint and repository policy before making it public. If you prefer to keep the
manuscript private during review, remove only the `.docx` file from `paper/`; retain
the figures, code, configurations, and result tables.
