# Data directory

Place the downloaded Zenodo Navier-Stokes files in `data/raw/`.

Before changing the loader, record:

- exact filenames and archive version;
- file type (`.pt`, `.h5`, or another format);
- input and target tensor keys;
- tensor shapes and dtypes;
- whether samples are already split into train and test files.

The project loader assumes forcing and vorticity tensors can be represented as
`[samples, 1, height, width]`. Training uses deterministic `[::2, ::2]`
subsampling from 128x128 to 64x64. Split indices and training-only normaliser
statistics belong in `data/processed/` and must not be committed.
