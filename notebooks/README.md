# TorchCAM Notebooks

See the [notebook list](https://docs.fgfm.dev/torch-cam/getting-started/notebooks/) for what each notebook covers. The documentation shows them with their results.

To edit a notebook, commit it without outputs. `prek install` sets up a commit hook that removes them. The docs CI job runs every notebook and fails if a cell raises an error.

To run them all while building the docs locally:

```shell
make install-docs
EXECUTE_NOTEBOOKS=true make build-docs
```
