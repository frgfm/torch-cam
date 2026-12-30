# TorchCAM Notebooks

See the [notebook list](https://docs.fgfm.dev/torch-cam/getting-started/notebooks/) for what each notebook covers. The documentation shows them with their results.

Notebooks are committed with the results of a full run on a Colab CPU runtime. After editing one, run it from top to bottom in a fresh Colab runtime and commit the results. Clear the output of the install cell first.

The docs CI job also runs every notebook and fails if a cell raises an error. It does not update the committed results.

To run them all while building the docs locally:

```shell
make install-docs
EXECUTE_NOTEBOOKS=true make build-docs
```
