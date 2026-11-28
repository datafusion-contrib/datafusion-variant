# Contributing

Contributions are welcome, including compatibility fixes, regression tests,
benchmarks, documentation, and integration examples.

Use a current stable Rust toolchain with `rustfmt` and `clippy`.

Run the development checks from the repository root:

```sh
cargo test
cargo fmt --all -- --check
cargo clippy -- -D warnings
```

`cargo test` also checks the Rust example in [Getting started](getting-started.md)
and the SQL results in the README and in the pages under `docs/`.

Regenerate the SQL reference after changing function documentation.
`cargo test` checks its examples, and CI fails if the committed file is stale:

```sh
cargo run --bin generate_function_docs
```

For Spark compatibility changes, reference the upstream behavior and add
regression coverage in the [SQL tests][sql-tests].

The [issue tracker][issue-tracker]
contains individual tasks and discussions. Overall direction is tracked
in [#69][roadmap].

## Documentation

This site is built with [Sphinx] from the pages under `docs/`. To build it
locally, run:

```sh
pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs target/docs
```

Or, if you have [uv] installed, build without setting up a Python environment:

```sh
uvx --with-requirements docs/requirements.txt --from sphinx sphinx-build -W --keep-going -b html docs target/docs
```

Then open `target/docs/index.html`. CI runs the same build, and warnings such as
broken links between pages fail it.

## Releases

Versions follow the scheme described in [Versioning][versioning]: the
major version matches the DataFusion major version, and minor and patch versions
are independent.

To release a new version, for example `56.1.0`:

1. Update the version. Open a pull request that changes `version` in the root
   `Cargo.toml` and updates `Cargo.lock` (run `cargo check`), then merge it.
   See [#214][version-pr] for an example.

2. Publish to [crates.io]. From a clean checkout of the merged commit on `main`,
   run:

   ```sh
   cargo publish -p datafusion-variant
   ```

   This requires a crates.io token (`cargo login`) for an owner of the
   [`datafusion-variant`][crate] crate. Add `--dry-run` to check the package
   without uploading it.

3. Tag the release. Tag the published commit with the version number and push
   the tag to this repository:

   ```sh
   git tag 56.1.0
   git push git@github.com:datafusion-contrib/datafusion-variant.git 56.1.0
   ```

## Benchmarks

See [Benchmarks](benchmarks.md) for the function benchmarks and JSONBench.

[sql-tests]: https://github.com/datafusion-contrib/datafusion-variant/blob/main/tests/test_files
[issue-tracker]: https://github.com/datafusion-contrib/datafusion-variant/issues
[roadmap]: https://github.com/datafusion-contrib/datafusion-variant/issues/69
[Sphinx]: https://www.sphinx-doc.org/
[uv]: https://docs.astral.sh/uv/
[versioning]: https://github.com/datafusion-contrib/datafusion-variant#versioning
[version-pr]: https://github.com/datafusion-contrib/datafusion-variant/pull/214
[crates.io]: https://crates.io/
[crate]: https://crates.io/crates/datafusion-variant
