# Tests

- [Unit Tests](#unit-tests)
- [Integration Tests](#integration-tests)
    - [Helpers](#helpers)
- [Code Coverage](#code-coverage)
- [Running Tests](#running-tests)
    - [Using the Script](#using-the-script)
    - [Using Cargo](#using-cargo)

## Unit Tests

Unit tests reside within the `src` folder and should focus exclusively on isolated components that
do not require a window context.

## Integration Tests

Integration tests are located in the `tests` directory and focus on components that require
creating a window, such as the rendering backends.

Normal `cargo test` execution runs tests in worker threads, which causes failures because window
creation must occur on the main thread. HephGL uses `nextest` and `libtest-mimic` to execute each
test on the main thread of its own isolated process.

### Helpers

- `utils/`: Contains core testing macros and environment setups shared across all integration tests.
- `renderer/`: Provides backend-agnostic versioned renderer test suites. All tests in a versioned test suite can be configured via test flags:
    - `skip_test_*`: Skips the test.
    - `todo_test_*`: Marks the test as todo. This flag is used when a feature is not yet implemented by the renderer. These tests are expected to fail with `todo!()`.
    - `unimplemented_test_*`: Marks the test as unimplemented. This flag is used when a feature is not supported by the renderer. These tests are expected to fail with `unimplemented!()`.

## Code Coverage

HephGL uses `llvm-cov` for generating code coverage reports.

## Running Tests

Tests can be run using either the `scripts/run_tests.py` script or `cargo` directly. Integration
tests always run on all supported versions of a backend.

### Using the Script

Run all tests:
```bash
python scripts/run_tests.py
```

Run only the unit tests:
```bash
python scripts/run_tests.py --unit
```

Run only the tests of the selected backends:
```bash
python scripts/run_tests.py --vulkan
```

Run only the selected tests:
```bash
python scripts/run_tests.py --test <test_name> <another_test_name> ...
```

Run the code coverage:
```bash
python scripts/run_tests.py --cov
```

Flags can be combined, for example, to run the selected tests only on the selected backends:
```bash
python scripts/run_tests.py --vulkan --test <test_name> <another_test_name> ...
```

Use `--help` to see all available options.

### Using Cargo

Run all tests:
```bash
cargo nextest run --all-features
```

Run only the unit tests:
```bash
cargo test --all-features
```

Run only the tests of the selected backends:
```bash
cargo nextest run --all-features --test vulkan
```

Run only the selected tests:
```bash
cargo nextest run --all-features -E "test(/\b(<test_name>|<another_test_name>)$/)"
```

Run the code coverage:
```bash
cargo llvm-cov nextest --all-features
```
