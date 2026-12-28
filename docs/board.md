# Arduino UNO Q development checks

Use the board's Linux processor and an authorized USB ADB connection. Review
`tools/board.sh --help` first. Set `ADB` to the host executable if it is
outside the default Android SDK path. Select the device with `ADB_SERIAL`
when more than one is connected. Keep the identifier out of source control.

After [preparing the models](quantization.md), use a fresh suffix for each run.

```sh
./tools/board.sh --formats q4cal --first-cases 1 --suffix smoke01
```

The runner checks board identity, available storage and runtime hashes. It
stages one model at a time, pulls records under `runs/` and verifies their
digests before cleanup. Keep USB connected until the transfer finishes.

If interrupted, recover the matching suffix first. Targeted recovery leaves
staged weights in place. Inspect the recovered files before using full recovery,
which also cleans up verified staged model files.

```sh
./tools/board.sh --recover-id smoke01
./tools/board.sh --recover
```

A single request checks that inference works. Inspect the actual response and
schema. Empty predictions supply no accuracy evidence. For a paired development
comparison, run `./tools/board.sh --formats "f16 q4cal q4 q8" --suffix dev01`
on the same board with identical cases and settings. Report failed and
incomplete runs. Keep all calls simulated.
