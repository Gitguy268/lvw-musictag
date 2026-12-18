# Contributing

Thanks for helping with lvw-musictag.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Wrong results

Open an issue with the song's tempo, key or mood as you hear it and what the model said. Link the song if it is freely licensed; don't attach music you don't have the rights to share.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Get the data and train with the stages in `run.sh` (see "Training" in the README).
3. If you change `features.py`, change `js/musictag.ts` the same way and run `python scripts/js_fixture.py` then `node js/parity.test.mjs <model.onnx>`. `export.py` fails if a format disagrees with PyTorch.
4. Don't tune on the GiantSteps or MTG-Jamendo test sets, and don't change the gate measures to make a number go up.
5. Open a pull request with the template filled in.
