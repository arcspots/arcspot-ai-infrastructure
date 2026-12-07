# Language conventions

Use English for new comments, docstrings, operational messages, metric descriptions, alert annotations and technical documentation. Keep explanations concrete and preserve the distinction between measured results and hypotheses.

## Compatibility

Treat API field names, error codes, environment variables, CLI flags, metric names and labels, report keys and persisted values as compatibility contracts. Do not rename them during an editorial pass.

Some legacy application exceptions and log messages are still in Portuguese. The December 6, 2026 editorial update intentionally preserves these runtime strings, including exact-match checks in application code and tests. Changing them requires a separate compatibility review. Existing report files and captured responses remain original evidence and must not be translated in place.

## Test and experiment inputs

Prompts, Unicode fixtures and exact error-message expectations may intentionally contain other languages. Translate test descriptions and assertion diagnostics, but preserve the input or expected output when it is the subject of the test. A probe asking the model to respond in Portuguese is an input choice, not an untranslated CLI message.

## Verification

For editorial updates, inspect the diff for accidental changes to identifiers, calculations, control flow or experimental parameters. Run the existing relevant tests. If human-readable CLI diagnostics change, update their exact text expectations while retaining the assertions. Record the environment and any existing failures or hangs rather than claiming a fully passing suite.
