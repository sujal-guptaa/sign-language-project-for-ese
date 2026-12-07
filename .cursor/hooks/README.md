# Cursor hooks (Sign Platform)

Project hooks shared with the repo. Config: `../hooks.json`. Scripts: this directory.

Nothing is registered yet — `hooks` in `hooks.json` is empty on purpose until a real gate or audit is needed.

## Layout

```
.cursor/
  hooks.json           # version 1; map event → command / prompt hooks
  hooks/
    README.md          # this file
    examples/          # example-ready scripts (not wired until copied + registered)
```

## Add a hook

1. Prefer **project** hooks here (not `~/.cursor/`) so they travel with Sign Platform.
2. Pick the narrowest event (`beforeShellExecution`, `afterFileEdit`, `beforeSubmitPrompt`, …).
3. Add a script under `.cursor/hooks/` (shebang + executable), or a `type: "prompt"` entry.
4. Register it in `.cursor/hooks.json` with a path relative to the **project root**, e.g. `.cursor/hooks/my-hook.sh`.
5. Start with no matcher (or a very simple one); tighten after it loads and fires.
6. Return only JSON fields that event supports; use `failClosed: true` only when failure must block.

Minimal registration example (do not enable speculative hooks):

```json
{
  "version": 1,
  "hooks": {
    "beforeShellExecution": [
      {
        "command": ".cursor/hooks/my-hook.sh"
      }
    ]
  }
}
```

See `examples/` for a stdin/stdout stub you can copy. Verify helpers (`jq`, `python3`, …) exist before depending on them.

## Rules vs hooks

- **Rule** (`.cursor/rules/*.mdc`): guidance the model reads.
- **Hook**: runs on events — observe, ask, deny, rewrite, or inject context.
