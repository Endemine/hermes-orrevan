# Orrevan for Hermes Agent

Use [Orrevan](https://orrevan.com) models in [Hermes Agent](https://github.com/NousResearch/hermes-agent): uncensored and abliterated open-weight models behind an OpenAI-compatible API, billed per token from prepaid credit.

## Setup

1. Create an account and an API key at <https://orrevan.com/developers>. Keys start with `orv_`. You can set a daily limit on each key.
2. Install the plugin, then run `hermes model`, pick **Orrevan** and paste the key.

Or start directly:

```bash
export ORREVAN_API_KEY="orv_..."
hermes --provider orrevan --model orrevan/deepseek-v4.1-flash-unc
```

## What it does

- Reads the current model list, context windows and reasoning levels from `GET https://orrevan.com/api/v1/models`. A built-in list is used when that is not reachable.
- Lowers a reasoning level the model does not have to the next one it has.
- Uses `orrevan/glm53-flash-unc`, a cheaper model, for side tasks such as summaries. Change it in the Hermes settings for auxiliary models.

Prices are at <https://orrevan.com/docs>.

## Good to know

- Uncensored models refuse less, also when they use tools. Keep the approval prompts of Hermes on.
- Not every model is equally unfiltered. When a model's provider blocks a request or a model is busy, Orrevan may answer with another of its models. The `model` field of the answer names the one that was used and billed.

## Disclosure

- Hermes sends your prompts, chat history, images, tool definitions and tool results with your `ORREVAN_API_KEY` to `https://orrevan.com/api/v1`, or to `ORREVAN_BASE_URL` if you set it. Orrevan passes them to the model provider that runs the chosen model. See the [privacy policy](https://orrevan.com/privacy).
- The plugin itself makes one kind of request, `GET /models`, without the key. With a custom base URL, the standard lookup of Hermes is used, which sends the key.
- It registers one model provider. It has no tools, hooks, commands, background tasks, telemetry or dependencies, reads and writes no files, and does not update itself.

## Tests

In a Hermes environment: `python -m unittest discover -s tests -v`

MIT License
