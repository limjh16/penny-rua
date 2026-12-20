# Astra continuous forward demo

Run on the Mac:

```sh
python3 ~/jetson-nav/astra_forward.py --live
```

The launcher reads its private credentials from
`~/.config/penny-astra/credentials.json` (`api_key` and `base_url`).
If that file is absent, it uses `OPENAI_API_KEY` and `OPENAI_BASE_URL`.
The dedicated credentials take precedence over unrelated shell configuration.

SSH connects as `bb@192.168.55.2`. Enter the board password if prompted.
On the Jetson, the same script uses the local motion runner automatically.
Without `--live`, the script asks Astra for its action and prints it without moving.

Ctrl-C ends the run through the existing cancellation path.

The browser at `http://192.168.55.2:8080` is the RUA agent demo. Enter a mission
and press **Start agent** to launch the same Astra CLI and continuous forward
executor. **Stop** ends the whole mission, including while waiting or while the
model is selecting an action. The agent's real selected policy, live camera,
local obstacle feedback and timestamped execution events appear on the page.
The latest run's logs remain after it ends. Technical controls are in the
collapsed operator console. CLI-started runs also appear in the mission feed.
The panel shows the selected model policy and the execution output. Existing completed SSH runs cannot be backfilled.

Demo: start in a clear lane, observe forward pushes, stand in front and
observe a stop, move away and observe resumption. This uses no odometry,
arrival detection, turning, or displacement estimate.

The existing arm startup/pose requirements and motor protections still apply.
The model call does not change them.

API settings: [GPT-6.3 Astra](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra.md),
[Responses function calling](https://developers.openai.com/api/docs/guides/function-calling).
