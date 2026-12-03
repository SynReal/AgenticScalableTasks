# Agentic Scalable Tasks

**Interactive project website:** source is in [`site/`](site/). A repository administrator must enable GitHub Pages with GitHub Actions in Settings before the public experience URL can go live.

A local chat workspace for creating and executing RoboCasa manipulation tasks. Describe a kitchen task, inspect the generated scene, and decide whether to save it. Run a saved task with the Codex execution agent and inspect its native result, recording and request count in the conversation.

This repository contains the Add Task feature: the planner, RoboCasa constructors, MuJoCo execution and replay checks, and a local web interface. You do not need a SynReal account, database or running service. The two external inputs are the upstream simulation assets and a model provider you configure yourself.

## Install on Linux or Windows with WSL2

Use a Linux filesystem (e.g. `~/projects`, including in WSL2), Node.js **22.16 or later** (Node 24 recommended), Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Ubuntu needs EGL/OpenGL, libGL, ffmpeg and a C/C++ toolchain. Install suitable graphics drivers for your hardware. Allow tens of GB for the asset download and additional disk for every retained scene and recording.

```bash
# Ubuntu / WSL Ubuntu, if not already installed
sudo apt-get update
sudo apt-get install -y git build-essential libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 ffmpeg

git clone https://github.com/SynReal/AgenticScalableTasks.git
cd AgenticScalableTasks
npm ci
bash scripts/setup_robocasa_collection.sh
PY=.synreal/runtime/.venv-openpi/bin/python
"$PY" -m robocasa.scripts.setup_macros
"$PY" -m robocasa.scripts.download_kitchen_assets --type all
npm run catalog
install -m 600 .env.example .env
```

Edit **`.env`** locally. Set `AGENT_API_KEY` and `AGENT_MODEL` to a model available to your account. The provider must support the **Responses API**, strict JSON-schema output for generation, function tools for execution, and the requested reasoning effort. `AGENT_API_BASE_URL` defaults to the public OpenAI API. `GENERATION_MODEL` can select a different generation model. The example uses the reference models (gpt-6.2-sol for generation and gpt-6.2-astra for execution); use IDs granted by your provider.

The app has two agent harnesses. The task-generation harness interprets chat requests through the configured Responses API and builds native RoboCasa scenes. The task-execution harness starts the pinned local **Codex CLI 0.148.0** as the execution agent; Codex uses the configured execution model and native simulation tools to plan and validate robot actions. A Codex subscription/login, Pi policy weights and a separate platform deployment are not required. Restart after editing `.env`.

```bash
npm start
```

Open **http://127.0.0.1:8087** on that computer. Keep the terminal open. The server listens only on loopback and accepts one native job at a time. If you already installed the pinned RoboCasa and RoboSuite revisions and assets, set `AST_PYTHON` in `.env` to that environment's absolute Python executable and run `npm run catalog`. Rebuild the catalog after changing assets. If using a different data disk, set `AST_DATA` to a private writable local directory.

## Try the whole workflow

1. Click **New conversation**. Try “Create two tasks in which the robot opens the fridge.” When a goal is ambiguous, the planner can ask a follow-up. After creation, ask what objects the scene actually contains.
2. Click **Preview scene** for a rotatable 3D view of the generated **initial** state. Each draft also shows the native instruction, layout, style, seed and object evidence. A preview is not a successful rollout.
3. **Save** keeps the task in the library; **Save & run** saves it and enqueues a real rollout. Group controls save or run a batch (1–100 drafts/request). A failed member or rollout is reported; completed drafts remain available. Deleting a conversation removes its unsaved drafts; saved tasks and their results remain in **Saved tasks**.
4. The execution card shows the run status, elapsed time, request count, control steps, and an MP4 when produced. A successful single-robot run requires an actual Codex tool decision, the native goal, and successful physics replay. Generating a goal does not guarantee a policy can solve it. Batch runs are sequential and results belong to each scene.

To exercise the constructor without contacting a model, send the exact command below in chat (including the leading slash). The task class, layout and style must exist in the local catalog.

```text
/create PickPlaceCounterToSink layout=1 style=1 count=2
```

## Runtime and data

- **Generation**: the installed task and scene registries are read locally. The original construction planner can choose an installed native class or a supported, validated task program with explicit object, fixture, robot and ordered-goal requirements. The constructor saves the original state, model, resolved dependencies, object evidence and a GLB. The agent cannot invent missing assets or arbitrary new physics.
- **Execution**: a saved package is checked against its local manifest, restored and verified before model-driven control. The robot agent can query the scene and rehearse/revise actions. The default model request cap is 64 per rollout. The mobile PandaOmron is the supported default. The included two-robot controller supports the ordered fridge/apple-to-sink program defined in `scripts/robocasa/program_execution/run.py`; other team goals can be authored but do not automatically acquire an executor.
- **Storage**: `.data/workspace.sqlite` holds sessions, messages, saved state and jobs; `.data/packages/<id>/` holds each native package, and `.data/runs/<id>/` holds run receipts, traces, recordings and any generated trajectory files. Keep the whole data directory together for backup. Restarting marks an interrupted active job as failed rather than silently repeating billable work; queued jobs can continue. A local package assumes the same pinned native installation. This is a single-user local tool, not a shared Internet service.
- **Model privacy**: the configured provider receives prompts, planning observations and, when used, robot camera views. Credentials and generated data are excluded from Git. Neither downloaded RoboCasa assets nor generated asset bundles are distributed by this repository. Check upstream terms before redistributing scenes or videos.
- **Reproducibility**: [RoboCasa](https://github.com/robocasa/robocasa) `b4684e6`, [RoboSuite](https://github.com/ARISE-Initiative/robosuite) `5ce6643`, MuJoCo 3.3.1, and Codex CLI 0.148.0. Models, GPU/driver, selected assets and random seeds affect results; a model with a different ID may behave differently.

## Verification

```bash
npm test                                      # storage lifecycle and planner boundaries
"$PY" tests/codex_protocol.py                  # real Codex process, loopback fixture, no model billing
"$PY" tests/native_http_smoke.py               # real two-scene HTTP / GLB / deletion / restore test
AST_LIVE_GENERATE=1 "$PY" tests/native_http_smoke.py # same batch through the real chat planner
AST_LIVE_EXECUTE=1 "$PY" tests/native_http_smoke.py  # additionally run a saved task with your model key
```

The live test uses real inference and requires a successful native replay and video. It can fail (and consume requests) on a particular seed. Check the receipt and log under the local data directory for ordinary UI runs. For setup errors, check the catalog log, confirm the full asset download and verify that Python can import RoboCasa, MuJoCo and trimesh. For model errors, verify model access, balance, endpoint and `chmod 600 .env`. Use the native Linux Codex binary installed by `npm ci` inside Linux/WSL, not a Windows executable or a shell wrapper.

Project code is licensed under [Apache-2.0](LICENSE). Dependency and upstream asset licenses remain separate.
