# Unity Editor Scripts — Scene Creation & Validation Pipeline

Editor scripts that bridge RL training (MuJoCo MJX / JAX) and Unity deployment. They create scenes from trained checkpoints, configure the physics controller, and run headless validation tests.

## Scripts

| File | Purpose |
|------|---------|
| `CreateScenesFromMjcf.cs` | MJCF-based scene creation — imports any skeleton from XML |
| `TestAMPMotion.cs` | Headless motion test — records qpos, validates stability |
| `CreateStairsScene.cs` | Headless build of a stairs scene (optional: the same as a plugin import + `ArticharController`): fbx2mj MJCF with the stairs, REF mesh, `ArticharController` with `Assets/ReferenceControl/<clip>.json`, plugin MJCF export; `--clip <date>_<motion>_<rig>` (MM / LL, up / down); rig drawn blue, floor grey (`Assets/ReferenceControl/{rig,floor}.mat`) |
| `ReferenceControlPlayCheck.cs` | Headless play mode of a stairs scene with `diagnosticMode` (qpos per control step to `Exports/`): the Unity check of `docs/unity_mjcf_stairs_pipeline.md` |

## How Scene Creation Works (`CreateScenesFromMjcf.cs`)

Scenes are built dynamically from the **MJCF XML** referenced in each ONNX model's `_metadata.json` sidecar. This supports any humanoid skeleton (MM, LL, CMU, etc.) without requiring a pre-built template scene.

**Flow:**
1. Read `_metadata.json` sidecar → get `mjcf_file` path
2. Create empty scene (must happen BEFORE loading ONNX — see gotchas)
3. Load ONNX asset with `ForceUpdate` reimport
4. `MjImporterWithAssets.ImportFile(mjcf)` → full MuJoCo hierarchy (bodies, joints, actuators, floor)
5. Attach `ArticharController` on the imported root, wire `rootTransform`
6. Configure controller from metadata (ONNX model, action scale, refQPos/refQVel, etc.)
7. Add Main Camera + `BirdEyeCamera`
8. Fix foot/floor collisions, save

The `mjcf_file` field is written by `validation/export_amp_onnx.py` from the training config (Hydra `motion.mjcf_file` or `env.mjcf_file`). Both AMP and DeepMimic models are supported.

### Scene Creation Flow (detail)

```
ONNX model (Assets/onnx/)
    │
    ├── _metadata.json sidecar
    │     Contains: mjcf_file, control_every_n_frames, action_scale, nq/nv/nu,
    │     ref_qpos, ref_qvel, ref_nb_keyframes, observed_bodies_names, task_type
    │
    ▼
CreateScenesFromMjcf.CreateSceneFromMjcf()
    │
    ├── 1. Resolve mjcf_file path (relative to project root)
    ├── 2. Create empty scene (EditorSceneManager.NewScene)
    ├── 3. ImportAsset(onnx, ForceUpdate) + LoadAssetAtPath (AFTER NewScene)
    ├── 4. MjImporterWithAssets.ImportFile(mjcf) → MuJoCo hierarchy
    ├── 5. Find root body (MjBody with MjFreeJoint)
    ├── 6. AddComponent<ArticharController> on MJCF root
    ├── 7. ConfigureController():
    │       - Set m_Model to ONNX, rootTransform to root body
    │       - Set controlEveryNFrames, actionScale, nq/nv/nu
    │       - Set refQPos, refQVel, defaultPose (from metadata JSON)
    │       - Set referenceAnimationNbKeyframes, observedBodiesNames
    │       - Zero all noise parameters
    │       - Enable joystick if task_type="joystick"
    ├── 8. ApplyModifiedProperties() BEFORE any AddComponent calls
    ├── 9. Verify m_Model reference (reflection fallback if needed)
    ├── 10. Add camera, lighting, BirdEyeCamera
    ├── 11. FixFootCollisions (feet+floor → contype=1, others → contype=0)
    └── 12. Save scene
```

## Metadata

### Required fields in `_metadata.json`

The sidecar JSON must have these fields for `CreateScenesFromMjcf.cs` to create a scene:

| Field | Type | Description |
|-------|------|-------------|
| `mjcf_file` | string | Path to MJCF XML relative to project root |
| `control_every_n_frames` | int | Control substeps (DeepMimic=4, AMP=3) |
| `action_scale` | float | Action scaling (DeepMimic=1.0, AMP=0.6) |
| `nq`, `nv`, `nu` | int | Joint position, velocity, actuator dimensions |
| `ref_qpos` | string | Comma-separated initial qpos (nq values) |
| `ref_qvel` | string | Comma-separated initial qvel (nv values) |
| `ref_nb_keyframes` | int | Number of reference animation keyframes |
| `observed_bodies_names` | string[] | 6 body names for observation |
| `experiment` | string | Experiment identifier |

Optional: `training_type`, `task_type`, `environment_name`, `default_pose`.

### Metadata sources (priority order)

1. **`_metadata.json` sidecar** — next to the ONNX file in `Assets/onnx/`. Written by `validation/export_amp_onnx.py` or `run_validation_pipeline.py`. Has everything.
2. **`checkpoints/*_metadata.json`** — in the training log directory (used by "Create Scene from Log..." menu).
3. **`checkpoints/env_config.json`** — older format with action_scale, ctrl_dt, sim_dt.
4. **`.hydra/config.yaml`** — Hydra training config (mjcf_file, action_scale, ctrl_dt, env name).
5. **Hardcoded defaults** — per model type:
   - DeepMimic: `controlEveryNFrames=4`, `actionScale=1.0`
   - AMP: `controlEveryNFrames=3`, `actionScale=0.6`, `nbKeyframes=460`

### How `mjcf_file` gets into metadata

```
Training (Hydra config)
  └─ motion.mjcf_file: path/to/skeleton.xml
       │
       ▼
export_amp_onnx.py (step 1)
  └─ Reads Hydra config → writes mjcf_file to checkpoints/*_metadata.json
       │
       ▼
run_validation_pipeline.py (_build_metadata_sidecar)
  └─ Reads checkpoint metadata → copies mjcf_file to Assets/onnx/*_metadata.json
  └─ Fallback: extracts mjcf_file from .hydra/config.yaml if not in metadata
       │
       ▼
CreateScenesFromMjcf.cs (step 3)
  └─ Reads Assets/onnx/*_metadata.json → resolves mjcf_file path → imports skeleton
```

## Two Entry Points

### 1. Batch Mode (from validation pipeline)

Called by `validation/run_validation_pipeline.py` step 3:

```bash
Unity -batchmode -nographics -projectPath unity_physics_controller \
  -executeMethod CreateScenesFromMjcf.CreateAllScenesBatch \
  --create-scene <experiment_name>
```

The `--create-scene` flag filters to ONNX files matching the experiment name, so only one scene is created per pipeline run. Skips models that already have a scene file.

### 2. Interactive (Unity Editor menu)

- **Artanim → Create All Scenes** — scans `Assets/onnx/` for all ONNX models with `mjcf_file` metadata, creates a scene for each.
- **Artanim → Create Scene from Log...** — file picker to select a `logs/{experiment}/` directory. Copies ONNX + metadata into `Assets/onnx/`, creates the scene.
- **Artanim → Fix Foot Collisions (Current Scene)** — reconfigures collision filtering on the open scene.

## Headless Testing (`TestAMPMotion.cs`)

Runs each scene in Play mode for 10 seconds, records data, validates stability.

### What it records

- **Root trajectory** — height + position per frame (checks: no fall below 0.3m, no explosion above 3.0m, avatar moves at least 0.01m)
- **First obs/action pair** — via reflection on `ArticharController.GetObs()` and `_previousActions`. Validates expected sizes (251 obs, 47 actions).
- **qpos trajectory** — downsampled (every 3rd frame) MuJoCo joint positions from `MjScene.Instance.Data->qpos`. Written to `Exports/test_qpos_{scene}.json` for video rendering.

### How it survives domain reloads

Unity reloads the C# domain when entering Play mode. `TestAMPMotion` uses:
- `[InitializeOnLoad]` static constructor to re-register callbacks after reload
- `SessionState` to persist scene list, current index, and accumulated results across reloads

### Invocation

**From validation pipeline** (`validation/run_unity_tests.py` step 4):

```bash
Unity -batchmode -nographics -projectPath unity_physics_controller \
  -executeMethod TestAMPMotion.RunHeadlessTest \
  --test-scene <scene_name> -logFile test.log
```

**From Editor:** Artanim → Run Headless Motion Test

### Outputs

All written to `unity_physics_controller/Exports/`:

| File | Content |
|------|---------|
| `test_motion_results.json` | Per-scene pass/fail, heights, distance, obs/action sizes |
| `test_qpos_{scene}.json` | Joint position trajectory for video rendering (`render_amp_video.py`) |

## Full Validation Pipeline Integration

The Editor scripts are steps 3–4 of the 5-step validation pipeline (`validation/run_validation_pipeline.py`):

```
Step 1: Export ONNX          validation/export_amp_onnx.py
                             → Assets/onnx/{name}.onnx + _metadata.json
                             (includes mjcf_file, ref_qpos, ref_qvel, keyframes)
                                    │
Step 2: CPU Assessment       validation/eval_policy.py
                             → eval_cpu_metrics.json (MuJoCo C + onnxruntime)
                                    │
Step 3: Create Unity Scene   CreateScenesFromMjcf.CreateAllScenesBatch --create-scene
                             Imports MJCF skeleton, attaches controller, configures from metadata
                             → Assets/Scenes/{AMP|DeepMimic}-{name}.unity
                                    │
Step 4: Headless Test        TestAMPMotion.RunHeadlessTest --test-scene
                             → Exports/test_qpos_{scene}.json
                             → Exports/test_motion_results.json
                                    │
Step 5: Validation Report    validation/validate_unity_metrics.py
                             → Three-way comparison (MJX vs CPU vs Unity)
```

Post-pipeline tools:
- `validation/render_amp_video.py` — renders MP4 from qpos with tracking camera
- `validation/deepmimic/compare_ref.py` — fidelity metrics (RotDist, NPSS, etc.) from world-space CSVs
- `validation/evaluate_animation_fidelity_unity.py` — standalone fidelity analysis from CSV pairs

## Key Gotchas

- **`NewScene()` destroys asset references**: `EditorSceneManager.NewScene()` invalidates previously loaded asset objects. Always load ONNX assets AFTER creating the new scene, never before.
- **`AddComponent<T>()` invalidates `SerializedObject`**: Always call `ApplyModifiedProperties()` BEFORE `AddComponent`, never after. Otherwise the ONNX model reference (`m_Model`) gets reset to null.
- **ONNX asset references**: `objectReferenceValue` can produce `{fileID: 0}` if the asset wasn't freshly imported. Fix: `AssetDatabase.ImportAsset(path, ForceUpdate)` before `LoadAssetAtPath`.
- **Scene naming**: Scenes are named `AMP-{name}` or `DeepMimic-{name}` to match `TestAMPMotion.cs` discovery patterns (`AMP*.unity`, `DeepMimic-*.unity`).
- **Scene filter**: The `--create-scene` and `--test-scene` flags match by substring, so experiment names must be unique enough to avoid ambiguity.
- **`mjcf_file` required**: Without a `mjcf_file` in the metadata, `CreateScenesFromMjcf` skips the model. Re-export with `validation/export_amp_onnx.py` to generate proper metadata.
- **`ref_qpos`/`ref_qvel` required**: Without these in the metadata, the controller falls back to hardcoded MM defaults which may not match the training skeleton. The pipeline's `_build_metadata_sidecar()` extracts them from Controller.cs or the reference CSV.
