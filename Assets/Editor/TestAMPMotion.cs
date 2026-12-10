// Headless motion test for AMP Unity scenes.
//
// Runs each AMP scene in Play mode for a few seconds, records root body
// trajectory and first obs/action pair, then writes results to JSON.
// Validates: avatar stays upright, moves, no NaN, correct obs/action sizes.
//
// Uses SessionState + [InitializeOnLoad] to survive domain reloads that
// happen when entering Play mode (batch or interactive).
//
// Usage (batch mode):
//   Unity -batchmode -nographics -projectPath <path> \
//     -executeMethod TestAMPMotion.RunHeadlessTest -logFile test.log
//
// Usage (in-editor):
//   Menu → Artanim → Run Headless Motion Test

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;

[InitializeOnLoad]
public static class TestAMPMotion
{
    const float TEST_DURATION_SECONDS = 10.0f;
    const float MIN_ROOT_HEIGHT = 0.3f;
    const float MAX_ROOT_HEIGHT = 3.0f;
    const float MIN_DISTANCE = 0.01f;
    const int EXPECTED_ACTION_SIZE = 47;

    // SessionState keys (survive domain reload)
    const string KEY_ACTIVE = "TestAMP_Active";
    const string KEY_SCENES = "TestAMP_Scenes";
    const string KEY_INDEX = "TestAMP_Index";
    const string KEY_OUTPUT = "TestAMP_Output";
    const string KEY_RESULTS_JSON = "TestAMP_ResultsJSON";

    // Downsample qpos for video rendering (record every Nth frame)
    const int QPOS_RECORD_EVERY = 3;

    // Runtime state (rebuilt after domain reload from SessionState)
    static float _playStartTime;
    static List<float> _rootHeights = new();
    static List<Vector3> _rootPositions = new();
    static List<float[]> _qposTrajectory = new();
    static List<float> _qposTimes = new();
    static List<float[]> _commandLog = new();  // per-qpos-frame command for joystick
    static int _frameCounter;
    static bool _capturedFirstStep;
    static float[] _firstObs;
    static float[] _firstActions;
    static string _sceneError;

    // Joystick command schedule (loaded from JSON, null if not joystick)
    [Serializable]
    class CommandEntry { public float t; public float[] command; public string label; }
    static List<CommandEntry> _commandSchedule;
    static float _simStartTime;  // simulation time at first frame

    // Reflection handles (cached per scene)
    static FieldInfo _rootTransformField;
    static FieldInfo _previousActionsField;
    static FieldInfo _previousObsField;

    [Serializable]
    class SceneResult
    {
        public string scene_name;
        public bool passed;
        public int num_samples;
        public float min_height;
        public float max_height;
        public float final_height;
        public float distance_traveled;
        public string errors;
        public float[] first_obs;
        public float[] first_actions;
        public float[] root_heights;
        public int nq;
    }

    // Re-register callbacks after every domain reload while test is active
    static TestAMPMotion()
    {
        if (!SessionState.GetBool(KEY_ACTIVE, false)) return;

        EditorApplication.playModeStateChanged += OnPlayModeChanged;

        // If we reloaded INTO play mode, start recording immediately
        if (EditorApplication.isPlaying)
        {
            _playStartTime = Time.realtimeSinceStartup;
            CacheReflectionHandles();
            EditorApplication.update += RecordFrame;
            Debug.Log("[TestAMP] Play mode active after domain reload, recording...");
        }
    }

    /// <summary>Read a named command-line argument: --name value</summary>
    static string GetCommandLineArg(string name)
    {
        var args = System.Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == name)
                return args[i + 1];
        return null;
    }

    [MenuItem("Artanim/Run Headless Motion Test")]
    public static void RunHeadlessTest()
    {
        string exportsDir = Path.Combine(Application.dataPath, "..", "Exports");
        Directory.CreateDirectory(exportsDir);
        string outputPath = Path.Combine(exportsDir, "test_motion_results.json");
        // Find AMP and DeepMimic scenes
        var ampScenes = Directory.GetFiles("Assets/Scenes", "AMP*.unity")
            .Concat(Directory.GetFiles("Assets/Scenes", "DeepMimic-*.unity"))
            .Where(f => !f.EndsWith(".meta"))
            .OrderBy(f => f)
            .ToArray();

        // Optional filter: --test-scene <name> limits to scenes matching that name.
        // Used by the validation pipeline to test only the experiment's scene.
        string filterScene = GetCommandLineArg("--test-scene");
        if (filterScene != null)
        {
            ampScenes = ampScenes.Where(s => s.Contains(filterScene)).ToArray();
            Debug.Log($"[TestAMP] Filtered to scenes matching '{filterScene}'");
        }

        if (ampScenes.Length == 0)
        {
            Debug.LogError("[TestAMP] No AMP or DeepMimic scenes found in Assets/Scenes/");
            // Write empty results
            SessionState.SetString(KEY_RESULTS_JSON, "{\"items\":[]}");
            WriteResults(outputPath, new List<SceneResult>());
            if (Application.isBatchMode) EditorApplication.Exit(1);
            return;
        }

        // Persist state for domain reload survival
        SessionState.SetBool(KEY_ACTIVE, true);
        SessionState.SetString(KEY_SCENES, string.Join("|", ampScenes));
        SessionState.SetInt(KEY_INDEX, 0);
        SessionState.SetString(KEY_OUTPUT, outputPath);
        SessionState.SetString(KEY_RESULTS_JSON, "{\"items\":[]}");

        CacheReflectionHandles();

        Debug.Log($"[TestAMP] Found {ampScenes.Length} AMP scene(s) to test");
        TestNextScene();
    }

    static string[] GetScenes() =>
        SessionState.GetString(KEY_SCENES, "").Split('|');

    static int GetIndex() =>
        SessionState.GetInt(KEY_INDEX, 0);

    static string GetOutputPath() =>
        SessionState.GetString(KEY_OUTPUT, "");

    static List<SceneResult> GetResults()
    {
        string json = SessionState.GetString(KEY_RESULTS_JSON, "{\"items\":[]}");
        var wrapper = JsonUtility.FromJson<ResultsList>(json);
        return wrapper?.items ?? new List<SceneResult>();
    }

    static void SaveResults(List<SceneResult> results)
    {
        string json = JsonUtility.ToJson(new ResultsList { items = results });
        SessionState.SetString(KEY_RESULTS_JSON, json);
    }

    // Wrapper for JsonUtility list serialization
    [Serializable]
    class ResultsList { public List<SceneResult> items = new(); }

    /// <summary>Load joystick_commands.json from Exports/ if it exists.</summary>
    static void LoadCommandSchedule()
    {
        _commandSchedule = null;
        string cmdPath = Path.Combine(Application.dataPath, "..", "Exports", "joystick_commands.json");
        if (!File.Exists(cmdPath)) return;

        try
        {
            // Parse JSON array manually (JsonUtility doesn't handle top-level arrays)
            string json = File.ReadAllText(cmdPath);
            // Wrap in object for JsonUtility
            string wrapped = "{\"entries\":" + json + "}";
            var parsed = JsonUtility.FromJson<CommandScheduleWrapper>(wrapped);
            if (parsed?.entries != null && parsed.entries.Length > 0)
            {
                _commandSchedule = new List<CommandEntry>(parsed.entries);
                Debug.Log($"[TestAMP] Loaded {_commandSchedule.Count} joystick commands from {cmdPath}");
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[TestAMP] Failed to parse joystick_commands.json: {e.Message}");
        }
    }

    [Serializable]
    class CommandScheduleWrapper { public CommandEntry[] entries; }

    /// <summary>Look up active command at given simulation time.</summary>
    static float[] LookupCommand(float simTime)
    {
        if (_commandSchedule == null || _commandSchedule.Count == 0)
            return new float[] { 0f, 0f, 0f };
        float[] cmd = _commandSchedule[0].command;
        foreach (var entry in _commandSchedule)
        {
            if (entry.t <= simTime) cmd = entry.command;
            else break;
        }
        return cmd;
    }

    static void CacheReflectionHandles()
    {
        _rootTransformField = typeof(ArticharController)
            .GetField("rootTransform", BindingFlags.NonPublic | BindingFlags.Instance);
        _previousActionsField = typeof(ArticharController)
            .GetField("_previousActions", BindingFlags.NonPublic | BindingFlags.Instance);
        _previousObsField = typeof(ArticharController)
            .GetField("_previousObs", BindingFlags.NonPublic | BindingFlags.Instance);
    }

    static void TestNextScene()
    {
        var scenes = GetScenes();
        int index = GetIndex();

        if (index >= scenes.Length)
        {
            var results = GetResults();
            WriteResults(GetOutputPath(), results);

            // Cleanup session state
            SessionState.SetBool(KEY_ACTIVE, false);

            if (Application.isBatchMode)
            {
                bool allPassed = results.All(r => r.passed);
                int passed = results.Count(r => r.passed);
                Debug.Log($"[TestAMP] Done. {passed}/{results.Count} scenes passed.");
                EditorApplication.Exit(allPassed ? 0 : 1);
            }
            return;
        }

        string scenePath = scenes[index];
        Debug.Log($"[TestAMP] [{index + 1}/{scenes.Length}] {Path.GetFileName(scenePath)}");

        _rootHeights = new List<float>();
        _rootPositions = new List<Vector3>();
        _capturedFirstStep = false;
        _firstObs = null;
        _firstActions = null;
        _sceneError = null;

        try
        {
            EditorSceneManager.OpenScene(scenePath);
        }
        catch (Exception e)
        {
            Debug.LogError($"[TestAMP] Failed to open scene: {e.Message}");
            RecordFailure(scenePath, $"Failed to open scene: {e.Message}");
            SessionState.SetInt(KEY_INDEX, index + 1);
            EditorApplication.delayCall += TestNextScene;
            return;
        }

        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        EditorApplication.isPlaying = true;
    }

    static void OnPlayModeChanged(PlayModeStateChange state)
    {
        if (state == PlayModeStateChange.EnteredPlayMode)
        {
            _playStartTime = Time.realtimeSinceStartup;
            _rootHeights = new List<float>();
            _rootPositions = new List<Vector3>();
            _qposTrajectory = new List<float[]>();
            _qposTimes = new List<float>();
            _commandLog = new List<float[]>();
            _frameCounter = 0;
            _capturedFirstStep = false;
            _simStartTime = -1f;
            CacheReflectionHandles();
            LoadCommandSchedule();
            // Enable diagnostic mode on the controller for CPU comparison data
            var controllers = UnityEngine.Object.FindObjectsByType<ArticharController>(
                FindObjectsSortMode.None);
            if (controllers != null && controllers.Length > 0)
                controllers[0].diagnosticMode = true;
            EditorApplication.update += RecordFrame;
            Debug.Log("[TestAMP] Play mode entered, recording (diagnostic=ON)...");

            // Dump the compiled model in both XML and binary (MJB) for CPU comparison.
            // MJB is byte-exact: loading it in Python gives identical cinert/cvel,
            // eliminating NN-amplified divergence from XML round-trip precision loss.
            if (Mujoco.MjScene.Instance != null)
            {
                unsafe
                {
                    var model = Mujoco.MjScene.Instance.Model;
                    if (model != null)
                    {
                        string exportsDir = System.IO.Path.Combine(Application.dataPath, "..", "Exports");
                        System.IO.Directory.CreateDirectory(exportsDir);

                        string xmlPath = System.IO.Path.Combine(exportsDir, "compiled_model.xml");
                        Mujoco.MjEngineTool.SaveModelToFile(xmlPath, model);

                        string mjbPath = System.IO.Path.Combine(exportsDir, "compiled_model.mjb");
                        Mujoco.MujocoLib.mj_saveModel(model, mjbPath, null, 0);

                        Debug.Log($"[TestAMP] Saved compiled model to {xmlPath} and {mjbPath}");
                    }
                }
            }
        }
        else if (state == PlayModeStateChange.EnteredEditMode)
        {
            EditorApplication.playModeStateChanged -= OnPlayModeChanged;
            EditorApplication.update -= RecordFrame;
            AnalyzeAndAdvance();
        }
    }

    static void RecordFrame()
    {
        if (!EditorApplication.isPlaying) return;

        try
        {
            var controllers = UnityEngine.Object.FindObjectsByType<ArticharController>(
                FindObjectsSortMode.None);
            if (controllers == null || controllers.Length == 0) return;

            var ctrl = controllers[0];

            // Update joystick command from schedule
            if (_commandSchedule != null && ctrl.enableJoystick)
            {
                unsafe
                {
                    if (Mujoco.MjScene.Instance != null && Mujoco.MjScene.Instance.Data != null)
                    {
                        float simTime = (float)Mujoco.MjScene.Instance.Data->time;
                        if (_simStartTime < 0f) _simStartTime = simTime;
                        float elapsed = simTime - _simStartTime;
                        float[] cmd = LookupCommand(elapsed);
                        ctrl.joystickCommand = cmd;
                    }
                }
            }

            Transform rootTransform = _rootTransformField?.GetValue(ctrl) as Transform;
            if (rootTransform != null)
            {
                Vector3 pos = rootTransform.position;
                _rootPositions.Add(pos);
                _rootHeights.Add(pos.y);
            }

            // Record qpos when simulation time advances (avoids duplicate frames
            // from multiple EditorApplication.update calls between physics steps).
            _frameCounter++;
            if (Mujoco.MjScene.Instance != null)
            {
                unsafe
                {
                    var dataPtr = Mujoco.MjScene.Instance.Data;
                    if (dataPtr != null)
                    {
                        float simTime = (float)dataPtr->time;
                        float lastRecordedTime = _qposTimes.Count > 0 ? _qposTimes[_qposTimes.Count - 1] : -1f;
                        // Only record when simulation time has actually advanced
                        if (simTime > lastRecordedTime + 1e-6f)
                        {
                            int nq = (int)Mujoco.MjScene.Instance.Model->nq;
                            var qpos = new float[nq];
                            for (int j = 0; j < nq; j++)
                                qpos[j] = (float)dataPtr->qpos[j];
                            _qposTrajectory.Add(qpos);
                            _qposTimes.Add(simTime);
                            if (ctrl.enableJoystick && ctrl.joystickCommand != null)
                                _commandLog.Add((float[])ctrl.joystickCommand.Clone());
                            else
                                _commandLog.Add(null);
                        }
                    }
                }
            }

            // Capture first obs/action pair after inference runs
            if (!_capturedFirstStep)
            {
                float[] actions = _previousActionsField?.GetValue(ctrl) as float[];
                float[] obs = _previousObsField?.GetValue(ctrl) as float[];
                if (actions != null && actions.Length > 0 && obs != null && obs.Length > 0)
                {
                    _firstActions = (float[])actions.Clone();
                    _firstObs = (float[])obs.Clone();

                    _capturedFirstStep = true;
                    Debug.Log($"[TestAMP] First step captured — obs={_firstObs?.Length}, actions={_firstActions?.Length}");
                }
            }
        }
        catch (Exception e)
        {
            if (_sceneError == null)
            {
                _sceneError = e.Message;
                Debug.LogWarning($"[TestAMP] RecordFrame error: {e.Message}");
            }
        }

        // Use simulation time (not real-time) for test duration.
        // MuJoCo runs faster than real-time, so real-time would let the simulation
        // advance much further than intended (e.g. 24s sim in 10s wall-clock).
        float testDuration = TEST_DURATION_SECONDS;
        if (_commandSchedule != null && _commandSchedule.Count > 0)
            testDuration = Mathf.Max(testDuration, _commandSchedule[_commandSchedule.Count - 1].t + 3.0f);

        bool shouldStop = false;
        unsafe
        {
            if (Mujoco.MjScene.Instance != null && Mujoco.MjScene.Instance.Data != null)
            {
                float simTime = (float)Mujoco.MjScene.Instance.Data->time;
                if (_simStartTime < 0f) _simStartTime = simTime;
                shouldStop = (simTime - _simStartTime) >= testDuration;
            }
            else
            {
                // Fallback to real-time if MjScene not available yet
                shouldStop = Time.realtimeSinceStartup - _playStartTime > testDuration + 5.0f;
            }
        }

        if (shouldStop)
        {
            EditorApplication.update -= RecordFrame;
            EditorApplication.isPlaying = false;
        }
    }

    static void AnalyzeAndAdvance()
    {
        var scenes = GetScenes();
        int index = GetIndex();

        var result = new SceneResult();
        result.scene_name = Path.GetFileNameWithoutExtension(scenes[index]);
        result.num_samples = _rootHeights.Count;

        if (_rootHeights.Count <= 200)
            result.root_heights = _rootHeights.ToArray();
        else
            result.root_heights = Enumerable.Range(0, 200)
                .Select(i => _rootHeights[i * _rootHeights.Count / 200])
                .ToArray();

        result.first_obs = _firstObs;
        result.first_actions = _firstActions;

        // Write qpos trajectory to a separate file (JsonUtility can't serialize float[][])
        if (_qposTrajectory.Count > 0)
        {
            result.nq = _qposTrajectory[0].Length;
            string qposDir = Path.Combine(Application.dataPath, "..", "Exports");
            Directory.CreateDirectory(qposDir);
            string qposPath = Path.Combine(qposDir, $"test_qpos_{result.scene_name}.json");
            WriteQposFile(qposPath, result.nq, _qposTrajectory, _qposTimes, _commandLog);
            Debug.Log($"[TestAMP] Wrote {_qposTrajectory.Count} qpos frames to {qposPath}");
        }

        var errors = new List<string>();

        if (_sceneError != null)
            errors.Add($"Runtime error: {_sceneError}");

        if (_rootHeights.Count == 0)
        {
            errors.Add("No samples recorded — simulation may have failed to start");
        }
        else
        {
            result.min_height = _rootHeights.Min();
            result.max_height = _rootHeights.Max();
            result.final_height = _rootHeights.Last();

            if (_rootPositions.Count >= 2)
            {
                Vector3 first = _rootPositions.First();
                Vector3 last = _rootPositions.Last();
                result.distance_traveled = new Vector2(last.x - first.x, last.z - first.z).magnitude;
            }

            if (result.min_height < MIN_ROOT_HEIGHT)
                errors.Add($"Avatar fell: min height {result.min_height:F3}m < {MIN_ROOT_HEIGHT}m");

            if (result.max_height > MAX_ROOT_HEIGHT)
                errors.Add($"Avatar exploded: max height {result.max_height:F3}m > {MAX_ROOT_HEIGHT}m");

            if (_rootPositions.Count >= 10 && result.distance_traveled < MIN_DISTANCE)
                errors.Add($"Avatar frozen: moved only {result.distance_traveled:F3}m");

            if (_rootHeights.Any(float.IsNaN))
                errors.Add("NaN in root heights — simulation unstable");
        }

        if (_firstObs == null)
            errors.Add("Failed to capture first observation");
        else if (_firstObs.Length < 100)
            errors.Add($"Observation size {_firstObs.Length} seems too small (< 100)");

        if (_firstActions == null)
            errors.Add("Failed to capture first actions");
        else if (_firstActions.Length != EXPECTED_ACTION_SIZE)
            errors.Add($"Action size {_firstActions.Length} != expected {EXPECTED_ACTION_SIZE}");

        result.passed = errors.Count == 0;
        result.errors = errors.Count > 0 ? string.Join("; ", errors) : "";

        string status = result.passed ? "PASSED" : "FAILED";
        Debug.Log($"[TestAMP] {result.scene_name}: {status} " +
                  $"(samples={result.num_samples}, height={result.min_height:F2}..{result.max_height:F2}m, " +
                  $"dist={result.distance_traveled:F2}m)");

        if (!result.passed)
            Debug.LogError($"[TestAMP] Errors: {result.errors}");

        // Persist result and advance index
        var results = GetResults();
        results.Add(result);
        SaveResults(results);
        SessionState.SetInt(KEY_INDEX, index + 1);

        EditorApplication.delayCall += TestNextScene;
    }

    static void RecordFailure(string scenePath, string error)
    {
        var results = GetResults();
        results.Add(new SceneResult
        {
            scene_name = Path.GetFileNameWithoutExtension(scenePath),
            passed = false,
            errors = error,
            root_heights = Array.Empty<float>(),
        });
        SaveResults(results);
    }

    static void WriteResults(string outputPath, List<SceneResult> allResults)
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("{");
        sb.AppendLine($"  \"timestamp\": \"{DateTime.Now:yyyy-MM-dd HH:mm:ss}\",");
        sb.AppendLine($"  \"unity_version\": \"{Application.unityVersion}\",");
        sb.AppendLine($"  \"num_scenes\": {allResults.Count},");
        sb.AppendLine($"  \"all_passed\": {(allResults.All(r => r.passed) ? "true" : "false")},");
        sb.AppendLine("  \"results\": [");

        for (int i = 0; i < allResults.Count; i++)
        {
            var r = allResults[i];
            sb.AppendLine("    {");
            sb.AppendLine($"      \"scene_name\": \"{Escape(r.scene_name)}\",");
            sb.AppendLine($"      \"passed\": {(r.passed ? "true" : "false")},");
            sb.AppendLine($"      \"num_samples\": {r.num_samples},");
            sb.AppendLine($"      \"min_height\": {r.min_height:G9},");
            sb.AppendLine($"      \"max_height\": {r.max_height:G9},");
            sb.AppendLine($"      \"final_height\": {r.final_height:G9},");
            sb.AppendLine($"      \"distance_traveled\": {r.distance_traveled:G9},");
            sb.AppendLine($"      \"errors\": \"{Escape(r.errors)}\",");

            sb.Append("      \"first_obs\": ");
            WriteFloatArray(sb, r.first_obs);
            sb.AppendLine(",");

            sb.Append("      \"first_actions\": ");
            WriteFloatArray(sb, r.first_actions);
            sb.AppendLine(",");

            sb.Append("      \"root_heights\": ");
            WriteFloatArray(sb, r.root_heights);
            sb.AppendLine(",");

            sb.AppendLine($"      \"nq\": {r.nq}");

            sb.AppendLine(i < allResults.Count - 1 ? "    }," : "    }");
        }

        sb.AppendLine("  ]");
        sb.AppendLine("}");

        File.WriteAllText(outputPath, sb.ToString());
        Debug.Log($"[TestAMP] Results written to {outputPath}");
    }

    static void WriteFloatArray(System.Text.StringBuilder sb, float[] arr)
    {
        if (arr == null || arr.Length == 0)
        {
            sb.Append("null");
            return;
        }
        sb.Append("[");
        for (int i = 0; i < arr.Length; i++)
        {
            if (i > 0) sb.Append(", ");
            sb.Append(arr[i].ToString("G9"));
        }
        sb.Append("]");
    }

    static string Escape(string s) =>
        s?.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n") ?? "";

    // Write qpos trajectory as a separate JSON file (avoids JsonUtility float[][] limitation)
    static void WriteQposFile(string path, int nq, List<float[]> trajectory, List<float> times, List<float[]> commands)
    {
        var sb = new System.Text.StringBuilder();
        sb.Append($"{{\"nq\": {nq}, \"num_frames\": {trajectory.Count}, ");
        // Simulation timestamps for fps calculation
        sb.Append("\"times\": [");
        for (int f = 0; f < times.Count; f++)
        {
            if (f > 0) sb.Append(", ");
            sb.Append(times[f].ToString("G7"));
        }
        sb.AppendLine("],");
        sb.AppendLine("\"qpos\": [");
        for (int f = 0; f < trajectory.Count; f++)
        {
            if (f > 0) sb.Append(",\n");
            sb.Append("[");
            for (int q = 0; q < trajectory[f].Length; q++)
            {
                if (q > 0) sb.Append(", ");
                sb.Append(trajectory[f][q].ToString("G7"));
            }
            sb.Append("]");
        }
        sb.Append("]");
        // Include joystick commands if present
        bool hasCommands = commands != null && commands.Count > 0 && commands.Any(c => c != null);
        if (hasCommands)
        {
            sb.AppendLine(",");
            sb.AppendLine("\"commands\": [");
            for (int f = 0; f < commands.Count; f++)
            {
                if (f > 0) sb.Append(",\n");
                if (commands[f] != null)
                {
                    sb.Append($"[{commands[f][0]:G7}, {commands[f][1]:G7}, {commands[f][2]:G7}]");
                }
                else
                {
                    sb.Append("null");
                }
            }
            sb.Append("]");
        }
        sb.AppendLine("}");
        File.WriteAllText(path, sb.ToString());
    }
}
