// Batch play-mode check of an ArticharController scene: plays it for a number of MuJoCo steps
// with diagnosticMode on (qpos per control step) and quits. The controller writes
// Exports/<controller GameObject>_diagnostic.json on exit; compare it with the CPU replay of
// the CPU replay of the table (mjcf_tools/reference_control.py replay_table): the Unity side of the
// reference-control parity check (docs/unity_mjcf_stairs_pipeline.md, "Reference control").
//
// Usage (no -quit: the method exits once play mode ends):
//   Unity -batchmode -nographics -projectPath unity_physics_controller \
//     -executeMethod ReferenceControlPlayCheck.Run --check-scene Stairs-MM-StairsCycleUp \
//     --check-steps 200 -logFile .temp/unity_playcheck.log
//
// Play mode reloads the editor domain: the state lives in SessionState and the
// [InitializeOnLoad] constructor re-attaches the callbacks (same pattern as CaptureSceneVideo).

using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

[InitializeOnLoad]
public static class ReferenceControlPlayCheck
{
    const string LOG_TAG = "[PlayCheck]";
    const string KEY_ACTIVE = "RefCtrlPlayCheck_Active";
    const string KEY_STEPS = "RefCtrlPlayCheck_Steps";
    const int DEFAULT_STEPS = 200;           // MuJoCo steps (x 0.008 s), stairs clip: 45 x 4 = 180
    const double WALL_TIMEOUT_S = 300.0;     // quit anyway if play mode never gets there

    static double _wallStart;

    static ReferenceControlPlayCheck()
    {
        if (!SessionState.GetBool(KEY_ACTIVE, false)) return;
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        if (EditorApplication.isPlaying)
        {
            _wallStart = EditorApplication.timeSinceStartup;
            EditorApplication.update += Tick;
        }
    }

    public static void Run()
    {
        string sceneName = GetArg("--check-scene") ?? "Stairs-MM-StairsCycleUp";
        int steps = int.TryParse(GetArg("--check-steps") ?? "", out int s) ? s : DEFAULT_STEPS;
        string scenePath = Directory.GetFiles("Assets/Scenes", "*.unity")
            .FirstOrDefault(p => Path.GetFileNameWithoutExtension(p) == sceneName);
        if (scenePath == null)
        {
            Debug.LogError($"{LOG_TAG} No scene '{sceneName}' in Assets/Scenes");
            EditorApplication.Exit(1);
            return;
        }

        EditorSceneManager.OpenScene(scenePath);
        var ctrl = UnityEngine.Object.FindFirstObjectByType<ArticharController>();
        if (ctrl == null)
        {
            Debug.LogError($"{LOG_TAG} No ArticharController in {scenePath}");
            EditorApplication.Exit(1);
            return;
        }
        // diagnosticMode records every control step (not saved into the scene file)
        var so = new SerializedObject(ctrl);
        so.FindProperty("diagnosticMode").boolValue = true;
        so.FindProperty("diagnosticMaxSteps").intValue = 0;
        so.ApplyModifiedPropertiesWithoutUndo();

        SessionState.SetBool(KEY_ACTIVE, true);
        SessionState.SetInt(KEY_STEPS, steps);
        Debug.Log($"{LOG_TAG} {scenePath}: {steps} MuJoCo steps, controller {ctrl.gameObject.name}");
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        EditorApplication.isPlaying = true;
    }

    static void OnPlayModeChanged(PlayModeStateChange state)
    {
        if (state == PlayModeStateChange.EnteredPlayMode)
        {
            _wallStart = EditorApplication.timeSinceStartup;
            EditorApplication.update += Tick;
        }
        else if (state == PlayModeStateChange.EnteredEditMode)
        {
            EditorApplication.update -= Tick;
            EditorApplication.playModeStateChanged -= OnPlayModeChanged;
            SessionState.SetBool(KEY_ACTIVE, false);
            Debug.Log($"{LOG_TAG} done");
            if (Application.isBatchMode)
                EditorApplication.Exit(0);
        }
    }

    // One MuJoCo step per FixedUpdate (MjScene), fixed timestep 0.008 s = the MJCF timestep.
    static void Tick()
    {
        int steps = SessionState.GetInt(KEY_STEPS, DEFAULT_STEPS);
        int done = Mathf.RoundToInt(Time.fixedTime / Time.fixedDeltaTime);
        bool timeout = EditorApplication.timeSinceStartup - _wallStart > WALL_TIMEOUT_S;
        if (done < steps && !timeout) return;
        if (timeout) Debug.LogError($"{LOG_TAG} wall timeout after {done} steps");
        EditorApplication.update -= Tick;
        EditorApplication.isPlaying = false;  // OnDestroy -> ArticharController writes the diagnostic JSON
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }
}
