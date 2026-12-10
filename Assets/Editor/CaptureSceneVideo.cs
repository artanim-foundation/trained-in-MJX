// Captures video frames from a Unity scene with skinned mesh character.
//
// Renders each frame via Camera.Render() + RenderTexture -> PNG.
// Requires graphics (do NOT use -nographics flag).
//
// Usage (batch mode):
//   Unity -batchmode -projectPath <path> \
//     -executeMethod CaptureSceneVideo.Run \
//     --capture-scene <scene_name> \
//     --video-duration 10 --video-fps 30 \
//     -logFile capture.log
//
// Output: Exports/video_frames/<scene_name>/frame_NNNN.png + manifest.json
// Then stitch with: ffmpeg -framerate 30 -i frame_%05d.png -c:v libx264 out.mp4

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using System;
using System.IO;
using System.Linq;

[InitializeOnLoad]
public static class CaptureSceneVideo
{
    const string KEY_ACTIVE = "CaptureVideo_Active";
    const string KEY_SCENE = "CaptureVideo_Scene";
    const string KEY_OUT_DIR = "CaptureVideo_OutDir";
    const string KEY_FPS = "CaptureVideo_Fps";
    const string KEY_DURATION = "CaptureVideo_Duration";

    const int DEFAULT_WIDTH = 1280;
    const int DEFAULT_HEIGHT = 720;
    const int DEFAULT_FPS = 30;
    const float DEFAULT_DURATION = 10f;

    static float _playStartTime;
    static int _frameIndex;
    static Camera _camera;
    static RenderTexture _renderTex;
    static Texture2D _readTex;

    static CaptureSceneVideo()
    {
        if (!SessionState.GetBool(KEY_ACTIVE, false)) return;

        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        if (EditorApplication.isPlaying)
        {
            _playStartTime = Time.realtimeSinceStartup;
            SetupCapture();
            EditorApplication.update += CaptureFrame;
        }
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == name)
                return args[i + 1];
        return null;
    }

    static void SetSessionFloat(string key, float value)
        => SessionState.SetString(key, value.ToString("G9"));

    static float GetSessionFloat(string key, float defaultValue)
    {
        string s = SessionState.GetString(key, "");
        return float.TryParse(s, out float v) ? v : defaultValue;
    }

    public static void Run()
    {
        string sceneName = GetArg("--capture-scene");
        if (string.IsNullOrEmpty(sceneName))
        {
            Debug.LogError("[CaptureVideo] --capture-scene argument required");
            if (Application.isBatchMode) EditorApplication.Exit(1);
            return;
        }

        float duration = DEFAULT_DURATION;
        if (float.TryParse(GetArg("--video-duration") ?? "", out float d)) duration = d;

        int fps = DEFAULT_FPS;
        if (int.TryParse(GetArg("--video-fps") ?? "", out int f)) fps = f;

        // Find the scene file
        var sceneFiles = Directory.GetFiles("Assets/Scenes", "*.unity")
            .Where(s => Path.GetFileNameWithoutExtension(s).Contains(sceneName))
            .ToArray();

        if (sceneFiles.Length == 0)
        {
            Debug.LogError($"[CaptureVideo] No scene matching '{sceneName}'");
            if (Application.isBatchMode) EditorApplication.Exit(1);
            return;
        }

        string scenePath = sceneFiles[0];
        string sceneBaseName = Path.GetFileNameWithoutExtension(scenePath);
        string outDir = Path.Combine(Application.dataPath, "..", "Exports", "video_frames", sceneBaseName);
        Directory.CreateDirectory(outDir);

        SessionState.SetBool(KEY_ACTIVE, true);
        SessionState.SetString(KEY_SCENE, sceneBaseName);
        SessionState.SetString(KEY_OUT_DIR, outDir);
        SessionState.SetInt(KEY_FPS, fps);
        SetSessionFloat(KEY_DURATION, duration);

        Debug.Log($"[CaptureVideo] Scene: {sceneBaseName}, FPS: {fps}, Duration: {duration}s, Output: {outDir}");

        EditorSceneManager.OpenScene(scenePath);
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        EditorApplication.isPlaying = true;
    }

    static void OnPlayModeChanged(PlayModeStateChange state)
    {
        if (state == PlayModeStateChange.EnteredPlayMode)
        {
            _playStartTime = Time.realtimeSinceStartup;
            _frameIndex = 0;
            SetupCapture();
            EditorApplication.update += CaptureFrame;
            Debug.Log("[CaptureVideo] Play mode entered, capturing...");
        }
        else if (state == PlayModeStateChange.EnteredEditMode)
        {
            EditorApplication.playModeStateChanged -= OnPlayModeChanged;
            EditorApplication.update -= CaptureFrame;
            WriteManifest();
            Cleanup();

            SessionState.SetBool(KEY_ACTIVE, false);
            if (Application.isBatchMode)
                EditorApplication.Exit(0);
        }
    }

    static void SetupCapture()
    {
        _camera = Camera.main;
        if (_camera == null)
            _camera = UnityEngine.Object.FindFirstObjectByType<Camera>();

        if (_camera == null)
        {
            Debug.LogError("[CaptureVideo] No camera found in scene");
            return;
        }

        // Override BirdEyeCamera for a closer third-person view
        var birdEye = _camera.GetComponent<BirdEyeCamera>();
        if (birdEye != null)
        {
            birdEye.height = 1.5f;
            birdEye.distance = 3.0f;
            birdEye.smoothSpeed = 100f; // snap immediately
            // Recalculate internal offset (Start() already ran with old values)
            var offsetField = typeof(BirdEyeCamera).GetField("_offset",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (offsetField != null)
                offsetField.SetValue(birdEye, new Vector3(0f, birdEye.height, -birdEye.distance));
            // Snap camera to target immediately
            if (birdEye.target != null)
            {
                _camera.transform.position = birdEye.target.position + new Vector3(0f, birdEye.height, -birdEye.distance);
                _camera.transform.LookAt(birdEye.target.position + Vector3.up * 0.9f);
            }
        }

        // Solid background color (no skybox in batch mode)
        _camera.clearFlags = CameraClearFlags.SolidColor;
        _camera.backgroundColor = new Color(0.35f, 0.45f, 0.55f);

        // Re-enable floor geom renderer so we have a ground plane
        foreach (var mr in UnityEngine.Object.FindObjectsByType<MeshRenderer>(FindObjectsSortMode.None))
        {
            if (mr.gameObject.name.Contains("floor", System.StringComparison.OrdinalIgnoreCase))
                mr.enabled = true;
        }

        _renderTex = new RenderTexture(DEFAULT_WIDTH, DEFAULT_HEIGHT, 24, RenderTextureFormat.ARGB32);
        _readTex = new Texture2D(DEFAULT_WIDTH, DEFAULT_HEIGHT, TextureFormat.RGB24, false);
        _camera.targetTexture = _renderTex;
    }

    static void CaptureFrame()
    {
        if (!EditorApplication.isPlaying || _camera == null || _renderTex == null) return;

        float duration = GetSessionFloat(KEY_DURATION, DEFAULT_DURATION);
        int targetFps = SessionState.GetInt(KEY_FPS, DEFAULT_FPS);
        float elapsed = Time.realtimeSinceStartup - _playStartTime;

        // Capture at target FPS rate
        int expectedFrame = (int)(elapsed * targetFps);
        if (_frameIndex > expectedFrame) return;

        _camera.Render();
        RenderTexture prev = RenderTexture.active;
        RenderTexture.active = _renderTex;
        _readTex.ReadPixels(new Rect(0, 0, DEFAULT_WIDTH, DEFAULT_HEIGHT), 0, 0);
        _readTex.Apply();
        RenderTexture.active = prev;

        byte[] png = _readTex.EncodeToPNG();
        string outDir = SessionState.GetString(KEY_OUT_DIR, "");
        string framePath = Path.Combine(outDir, $"frame_{_frameIndex:D5}.png");
        File.WriteAllBytes(framePath, png);
        _frameIndex++;

        if (elapsed > duration)
        {
            Debug.Log($"[CaptureVideo] Done: {_frameIndex} frames in {elapsed:F1}s");
            EditorApplication.update -= CaptureFrame;
            EditorApplication.isPlaying = false;
        }
    }

    static void WriteManifest()
    {
        string outDir = SessionState.GetString(KEY_OUT_DIR, "");
        string sceneName = SessionState.GetString(KEY_SCENE, "");
        int fps = SessionState.GetInt(KEY_FPS, DEFAULT_FPS);

        string json = "{\n" +
            $"  \"scene_name\": \"{sceneName}\",\n" +
            $"  \"fps\": {fps},\n" +
            $"  \"num_frames\": {_frameIndex},\n" +
            $"  \"width\": {DEFAULT_WIDTH},\n" +
            $"  \"height\": {DEFAULT_HEIGHT}\n" +
            "}";
        File.WriteAllText(Path.Combine(outDir, "manifest.json"), json);
        Debug.Log($"[CaptureVideo] Manifest: {_frameIndex} frames @ {fps}fps");
    }

    static void Cleanup()
    {
        if (_camera != null) _camera.targetTexture = null;
        if (_renderTex != null) UnityEngine.Object.DestroyImmediate(_renderTex);
        if (_readTex != null) UnityEngine.Object.DestroyImmediate(_readTex);
        _renderTex = null;
        _readTex = null;
    }
}
