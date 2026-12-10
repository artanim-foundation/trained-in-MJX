// Dynamic scene creation from MJCF XML files.
//
// Builds Unity scenes by importing the MJCF skeleton referenced in each
// ONNX model's metadata sidecar. Supports any humanoid definition (MM, LL,
// CMU, etc.) without a pre-built template scene.
//
// Flow:
//   1. Read ONNX metadata sidecar → get mjcf_file path
//   2. Create empty scene + directional light
//   3. MjImporterWithAssets.ImportFile(mjcf) → full MuJoCo hierarchy
//   4. Attach ArticharController on the imported root, wire rootTransform
//   5. Configure controller from metadata (ONNX model, action scale, etc.)
//   6. Add Main Camera (+ BirdEyeCamera for joystick models)
//   7. Fix foot/floor collisions, save
//
// Menu:
//   Artanim → Create All Scenes
//   Artanim → Create Scene from Log...
//
// Batch:
//   Unity -batchmode -executeMethod CreateScenesFromMjcf.CreateAllScenesBatch
//   Unity -batchmode -executeMethod CreateScenesFromMjcf.CreateAllScenesBatch --create-scene <name>
//     (--create-scene filters to ONNX files matching <name>; used by the validation pipeline)

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Mujoco;
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Collections.Generic;

public static class CreateScenesFromMjcf
{
    const string LOG_TAG = "[MjcfScene]";

    // Body substrings that should have floor contact enabled
    static readonly string[] ContactBodyNames = { "Foot", "floor" };

    // Shared materials in tracked paths. MjImporterWithAssets writes
    // per-import copies under Assets/Local/MjImports/<dir>/Resources/, which is
    // gitignored — scene material refs to those break on every fresh checkout.
    // After import we swap renderer materials to these tracked equivalents
    // (matched by material name) so the resulting scenes only reference assets
    // that are committed.
    const string SHARED_BODY_MAT_PATH = "Assets/Materials/MjShared/body.mat";
    const string SHARED_GROUNDPLANE_MAT_PATH = "Assets/Materials/MjShared/groundplane.mat";

    // -------------------------------------------------------------------------
    // Metadata
    // -------------------------------------------------------------------------

    class SceneMetadata
    {
        public string trainingType = "";
        public string taskType = "";
        public string environmentName = "";
        public string experiment = "";
        public string mjcfFile = "";          // relative to project root
        public int controlEveryNFrames = 3;
        public double actionScale = 0.6;
        public int nq = 54, nv = 53, nu = 47;
        public int nbKeyframes = 460;
        public string refQPos = "";
        public string refQVel = "";
        public string defaultPose = "";
        public string[] observedBodiesNames = {
            "MM.Hips", "MM.Head", "MM.RightHand", "MM.LeftHand",
            "MM.RightFoot", "MM.LeftFoot"
        };
    }

    // qpos[7:] with elbows offset at ±1.3
    const string DEFAULT_POSE =
        "0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1.3, 0, " +
        "0, 0, 0, 0, 0, 0, 0, 0, 1.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0";

    // First frame of WalkCycleNeutral_MM_mink.csv, x/y zeroed
    const string DEFAULT_REF_QPOS =
        "0, 0, 0.894734, 0.671378, 0.736758, -0.029979, -0.074437, " +
        "-0.066541, 0.019503, 0.072405, -0.114491, -0.007648, 0.044419, -0.104730, " +
        "-0.027350, -0.000140, -0.116651, 0.039899, 0.129213, 0.184843, 0.033876, " +
        "0.001316, -0.064864, -0.113707, -0.532017, -0.084218, -1.306411, -0.429991, " +
        "0.095336, 0.077865, 0.051941, 0.401426, 0.072430, 0.211732, -0.570090, " +
        "0.094864, 0.945170, -0.312719, -0.087266, -0.043904, 0.036798, 0.014729, " +
        "0.268556, 0.065193, -0.124935, -0.986886, 0.256602, -0.087266, 0.029974, " +
        "-0.240624, -0.110248, -0.286165, 0.112337, 0.021658";

    const string DEFAULT_REF_QVEL =
        "-0.006688, 0.880201, 0.067664, 0.219468, 0.849868, 0.326850, " +
        "-0.009154, -0.388420, -0.000401, -0.070586, -0.255269, -0.245577, " +
        "-0.067416, -0.212238, -0.284926, -0.186243, 0.038305, -0.086229, " +
        "0.042145, 0.066021, 0.140542, 0.167504, 0.031980, 0.901476, -0.402276, " +
        "-0.474105, 0.281611, -0.238802, -0.012699, 0.197794, 0.000000, -0.173848, " +
        "-0.139865, 0.548351, -1.134910, -0.879361, -0.950887, 0.000000, 0.170553, " +
        "-0.546109, -0.472236, 1.008224, 1.176979, 0.501484, 2.191553, 0.401938, " +
        "0.000000, -1.485441, 0.076844, 0.213452, 0.562631, 0.458877, -0.893276";

    // -------------------------------------------------------------------------
    // Model type detection
    // -------------------------------------------------------------------------

    enum ModelType { DeepMimic, AMP, Unknown }

    static ModelType DetectModelType(string filename)
    {
        if (filename.Contains("AMP-") || filename.Contains("AMP_"))
            return ModelType.AMP;
        if (filename.Contains("ArticharAMP"))
            return ModelType.AMP;
        if (filename.Contains("ArticharDeepMimic"))
            return ModelType.DeepMimic;
        if (filename.Contains("DeepMimic-"))
            return ModelType.DeepMimic;
        return ModelType.Unknown;
    }

    static ModelType InferModelType(SceneMetadata meta)
    {
        if (meta.trainingType.Equals("deepmimic", StringComparison.OrdinalIgnoreCase))
            return ModelType.DeepMimic;
        if (meta.trainingType.Contains("amp", StringComparison.OrdinalIgnoreCase))
            return ModelType.AMP;
        if (meta.environmentName.Contains("AMP", StringComparison.OrdinalIgnoreCase))
            return ModelType.AMP;
        if (meta.environmentName.Contains("DeepMimic", StringComparison.OrdinalIgnoreCase))
            return ModelType.DeepMimic;
        return ModelType.AMP;
    }

    // -------------------------------------------------------------------------
    // Menu items
    // -------------------------------------------------------------------------

    [MenuItem("Artanim/Create All Scenes")]
    static void CreateAllScenesMenu()
    {
        int created = CreateAllScenes();
        EditorUtility.DisplayDialog("Scene Creation",
            $"Created {created} scene(s) in Assets/Scenes/.", "OK");
    }

    [MenuItem("Artanim/Create All Scenes", true)]
    static bool ValidateCreateAllScenes() => Directory.Exists("Assets/onnx");

    public static void CreateAllScenesBatch()
    {
        string filter = GetCommandLineArg("--create-scene");
        int created = (filter != null) ? CreateFilteredScene(filter) : CreateAllScenes();
        Debug.Log($"{LOG_TAG} Batch: created {created} scene(s)");
        if (Application.isBatchMode)
            EditorApplication.Exit(0);
    }

    static string GetCommandLineArg(string name)
    {
        var args = System.Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == name)
                return args[i + 1];
        return null;
    }

    [MenuItem("Artanim/Create Scene from Log...")]
    static void CreateSceneFromLogMenu()
    {
        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        string defaultDir = Path.Combine(projectRoot, "logs");
        if (!Directory.Exists(defaultDir))
            defaultDir = projectRoot;

        string logDir = EditorUtility.OpenFolderPanel("Select Training Log Directory", defaultDir, "");
        if (string.IsNullOrEmpty(logDir))
            return;

        string result = CreateSceneFromLogDir(logDir);
        if (result != null)
            EditorUtility.DisplayDialog("MJCF Scene Created", result, "OK");
    }

    [MenuItem("Artanim/Fix Foot Collisions (Current Scene)")]
    static void FixFootCollisionsMenu()
    {
        int fixedCount = FixFootCollisions();
        if (fixedCount > 0)
        {
            EditorSceneManager.MarkSceneDirty(SceneManager.GetActiveScene());
            EditorUtility.DisplayDialog("Foot Collisions Fixed",
                $"Fixed {fixedCount} geom(s).", "OK");
        }
        else
        {
            EditorUtility.DisplayDialog("No Changes", "All collision settings are correct.", "OK");
        }
    }

    // -------------------------------------------------------------------------
    // Create All Scenes (batch scan of Assets/onnx/)
    // -------------------------------------------------------------------------

    static int CreateAllScenes()
    {
        string[] onnxFiles = Directory.GetFiles("Assets/onnx", "*.onnx");
        if (onnxFiles.Length == 0)
        {
            Debug.LogWarning($"{LOG_TAG} No ONNX models in Assets/onnx/");
            return 0;
        }

        Debug.Log($"{LOG_TAG} Found {onnxFiles.Length} ONNX model(s)");
        int created = 0;

        foreach (string onnxPath in onnxFiles)
        {
            string filename = Path.GetFileNameWithoutExtension(onnxPath);
            ModelType modelType = DetectModelType(filename);

            if (modelType == ModelType.Unknown)
                continue;

            string sceneName = BuildSceneName(modelType, filename);
            string scenePath = $"Assets/Scenes/{sceneName}.unity";

            if (File.Exists(scenePath))
            {
                Debug.Log($"{LOG_TAG} Exists, skipping: {scenePath}");
                continue;
            }

            string metadataJsonPath = onnxPath.Replace(".onnx", "_metadata.json");
            SceneMetadata meta = LoadMetadata(metadataJsonPath, filename, modelType);

            if (string.IsNullOrEmpty(meta.mjcfFile))
            {
                Debug.LogWarning($"{LOG_TAG} No mjcf_file in metadata for {filename} — skipping");
                continue;
            }

            if (CreateSceneFromMjcf(scenePath, onnxPath, meta, sceneName))
            {
                Debug.Log($"{LOG_TAG} Created: {scenePath}");
                created++;
            }
        }

        AssetDatabase.Refresh();
        return created;
    }

    // Create scene for a single ONNX file matching the filter string.
    static int CreateFilteredScene(string filter)
    {
        string[] onnxFiles = Directory.GetFiles("Assets/onnx", "*.onnx");
        var matching = onnxFiles
            .Where(p => Path.GetFileNameWithoutExtension(p).Contains(filter))
            .ToArray();

        if (matching.Length == 0)
        {
            Debug.LogWarning($"{LOG_TAG} No ONNX models matching '{filter}' in Assets/onnx/");
            return 0;
        }

        Debug.Log($"{LOG_TAG} Filter '{filter}' matched {matching.Length} ONNX model(s)");
        int created = 0;

        foreach (string onnxPath in matching)
        {
            string filename = Path.GetFileNameWithoutExtension(onnxPath);
            ModelType modelType = DetectModelType(filename);
            if (modelType == ModelType.Unknown) continue;

            string sceneName = BuildSceneName(modelType, filename);
            string scenePath = $"Assets/Scenes/{sceneName}.unity";

            if (File.Exists(scenePath))
            {
                Debug.Log($"{LOG_TAG} Exists, skipping: {scenePath}");
                continue;
            }

            string metadataJsonPath = onnxPath.Replace(".onnx", "_metadata.json");
            SceneMetadata meta = LoadMetadata(metadataJsonPath, filename, modelType);

            if (string.IsNullOrEmpty(meta.mjcfFile))
            {
                Debug.LogWarning($"{LOG_TAG} No mjcf_file in metadata for {filename} — skipping");
                continue;
            }

            if (CreateSceneFromMjcf(scenePath, onnxPath, meta, sceneName))
            {
                Debug.Log($"{LOG_TAG} Created: {scenePath}");
                created++;
            }
        }

        AssetDatabase.Refresh();
        return created;
    }

    // -------------------------------------------------------------------------
    // Create Scene from Log Directory
    // -------------------------------------------------------------------------

    static string CreateSceneFromLogDir(string logDir)
    {
        Debug.Log($"{LOG_TAG} Creating scene from log: {logDir}");

        SceneMetadata meta = LoadMetadataFromLogDir(logDir);
        if (meta == null)
        {
            EditorUtility.DisplayDialog("Error",
                $"Could not read training metadata from:\n{logDir}\n\n" +
                "Expected: checkpoints/*_metadata.json, env_config.json, or .hydra/config.yaml", "OK");
            return null;
        }

        if (string.IsNullOrEmpty(meta.mjcfFile))
        {
            EditorUtility.DisplayDialog("No MJCF File",
                $"Metadata for {logDir} has no mjcf_file field.\n\n" +
                "Re-export with updated export_amp_onnx.py, or add mjcf_file to the metadata JSON.", "OK");
            return null;
        }

        string experiment = meta.experiment;
        if (string.IsNullOrEmpty(experiment))
            experiment = Path.GetFileName(logDir);

        // Find or import ONNX
        string onnxAssetPath = FindOnnxAssetForExperiment(experiment);
        if (onnxAssetPath == null)
        {
            string onnxFilePath = FindOnnxFileInLogDir(logDir, experiment);
            if (onnxFilePath == null)
            {
                EditorUtility.DisplayDialog("No ONNX Model",
                    $"No ONNX model found for: {experiment}\n\n" +
                    "Run: uv run validation/export_amp_onnx.py logs/<experiment>", "OK");
                return null;
            }

            string destPath = Path.Combine("Assets", "onnx", Path.GetFileName(onnxFilePath));
            Directory.CreateDirectory(Path.GetDirectoryName(destPath));
            File.Copy(onnxFilePath, destPath, overwrite: true);

            string metaSidecar = onnxFilePath.Replace(".onnx", "_metadata.json");
            if (File.Exists(metaSidecar))
                File.Copy(metaSidecar, destPath.Replace(".onnx", "_metadata.json"), overwrite: true);

            AssetDatabase.Refresh();
            onnxAssetPath = destPath;
            Debug.Log($"{LOG_TAG} Copied ONNX to: {destPath}");
        }

        ModelType modelType = InferModelType(meta);
        string sceneName = BuildSceneName(modelType, experiment);
        string scenePath = $"Assets/Scenes/{sceneName}.unity";

        if (File.Exists(scenePath))
        {
            EditorUtility.DisplayDialog("Scene Exists",
                $"Scene already exists: {scenePath}\nDelete it first to recreate.", "OK");
            return null;
        }

        if (!CreateSceneFromMjcf(scenePath, onnxAssetPath, meta, sceneName))
            return null;

        string msg = $"Created: {scenePath}\nModel: {Path.GetFileName(onnxAssetPath)}";
        Debug.Log($"{LOG_TAG} {msg}");
        return msg;
    }

    // -------------------------------------------------------------------------
    // Core: build scene from MJCF
    // -------------------------------------------------------------------------

    static bool CreateSceneFromMjcf(string scenePath, string onnxAssetPath,
                                     SceneMetadata meta, string sceneName)
    {
        // Resolve MJCF path: metadata stores it relative to artanim_playground root
        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        string mjcfAbsPath = Path.GetFullPath(Path.Combine(projectRoot, meta.mjcfFile));

        if (!File.Exists(mjcfAbsPath))
        {
            Debug.LogError($"{LOG_TAG} MJCF file not found: {mjcfAbsPath}");
            return false;
        }

        // Create a fresh empty scene
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // Verify ONNX file exists on disk (no longer loading as ModelAsset — onnxruntime loads at runtime)
        string onnxAbsPath = Path.GetFullPath(onnxAssetPath);
        if (!File.Exists(onnxAbsPath))
        {
            Debug.LogError($"{LOG_TAG} ONNX file not found: {onnxAbsPath}");
            return false;
        }

        string onnxFilename = Path.GetFileName(onnxAssetPath);
        Debug.Log($"{LOG_TAG} ONNX: {onnxFilename}, MJCF: {mjcfAbsPath}");

        // Strip mocap target bodies from the MJCF before import.
        //
        // MuJoCo's Unity plugin uses FindObjectsOfType to discover root MjComponents,
        // which doesn't guarantee ordering. When mocap targets are present, they may be
        // enumerated before the character body, producing a compiled model with different
        // body ordering than training. Since mocap targets aren't used at inference time
        // (the controller reads reference poses from metadata), removing them eliminates
        // the ordering problem and produces a model whose character body IDs match training.
        string cleanedMjcfPath = StripMocapBodiesFromMjcf(mjcfAbsPath);
        string importPath = cleanedMjcfPath ?? mjcfAbsPath;

        // Import MJCF → full MuJoCo hierarchy (bodies, joints, actuators, sensors, floor)
        var importer = new MjImporterWithAssets();
        GameObject mjcfRoot;
        try
        {
            mjcfRoot = importer.ImportFile(importPath);
        }
        catch (Exception e)
        {
            Debug.LogError($"{LOG_TAG} MJCF import failed: {e.Message}");
            return false;
        }
        finally
        {
            // Clean up temporary MJCF
            if (cleanedMjcfPath != null && File.Exists(cleanedMjcfPath))
                File.Delete(cleanedMjcfPath);
        }

        if (mjcfRoot == null)
        {
            Debug.LogError($"{LOG_TAG} MJCF import returned null");
            return false;
        }

        Debug.Log($"{LOG_TAG} MJCF imported: {mjcfRoot.name} with {mjcfRoot.GetComponentsInChildren<MjBody>().Length} bodies");

        ReassignSharedMaterials(mjcfRoot);

        // Find root body = the MjBody that has an MjFreeJoint child
        Transform rootBody = FindRootBody(mjcfRoot.transform);
        if (rootBody == null)
        {
            Debug.LogError($"{LOG_TAG} No MjBody with MjFreeJoint found in imported hierarchy");
            return false;
        }
        Debug.Log($"{LOG_TAG} Root body: {rootBody.name}");

        // Attach ArticharController to the MJCF root (parent of both bodies and actuators)
        var ctrl = mjcfRoot.AddComponent<ArticharController>();
        ConfigureController(ctrl, onnxFilename, meta, rootBody, sceneName);

        // Skinned mesh character driven by MuJoCo ragdoll
        AddSkinnedMesh(mjcfRoot, rootBody, meta);

        // Lighting
        var lightGO = new GameObject("Directional Light");
        var light = lightGO.AddComponent<Light>();
        light.type = LightType.Directional;
        light.color = new Color(1f, 0.96f, 0.89f);
        light.intensity = 1.2f;
        lightGO.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

        // Main Camera
        var camGO = new GameObject("Main Camera");
        camGO.tag = "MainCamera";
        var cam = camGO.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.Skybox;
        cam.fieldOfView = 60f;
        camGO.transform.position = new Vector3(0f, 6f, -4f);
        camGO.transform.LookAt(Vector3.up * 0.9f);
        camGO.AddComponent<AudioListener>();

        // BirdEyeCamera for joystick models (and any other model — it's generally useful)
        bool isJoystick = meta.taskType == "joystick"
            || meta.environmentName.Contains("Joystick", StringComparison.OrdinalIgnoreCase);
        SetupBirdEyeCamera(camGO, rootBody, isJoystick ? ctrl : null);

        // Remove auto-created MjScene objects so they don't persist in the scene file.
        // MuJoCo auto-creates MjScene at runtime; saving one causes "singleton yet multiple
        // instances" errors on domain reload (play mode entry).
        foreach (var mjs in UnityEngine.Object.FindObjectsOfType<Mujoco.MjScene>())
        {
            Debug.Log($"{LOG_TAG} Removing auto-created MjScene from scene");
            UnityEngine.Object.DestroyImmediate(mjs.gameObject);
        }

        FixFootCollisions();
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene, scenePath);
        return true;
    }

    // -------------------------------------------------------------------------
    // Controller configuration
    // -------------------------------------------------------------------------

    static void ConfigureController(ArticharController ctrl,
                                     string onnxFilename,
                                     SceneMetadata meta,
                                     Transform rootBody,
                                     string sceneName)
    {
        var so = new SerializedObject(ctrl);

        // ONNX model filename (loaded by onnxruntime at runtime from Assets/onnx/)
        so.FindProperty("m_OnnxModelName").stringValue = onnxFilename;

        // Root body reference
        so.FindProperty("rootTransform").objectReferenceValue = rootBody;

        // Simulation/control parameters
        so.FindProperty("controlEveryNFrames").intValue = meta.controlEveryNFrames;
        so.FindProperty("actionScale").doubleValue = meta.actionScale;
        so.FindProperty("_nq").intValue = meta.nq;
        so.FindProperty("_nv").intValue = meta.nv;
        so.FindProperty("_nu").intValue = meta.nu;
        so.FindProperty("referenceAnimationNbKeyframes").intValue = meta.nbKeyframes;

        // Observed bodies
        var bodiesProp = so.FindProperty("observedBodiesNames");
        bodiesProp.arraySize = meta.observedBodiesNames.Length;
        for (int i = 0; i < meta.observedBodiesNames.Length; i++)
            bodiesProp.GetArrayElementAtIndex(i).stringValue = meta.observedBodiesNames[i];

        // Reference pose
        if (!string.IsNullOrEmpty(meta.refQPos))
            so.FindProperty("refQPos").stringValue = meta.refQPos;
        if (!string.IsNullOrEmpty(meta.refQVel))
            so.FindProperty("refQVel").stringValue = meta.refQVel;
        if (!string.IsNullOrEmpty(meta.defaultPose))
            so.FindProperty("defaultPose").stringValue = meta.defaultPose;

        // Zero noise, disable debug, enable ref pose reset
        so.FindProperty("observationQPosNoise").floatValue = 0f;
        so.FindProperty("observationQVelNoise").floatValue = 0f;
        so.FindProperty("resetQPosNoise").floatValue = 0f;
        so.FindProperty("resetQVelNoise").floatValue = 0f;
        so.FindProperty("printObservations").boolValue = false;
        so.FindProperty("printActions").boolValue = false;
        so.FindProperty("resetReferencePose").boolValue = true;

        // Joystick
        bool isJoystick = meta.taskType == "joystick"
            || meta.environmentName.Contains("Joystick", StringComparison.OrdinalIgnoreCase);
        if (isJoystick)
            so.FindProperty("enableJoystick").boolValue = true;

        // Commit all SerializedObject changes BEFORE AddComponent calls
        so.ApplyModifiedProperties();
        ctrl.gameObject.name = $"ArticharController_MJCF_{sceneName}";
        EditorUtility.SetDirty(ctrl);

        // Verify ONNX model name persisted
        VerifyModelReference(ctrl, onnxFilename);

        // JoystickInputUI after SerializedObject is committed
        if (isJoystick)
        {
            var joystickUI = ctrl.gameObject.AddComponent<JoystickInputUI>();
            var jso = new SerializedObject(joystickUI);
            jso.FindProperty("controller").objectReferenceValue = ctrl;
            jso.ApplyModifiedProperties();
            EditorUtility.SetDirty(joystickUI);
            Debug.Log($"{LOG_TAG} Joystick enabled for {ctrl.gameObject.name}");
        }
    }

    // -------------------------------------------------------------------------
    // Bird's-eye camera
    // -------------------------------------------------------------------------

    static void SetupBirdEyeCamera(GameObject camGO, Transform rootBody,
                                    ArticharController joystickCtrl)
    {
        var birdEye = camGO.AddComponent<BirdEyeCamera>();
        var camSO = new SerializedObject(birdEye);
        camSO.FindProperty("target").objectReferenceValue = rootBody;
        camSO.ApplyModifiedProperties();
        EditorUtility.SetDirty(birdEye);
        Debug.Log($"{LOG_TAG} BirdEyeCamera → {rootBody.name}");
    }

    // -------------------------------------------------------------------------
    // Skinned mesh
    // -------------------------------------------------------------------------

    // Skeleton prefix → FBX lookup table (Assets/Models/{prefix}/*T-Pose*.fbx)
    static readonly Dictionary<string, string> SkeletonFbxOverrides = new();

    static void AddSkinnedMesh(GameObject mjcfRoot, Transform rootBody, SceneMetadata meta)
    {
        string skeletonPrefix = DetectSkeletonPrefix(meta);
        if (string.IsNullOrEmpty(skeletonPrefix))
        {
            Debug.Log($"{LOG_TAG} No skeleton prefix detected -- skipping skinned mesh");
            return;
        }

        string fbxAssetPath = FindSkinFbx(skeletonPrefix);
        if (fbxAssetPath == null)
        {
            Debug.Log($"{LOG_TAG} No T-Pose FBX found for skeleton '{skeletonPrefix}' -- skipping skinned mesh");
            return;
        }

        var fbxAsset = AssetDatabase.LoadAssetAtPath<GameObject>(fbxAssetPath);
        if (fbxAsset == null)
        {
            Debug.LogWarning($"{LOG_TAG} Failed to load FBX: {fbxAssetPath}");
            return;
        }

        var skinInstance = (GameObject)PrefabUtility.InstantiatePrefab(fbxAsset);
        // Name matches the FBX asset (e.g. "20251029_T-Pose_MM")
        skinInstance.name = Path.GetFileNameWithoutExtension(fbxAssetPath);

        Transform skeletonRoot = FindSkeletonRoot(skinInstance.transform);
        if (skeletonRoot == null)
        {
            Debug.LogWarning($"{LOG_TAG} No skeleton root found in FBX -- skinned mesh not added");
            UnityEngine.Object.DestroyImmediate(skinInstance);
            return;
        }

        // Hide MuJoCo geom renderers so only the skinned mesh is visible
        foreach (var renderer in mjcfRoot.GetComponentsInChildren<MeshRenderer>())
            renderer.enabled = false;

        // Wire MjRagdoll2Skin to drive the FBX skeleton from MuJoCo bodies
        var mapper = mjcfRoot.AddComponent<MjRagdoll2Skin>();
        var so = new SerializedObject(mapper);
        so.FindProperty("ragdollRoot").objectReferenceValue = rootBody;
        so.FindProperty("skinSkeletonRoot").objectReferenceValue = skeletonRoot;
        so.FindProperty("ragdollPrefix").stringValue = $"{skeletonPrefix}.";
        so.FindProperty("useContainsMatch").boolValue = true;
        so.FindProperty("caseInsensitiveMatch").boolValue = true;
        so.FindProperty("trackRootPosition").boolValue = true;
        so.FindProperty("useRootPositionOffset").boolValue = true;
        so.FindProperty("trackRotations").boolValue = true;
        so.FindProperty("useRotationOffset").boolValue = true;
        so.ApplyModifiedProperties();
        EditorUtility.SetDirty(mapper);

        AddBoneRenderer(skinInstance, skeletonRoot);

        Debug.Log($"{LOG_TAG} Skinned mesh: {fbxAssetPath} (skeleton={skeletonRoot.name}, prefix={skeletonPrefix}.)");
    }

    // BoneRenderer from com.unity.animation.rigging -- draws bone wireframes in Scene/Game view
    static void AddBoneRenderer(GameObject skinInstance, Transform skeletonRoot)
    {
        var boneRendererType = Type.GetType(
            "UnityEngine.Animations.Rigging.BoneRenderer, Unity.Animation.Rigging");
        if (boneRendererType == null)
        {
            Debug.LogWarning($"{LOG_TAG} BoneRenderer type not found -- is com.unity.animation.rigging installed?");
            return;
        }

        var boneRenderer = skinInstance.AddComponent(boneRendererType);
        var so = new SerializedObject(boneRenderer);

        so.FindProperty("boneShape").intValue = 1;     // Pyramid
        so.FindProperty("drawBones").boolValue = true;
        so.FindProperty("drawTripods").boolValue = false;
        so.FindProperty("boneSize").floatValue = 1f;
        so.FindProperty("tripodSize").floatValue = 1f;
        so.FindProperty("boneColor").colorValue = new Color(0f, 0.206f, 1f, 0.5f);

        // Start from 'Hips' (real bone root), skipping the FBX container node (e.g. 'MM')
        Transform boneRoot = FindHumanoidRoot(skeletonRoot) ?? skeletonRoot;
        var bones = new List<Transform>();
        CollectBoneTransforms(boneRoot, bones);

        var transformsProp = so.FindProperty("m_Transforms");
        transformsProp.arraySize = bones.Count;
        for (int i = 0; i < bones.Count; i++)
            transformsProp.GetArrayElementAtIndex(i).objectReferenceValue = bones[i];

        so.ApplyModifiedProperties();
        EditorUtility.SetDirty(boneRenderer);
        Debug.Log($"{LOG_TAG} BoneRenderer: {bones.Count} bone transforms");
    }

    static void CollectBoneTransforms(Transform root, List<Transform> bones)
    {
        bones.Add(root);
        foreach (Transform child in root)
        {
            if (child.GetComponent<SkinnedMeshRenderer>() != null) continue;
            CollectBoneTransforms(child, bones);
        }
    }

    // FBX skeleton: container (MM/LL/Armature) → Hips → Spine → ... Skip the container.
    static Transform FindHumanoidRoot(Transform skeletonRoot)
    {
        foreach (Transform child in skeletonRoot)
            if (child.name.Contains("Hips", StringComparison.OrdinalIgnoreCase))
                return child;
        return null;
    }

    static string DetectSkeletonPrefix(SceneMetadata meta)
    {
        // From MJCF path: ".../MM/..." or ".../LL/..."
        if (!string.IsNullOrEmpty(meta.mjcfFile))
        {
            if (meta.mjcfFile.Contains("/MM/")) return "MM";
            if (meta.mjcfFile.Contains("/LL/")) return "LL";
            if (meta.mjcfFile.Contains("/CMU/")) return "CMU";
        }

        // From observed bodies: "MM.Hips" → "MM"
        if (meta.observedBodiesNames != null && meta.observedBodiesNames.Length > 0)
        {
            int dot = meta.observedBodiesNames[0].IndexOf('.');
            if (dot > 0) return meta.observedBodiesNames[0].Substring(0, dot);
        }

        return null;
    }

    static string FindSkinFbx(string skeletonPrefix)
    {
        if (SkeletonFbxOverrides.TryGetValue(skeletonPrefix, out string overridePath))
            return overridePath;

        string modelsDir = $"Assets/Models/{skeletonPrefix}";
        if (!Directory.Exists(modelsDir)) return null;

        // Prefer T-Pose FBX
        foreach (string f in Directory.GetFiles(modelsDir, "*.fbx"))
            if (Path.GetFileName(f).Contains("T-Pose", StringComparison.OrdinalIgnoreCase))
                return f;

        // Fallback: any FBX
        string[] allFbx = Directory.GetFiles(modelsDir, "*.fbx");
        return allFbx.Length > 0 ? allFbx[0] : null;
    }

    static Transform FindSkeletonRoot(Transform fbxRoot)
    {
        // Look for common skeleton root names
        foreach (Transform child in fbxRoot)
            if (child.name.Equals("Armature", StringComparison.OrdinalIgnoreCase))
                return child;

        // Fallback: first child with subtree (skip mesh objects)
        foreach (Transform child in fbxRoot)
            if (child.childCount > 0 && child.GetComponent<SkinnedMeshRenderer>() == null)
                return child;

        return fbxRoot;
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    /// Strip all mocap="true" body elements from an MJCF XML file.
    /// Returns the path to a temp file with mocap bodies removed, or null on failure.
    /// Mocap targets aren't used at inference time and their presence in the compiled
    /// model changes body ordering vs training, causing NN-amplified divergence.
    internal static string StripMocapBodiesFromMjcf(string mjcfPath)
    {
        try
        {
            var doc = new System.Xml.XmlDocument();
            doc.Load(mjcfPath);

            // Find and remove all <body mocap="true"> elements under worldbody
            var worldbody = doc.SelectSingleNode("//worldbody");
            if (worldbody == null) return null;

            var mocapBodies = worldbody.SelectNodes("body[@mocap='true']");
            int removed = 0;
            if (mocapBodies != null)
            {
                foreach (System.Xml.XmlNode body in mocapBodies)
                {
                    worldbody.RemoveChild(body);
                    removed++;
                }
            }

            if (removed == 0)
            {
                Debug.Log($"{LOG_TAG} No mocap bodies found in MJCF — using original");
                return null;
            }

            // Also remove any equality constraints referencing mocap bodies (weld, etc.)
            var equality = doc.SelectSingleNode("//equality");
            if (equality != null)
            {
                var toRemove = new List<System.Xml.XmlNode>();
                foreach (System.Xml.XmlNode child in equality.ChildNodes)
                {
                    if (child.Attributes?["body2"] != null &&
                        child.Attributes["body2"].Value.Contains("_target"))
                        toRemove.Add(child);
                }
                foreach (var node in toRemove)
                    equality.RemoveChild(node);
                Debug.Log($"{LOG_TAG} Removed {toRemove.Count} equality constraints referencing mocap targets");
            }

            // Strip mpos/mquat from keyframes (they reference the removed mocap bodies)
            var keyframes = doc.SelectNodes("//key");
            if (keyframes != null)
            {
                foreach (System.Xml.XmlNode kf in keyframes)
                {
                    var mpos = kf.Attributes?["mpos"];
                    if (mpos != null) kf.Attributes.Remove(mpos);
                    var mquat = kf.Attributes?["mquat"];
                    if (mquat != null) kf.Attributes.Remove(mquat);
                }
            }

            string tempPath = Path.Combine(Path.GetTempPath(),
                $"mjcf_stripped_{Path.GetFileName(mjcfPath)}");
            doc.Save(tempPath);
            Debug.Log($"{LOG_TAG} Stripped {removed} mocap bodies → {tempPath}");
            return tempPath;
        }
        catch (Exception e)
        {
            Debug.LogWarning($"{LOG_TAG} Failed to strip mocap bodies: {e.Message}");
            return null;
        }
    }

    // Find the first MjBody that has an MjFreeJoint component
    static Transform FindRootBody(Transform parent)
    {
        foreach (Transform child in parent)
        {
            var body = child.GetComponent<MjBody>();
            if (body != null && child.GetComponentInChildren<MjFreeJoint>() != null)
                return child;
        }
        // Deeper search if not a direct child
        var freeJoint = parent.GetComponentInChildren<MjFreeJoint>();
        if (freeJoint != null)
        {
            var parentBody = freeJoint.GetComponentInParent<MjBody>();
            if (parentBody != null)
                return parentBody.transform;
        }
        return null;
    }

    static void VerifyModelReference(ArticharController ctrl, string onnxFilename)
    {
        var so = new SerializedObject(ctrl);
        var prop = so.FindProperty("m_OnnxModelName");
        if (!string.IsNullOrEmpty(prop.stringValue))
        {
            Debug.Log($"{LOG_TAG} m_OnnxModelName OK: {prop.stringValue}");
            return;
        }

        Debug.LogWarning($"{LOG_TAG} m_OnnxModelName empty after ApplyModifiedProperties — reflection fallback");
        var field = typeof(ArticharController).GetField("m_OnnxModelName",
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
        if (field != null)
        {
            field.SetValue(ctrl, onnxFilename);
            EditorUtility.SetDirty(ctrl);
            so.Update();
            if (!string.IsNullOrEmpty(so.FindProperty("m_OnnxModelName").stringValue))
                Debug.Log($"{LOG_TAG} m_OnnxModelName set via reflection: {onnxFilename}");
            else
                Debug.LogError($"{LOG_TAG} m_OnnxModelName STILL empty after reflection fallback");
        }
    }

    // Scene naming: produces "AMP-{name}" or "DeepMimic-{name}" to match
    // TestAMPMotion.cs discovery (expects AMP*.unity and DeepMimic-*.unity)
    static string BuildSceneName(ModelType modelType, string filename)
    {
        if (modelType == ModelType.AMP)
        {
            int ampIdx = filename.IndexOf("AMP-");
            if (ampIdx >= 0)
                return filename.Substring(ampIdx);

            string name = filename;
            if (name.Length > 16 && name[8] == '-' && char.IsDigit(name[0]))
                name = name.Substring(16);
            name = name.Replace("ArticharAMPImitationFlatTerrain-", "")
                        .Replace("ArticharAMPJoystickFlatTerrain-", "");
            return $"AMP_{name}";
        }

        if (modelType == ModelType.DeepMimic)
        {
            int dmIdx = filename.IndexOf("DeepMimic-");
            if (dmIdx >= 0)
                return filename.Substring(dmIdx);

            string walkStyle = ExtractDeepMimicWalkStyle(filename);
            return $"DeepMimic-{walkStyle}";
        }

        return filename;
    }

    static string ExtractDeepMimicWalkStyle(string modelName)
    {
        string marker = "ArticharDeepMimicImitationFlatTerrain-";
        int idx = modelName.IndexOf(marker);
        if (idx < 0) return modelName;
        string rest = modelName.Substring(idx + marker.Length);
        string[] parts = rest.Split('-');
        return parts.Length > 0 ? parts[0] : rest;
    }

    // -------------------------------------------------------------------------
    // Metadata loading
    // -------------------------------------------------------------------------

    static SceneMetadata LoadMetadata(string metadataJsonAssetPath, string filename,
                                       ModelType modelType = ModelType.AMP)
    {
        var meta = new SceneMetadata { experiment = filename };

        if (File.Exists(metadataJsonAssetPath))
        {
            ParseMetadataJson(metadataJsonAssetPath, meta);
            // Fill required string fields the JSON didn't set (e.g. defaultPose)
            // without overriding numeric values already set from JSON
            FillStringDefaults(meta);
            return meta;
        }

        if (filename.Contains("Joystick", StringComparison.OrdinalIgnoreCase))
            meta.taskType = "joystick";

        ApplyDefaults(meta, modelType);
        return meta;
    }

    static SceneMetadata LoadMetadataFromLogDir(string logDir)
    {
        var meta = new SceneMetadata { experiment = Path.GetFileName(logDir) };
        bool found = false;

        string ckptDir = Path.Combine(logDir, "checkpoints");

        // Priority 1: *_metadata.json in checkpoints/
        if (Directory.Exists(ckptDir))
        {
            var metaFiles = Directory.GetFiles(ckptDir, "*_metadata.json");
            if (metaFiles.Length > 0)
            {
                ParseMetadataJson(metaFiles[0], meta);
                found = true;
            }
        }

        // Priority 2: env_config.json
        if (!found && Directory.Exists(ckptDir))
        {
            string envConfig = Path.Combine(ckptDir, "env_config.json");
            if (File.Exists(envConfig))
            {
                ParseEnvConfigJson(envConfig, meta);
                found = true;
            }
        }

        // Priority 3: Hydra config (can extract mjcf_file)
        if (!found)
        {
            string hydraPath = Path.Combine(logDir, ".hydra", "config.yaml");
            if (!File.Exists(hydraPath))
                hydraPath = Path.Combine(ckptDir ?? logDir, "hydra_config.yaml");
            if (File.Exists(hydraPath))
            {
                ParseHydraYaml(hydraPath, meta);
                found = true;
            }
        }

        if (!found) return null;

        ModelType inferredType = InferModelType(meta);
        ApplyDefaults(meta, inferredType);

        return meta;
    }

    // Handles both export_amp_onnx.py (flat) and utils.py (nested) metadata formats
    static void ParseMetadataJson(string path, SceneMetadata meta)
    {
        try
        {
            string json = File.ReadAllText(path);
            var data = JsonParser.Deserialize(json) as Dictionary<string, object>;
            if (data == null) return;

            if (data.TryGetValue("training_type", out var tt)) meta.trainingType = tt.ToString();
            if (data.TryGetValue("task_type", out var taskType)) meta.taskType = taskType.ToString();
            if (data.TryGetValue("environment_name", out var en)) meta.environmentName = en.ToString();
            if (data.TryGetValue("experiment", out var exp)) meta.experiment = exp.ToString();
            if (data.TryGetValue("mjcf_file", out var mf)) meta.mjcfFile = mf.ToString();
            if (data.TryGetValue("action_scale", out var asc))
                meta.actionScale = Convert.ToDouble(asc);

            // Flat format (export_amp_onnx.py sidecar)
            if (data.TryGetValue("control_every_n_frames", out var cef))
                meta.controlEveryNFrames = Convert.ToInt32(cef);
            if (data.TryGetValue("nq", out var nq)) meta.nq = Convert.ToInt32(nq);
            if (data.TryGetValue("nv", out var nv)) meta.nv = Convert.ToInt32(nv);
            if (data.TryGetValue("nu", out var nu)) meta.nu = Convert.ToInt32(nu);
            if (data.TryGetValue("ref_nb_keyframes", out var kf))
                meta.nbKeyframes = Convert.ToInt32(kf);
            else if (data.TryGetValue("nb_ref_data", out var nrd))
                meta.nbKeyframes = Convert.ToInt32(nrd);
            if (data.TryGetValue("ref_qpos", out var rqp)) meta.refQPos = rqp.ToString();
            if (data.TryGetValue("ref_qvel", out var rqv)) meta.refQVel = rqv.ToString();
            if (data.TryGetValue("default_pose", out var dp)) meta.defaultPose = dp.ToString();
            if (data.TryGetValue("observed_bodies_names", out var obs) && obs is List<object> obsList)
                meta.observedBodiesNames = obsList.Select(o => o.ToString()).ToArray();

            // Nested format (utils.py generate_unity_controller)
            if (data.TryGetValue("n_substeps", out var ns))
                meta.controlEveryNFrames = Convert.ToInt32(ns);
            if (data.TryGetValue("model_dimensions", out var dims) && dims is Dictionary<string, object> dd)
            {
                if (dd.TryGetValue("nq", out var mnq)) meta.nq = Convert.ToInt32(mnq);
                if (dd.TryGetValue("nv", out var mnv)) meta.nv = Convert.ToInt32(mnv);
                if (dd.TryGetValue("nu", out var mnu)) meta.nu = Convert.ToInt32(mnu);
            }
            if (data.TryGetValue("end_effector_bodies_names", out var ee) && ee is List<object> eeList)
                meta.observedBodiesNames = eeList.Select(o => o.ToString()).ToArray();

            Debug.Log($"{LOG_TAG} Loaded metadata: {path} (mjcf={meta.mjcfFile})");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"{LOG_TAG} Failed to parse metadata JSON: {path}\n{e.Message}");
        }
    }

    static void ParseEnvConfigJson(string path, SceneMetadata meta)
    {
        try
        {
            string json = File.ReadAllText(path);
            var data = JsonParser.Deserialize(json) as Dictionary<string, object>;
            if (data == null) return;

            if (data.TryGetValue("action_scale", out var asc))
                meta.actionScale = Convert.ToDouble(asc);
            if (data.TryGetValue("ctrl_dt", out var ctrlDt) && data.TryGetValue("sim_dt", out var simDt))
            {
                double ctrl = Convert.ToDouble(ctrlDt);
                double sim = Convert.ToDouble(simDt);
                if (sim > 0) meta.controlEveryNFrames = (int)Math.Round(ctrl / sim);
            }

            Debug.Log($"{LOG_TAG} Loaded env_config: {path}");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"{LOG_TAG} Failed to parse env_config: {path}\n{e.Message}");
        }
    }

    // Line-based YAML parsing for Hydra configs — extracts mjcf_file and key params
    static void ParseHydraYaml(string path, SceneMetadata meta)
    {
        try
        {
            string[] lines = File.ReadAllLines(path);
            foreach (string line in lines)
            {
                string trimmed = line.Trim();
                if (TryYaml(trimmed, "mjcf_file:", out string val))
                {
                    // Take the last mjcf_file encountered (motion overrides env)
                    meta.mjcfFile = val;
                }
                else if (TryYaml(trimmed, "action_scale:", out val))
                    meta.actionScale = double.Parse(val, CultureInfo.InvariantCulture);
                else if (TryYaml(trimmed, "ctrl_dt:", out val))
                    meta.controlEveryNFrames = (int)Math.Round(
                        double.Parse(val, CultureInfo.InvariantCulture) / 0.008);
                else if (TryYaml(trimmed, "name:", out val))
                {
                    if (val.Contains("Artichar"))
                        meta.environmentName = val;
                }
            }
            Debug.Log($"{LOG_TAG} Parsed hydra: {path} (mjcf={meta.mjcfFile})");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"{LOG_TAG} Failed to parse hydra YAML: {path}\n{e.Message}");
        }
    }

    static bool TryYaml(string line, string key, out string value)
    {
        value = null;
        if (!line.StartsWith(key)) return false;
        value = line.Substring(key.Length).Trim().Trim('\'', '"');
        return !string.IsNullOrEmpty(value);
    }

    // Fill string fields that are required at runtime but may be absent from metadata
    static void FillStringDefaults(SceneMetadata meta)
    {
        if (string.IsNullOrEmpty(meta.refQPos)) meta.refQPos = DEFAULT_REF_QPOS;
        if (string.IsNullOrEmpty(meta.refQVel)) meta.refQVel = DEFAULT_REF_QVEL;
        if (string.IsNullOrEmpty(meta.defaultPose)) meta.defaultPose = DEFAULT_POSE;
    }

    // Full defaults for cases without JSON metadata (Hydra YAML or no config at all)
    static void ApplyDefaults(SceneMetadata meta, ModelType modelType)
    {
        FillStringDefaults(meta);

        if (modelType == ModelType.DeepMimic)
        {
            meta.controlEveryNFrames = 4;
            meta.actionScale = 1.0;
        }
        else
        {
            meta.nbKeyframes = 460;
        }
    }

    // -------------------------------------------------------------------------
    // ONNX file lookup
    // -------------------------------------------------------------------------

    static string FindOnnxAssetForExperiment(string experiment)
    {
        string onnxDir = "Assets/onnx";
        if (!Directory.Exists(onnxDir))
            return null;
        foreach (string path in Directory.GetFiles(onnxDir, "*.onnx"))
        {
            if (Path.GetFileNameWithoutExtension(path).Contains(experiment))
                return path;
        }
        return null;
    }

    static string FindOnnxFileInLogDir(string logDir, string experiment)
    {
        string ckptDir = Path.Combine(logDir, "checkpoints");
        if (Directory.Exists(ckptDir))
        {
            foreach (string f in Directory.GetFiles(ckptDir, "*.onnx"))
                return f;
        }

        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        string onnxDir = Path.Combine(projectRoot, "Assets", "onnx");
        if (Directory.Exists(onnxDir))
        {
            foreach (string f in Directory.GetFiles(onnxDir, "*.onnx"))
                if (Path.GetFileNameWithoutExtension(f).Contains(experiment)) return f;
        }

        string parentOnnx = Path.Combine(Path.GetFullPath(Path.Combine(logDir, "..")),
            "unity_physics_controller", "Assets", "onnx");
        if (Directory.Exists(parentOnnx))
        {
            foreach (string f in Directory.GetFiles(parentOnnx, "*.onnx"))
                if (Path.GetFileNameWithoutExtension(f).Contains(experiment)) return f;
        }

        return null;
    }

    // -------------------------------------------------------------------------
    // Shared material reassignment
    // -------------------------------------------------------------------------

    // Replace per-import materials (created in gitignored Assets/Local/MjImports/)
    // with shared, tracked equivalents from Assets/Materials/MjShared/. Match is
    // by Material.name ("body", "groundplane"); other materials are left alone.
    //
    // Self-healing: if a shared material is missing (e.g. fresh checkout where
    // Assets/Materials/MjShared/ wasn't committed yet, or someone deleted it),
    // promote the first per-import equivalent we encounter into the shared path
    // by copying the asset. This guarantees the saved scene's material GUIDs
    // (which already point at the shared paths in 48+ committed scenes) resolve
    // on every machine, instead of dangling to a gitignored Local/ asset.
    static void ReassignSharedMaterials(GameObject mjcfRoot)
    {
        Material bodyMat = AssetDatabase.LoadAssetAtPath<Material>(SHARED_BODY_MAT_PATH);
        Material groundMat = AssetDatabase.LoadAssetAtPath<Material>(SHARED_GROUNDPLANE_MAT_PATH);

        bool needBody = bodyMat == null;
        bool needGround = groundMat == null;
        bool createdAny = false;

        if (needBody || needGround)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(SHARED_BODY_MAT_PATH));

            foreach (var renderer in mjcfRoot.GetComponentsInChildren<Renderer>(includeInactive: true))
            {
                if (!needBody && !needGround) break;
                foreach (var m in renderer.sharedMaterials)
                {
                    if (m == null) continue;
                    string mpath = AssetDatabase.GetAssetPath(m);
                    if (string.IsNullOrEmpty(mpath)) continue;
                    if (needBody && m.name == "body")
                    {
                        if (AssetDatabase.CopyAsset(mpath, SHARED_BODY_MAT_PATH))
                        {
                            Debug.Log($"{LOG_TAG} Promoted per-import 'body.mat' → {SHARED_BODY_MAT_PATH}");
                            needBody = false;
                            createdAny = true;
                        }
                    }
                    else if (needGround && m.name == "groundplane")
                    {
                        if (AssetDatabase.CopyAsset(mpath, SHARED_GROUNDPLANE_MAT_PATH))
                        {
                            Debug.Log($"{LOG_TAG} Promoted per-import 'groundplane.mat' → {SHARED_GROUNDPLANE_MAT_PATH}");
                            needGround = false;
                            createdAny = true;
                        }
                    }
                }
            }

            if (createdAny)
            {
                AssetDatabase.SaveAssets();
                AssetDatabase.Refresh();
                bodyMat = AssetDatabase.LoadAssetAtPath<Material>(SHARED_BODY_MAT_PATH);
                groundMat = AssetDatabase.LoadAssetAtPath<Material>(SHARED_GROUNDPLANE_MAT_PATH);
            }
        }

        if (bodyMat == null && groundMat == null)
        {
            Debug.LogWarning($"{LOG_TAG} Shared materials missing and no per-import source found — leaving materials in place");
            return;
        }

        int swapped = 0;
        foreach (var renderer in mjcfRoot.GetComponentsInChildren<Renderer>(includeInactive: true))
        {
            var mats = renderer.sharedMaterials;
            bool changed = false;
            for (int i = 0; i < mats.Length; i++)
            {
                if (mats[i] == null) continue;
                string name = mats[i].name;
                if (bodyMat != null && name == "body" && mats[i] != bodyMat)
                {
                    mats[i] = bodyMat;
                    changed = true;
                    swapped++;
                }
                else if (groundMat != null && name == "groundplane" && mats[i] != groundMat)
                {
                    mats[i] = groundMat;
                    changed = true;
                    swapped++;
                }
            }
            if (changed)
            {
                renderer.sharedMaterials = mats;
                EditorUtility.SetDirty(renderer);
            }
        }

        Debug.Log($"{LOG_TAG} ReassignSharedMaterials: swapped {swapped} material slot(s) → MjShared/");
    }

    // -------------------------------------------------------------------------
    // Foot/floor collision filtering
    // -------------------------------------------------------------------------

    static int FixFootCollisions()
    {
        var allGeoms = UnityEngine.Object.FindObjectsByType<MjGeom>(FindObjectsSortMode.None);
        int fixedCount = 0;

        foreach (var geom in allGeoms)
        {
            var so = new SerializedObject(geom);
            var contypeProp = so.FindProperty("Settings.Filtering.Contype");
            var conaffinityProp = so.FindProperty("Settings.Filtering.Conaffinity");
            var condimProp = so.FindProperty("Settings.Solver.ConDim");
            if (contypeProp == null || conaffinityProp == null || condimProp == null)
                continue;

            bool shouldContact = IsContactGeom(geom);
            int targetContype = shouldContact ? 1 : 0;
            int targetConaffinity = shouldContact ? 1 : 0;
            int targetCondim = shouldContact ? 3 : 1;

            if (contypeProp.intValue != targetContype
                || conaffinityProp.intValue != targetConaffinity
                || condimProp.intValue != targetCondim)
            {
                contypeProp.intValue = targetContype;
                conaffinityProp.intValue = targetConaffinity;
                condimProp.intValue = targetCondim;
                so.ApplyModifiedProperties();
                EditorUtility.SetDirty(geom);
                fixedCount++;
            }
        }

        Debug.Log($"{LOG_TAG} FixFootCollisions: checked {allGeoms.Length} geoms, fixed {fixedCount}");
        return fixedCount;
    }

    static bool IsContactGeom(MjGeom geom)
    {
        string name = geom.gameObject.name.ToLower();
        if (name.Contains("floor")) return true;

        foreach (string bodyName in ContactBodyNames)
            if (name.Contains(bodyName.ToLower())) return true;

        var parentBody = geom.GetComponentInParent<MjBody>();
        if (parentBody != null)
        {
            string parentName = parentBody.gameObject.name.ToLower();
            foreach (string bodyName in ContactBodyNames)
                if (parentName.Contains(bodyName.ToLower())) return true;
        }

        return false;
    }

    // -------------------------------------------------------------------------
    // Minimal JSON parser (no external dependencies in Unity Editor)
    // -------------------------------------------------------------------------

    static class JsonParser
    {
        public static object Deserialize(string json) =>
            ParseValue(json.Trim(), 0, out _);

        static object ParseValue(string json, int pos, out int endPos)
        {
            endPos = pos;
            if (pos >= json.Length) return null;
            char c = json[pos];
            if (c == '{') return ParseObject(json, pos, out endPos);
            if (c == '[') return ParseArray(json, pos, out endPos);
            if (c == '"') return ParseString(json, pos, out endPos);
            if (c == 't' || c == 'f') return ParseBool(json, pos, out endPos);
            if (c == 'n') { endPos = pos + 4; return null; }
            return ParseNumber(json, pos, out endPos);
        }

        static Dictionary<string, object> ParseObject(string json, int pos, out int endPos)
        {
            var dict = new Dictionary<string, object>();
            pos = Skip(json, pos + 1);
            while (pos < json.Length && json[pos] != '}')
            {
                string key = (string)ParseString(json, pos, out pos);
                pos = Skip(json, pos);
                pos = Skip(json, pos + 1); // skip ':'
                object val = ParseValue(json, pos, out pos);
                dict[key] = val;
                pos = Skip(json, pos);
                if (pos < json.Length && json[pos] == ',') pos++;
                pos = Skip(json, pos);
            }
            endPos = pos < json.Length ? pos + 1 : pos;
            return dict;
        }

        static List<object> ParseArray(string json, int pos, out int endPos)
        {
            var list = new List<object>();
            pos = Skip(json, pos + 1);
            while (pos < json.Length && json[pos] != ']')
            {
                list.Add(ParseValue(json, pos, out pos));
                pos = Skip(json, pos);
                if (pos < json.Length && json[pos] == ',') pos++;
                pos = Skip(json, pos);
            }
            endPos = pos < json.Length ? pos + 1 : pos;
            return list;
        }

        static string ParseString(string json, int pos, out int endPos)
        {
            pos++;
            int start = pos;
            while (pos < json.Length)
            {
                if (json[pos] == '\\') { pos += 2; continue; }
                if (json[pos] == '"') break;
                pos++;
            }
            endPos = pos + 1;
            return json.Substring(start, pos - start);
        }

        static object ParseNumber(string json, int pos, out int endPos)
        {
            int start = pos;
            bool isFloat = false;
            if (pos < json.Length && json[pos] == '-') pos++;
            while (pos < json.Length && (char.IsDigit(json[pos]) || "eE.+-".IndexOf(json[pos]) >= 0))
            {
                if (".eE".IndexOf(json[pos]) >= 0) isFloat = true;
                pos++;
            }
            endPos = pos;
            string s = json.Substring(start, pos - start);
            return isFloat
                ? (object)double.Parse(s, CultureInfo.InvariantCulture)
                : (object)long.Parse(s, CultureInfo.InvariantCulture);
        }

        static object ParseBool(string json, int pos, out int endPos)
        {
            if (json.Substring(pos, 4) == "true") { endPos = pos + 4; return true; }
            endPos = pos + 5; return false;
        }

        static int Skip(string json, int pos)
        {
            while (pos < json.Length && char.IsWhiteSpace(json[pos])) pos++;
            return pos;
        }
    }
}
