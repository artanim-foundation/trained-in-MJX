// Stair-climbing scene for the Unity -> MJCF -> MJX training test.
// Pipeline, commands and every export issue/fix: docs/unity_mjcf_stairs_pipeline.md
//
// The scene is the plugin import of ONE MJCF, written by fbx2mj_mink.py from the stair
// clip FBX with the stair prop (--props <dataset>/MM/Stairs_MM/stairs.xml):
// character + stairs + floor. fbx2mj writes it in a form the plugin round-trips (explicit
// actuator kv and forcerange), so nothing is repaired here and the export is the MJCF
// of whatever the scene holds: the imported stair MjGeoms can be moved/edited, and any
// GameObject given an MjGeom (hand-built environment) is exported with them.
// The MM skinned mesh playing the stair clip (Generic, exact world placement) is added as
// a visual reference only; it has no MjComponent so it is not exported.
//
// Frames: FBX/Blender world (Z-up) -> Unity (x, z, y) -> MJCF export (x, z, y) again,
// so the export is in the same frame as the fbx2mj MJCF / CSV (world frame).
//
// Flow:
//   1. Import the stair clip FBX as a looping Generic clip
//   2. New scene; plugin-import the MJCF (mocap IK targets stripped); raw names on export
//   3. REF skinned mesh + AnimatorController, ArticharController (reference control, no
//      policy: Assets/ReferenceControl/*.json from mjcf_tools/reference_control.py (write_unity_table)), light, camera
//   4. Save scene
//
// Menu:
//   Artanim → Create Stairs Scene
//   Artanim → Export Stairs Scene MJCF...
//
// Batch:
//   Unity -batchmode -nographics -executeMethod CreateStairsScene.CreateBatch [--clip 20260216_StairsCycleUp_LL] -quit
//   Unity -batchmode -nographics -executeMethod CreateStairsScene.ExportMjcfBatch [--clip ...] [--mjcf-out <file.xml>] -quit
// --clip <date>_<motion>_<rig> (default 20251105_StairsCycleUp_MM): scene Stairs-<rig>-<motion>,
// MJCF <dataset>/<rig>/<clip>_mink.xml, table Assets/ReferenceControl/<clip>.json. The menu uses the default.

using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Xml;
using Mujoco;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class CreateStairsScene
{
    const string LOG_TAG = "[StairsScene]";

    // Clip = "<date>_<motion>_<rig>" (FBX in animations/Runtime/<rig>/), --clip in batch mode.
    // Every input / output path derives from it (the default is the first stairs scene).
    const string DEFAULT_CLIP = "20251105_StairsCycleUp_MM";
    // Inputs: animations/ is the ch.artanim.walkinganimations local package
    const string PACKAGE = "Packages/ch.artanim.walkinganimations/Runtime";
    // T-pose FBX of each rig: the REF skinned mesh (the one fbx2mj built the rig from)
    static readonly Dictionary<string, string> SKIN_FBX = new Dictionary<string, string> {
        { "MM", PACKAGE + "/MM/20251029_T-Pose_MM.fbx" },
        { "LL", PACKAGE + "/LL/20251022_T-Pose_LL.fbx" },
    };
    const string DATASET = "mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim";  // relative to the repo root

    static string _clip = DEFAULT_CLIP;
    static string Rig => _clip.Substring(_clip.LastIndexOf('_') + 1);
    static string Motion => _clip.Split('_')[1];
    static string CLIP_FBX => $"{PACKAGE}/{Rig}/{_clip}.fbx";
    static string CONTROLLER_PATH => $"{PACKAGE}/{Rig}.AnimControllers/{_clip}.controller";
    static string STAIRS_MATERIAL_PATH => $"Assets/ReferenceControl/stairs_{Rig}.mat";
    static string CHARACTER_MJCF => $"{DATASET}/{Rig}/{_clip}_mink.xml";

    // Outputs
    static string SCENE_PATH => $"Assets/Scenes/Stairs-{Rig}-{Motion}.unity";
    static string DEFAULT_MJCF_OUT => $"{DATASET}/{Rig}/{_clip}_unity.xml";
    // mjcf_tools/reference_control.py (write_unity_table) output: reference + feedforward + feedback table
    static string REFERENCE_CONTROL => $"Assets/ReferenceControl/{_clip}.json";

    const string STAIRS_PREFIX = "stairs_";   // stair geom names in Stairs_<rig>/stairs.xml
    static readonly Color STAIRS_COLOR = new Color(0.72f, 0.60f, 0.46f);
    // The plugin's imported material renders magenta under URP: own Lit materials for the
    // simulated rig (blue, so it stands out against the white REF mesh) and the floor.
    const string RIG_MATERIAL_PATH = "Assets/ReferenceControl/rig.mat";
    const string FLOOR_MATERIAL_PATH = "Assets/ReferenceControl/floor.mat";
    static readonly Color RIG_COLOR = new Color(0.25f, 0.45f, 0.85f);
    static readonly Color FLOOR_COLOR = new Color(0.55f, 0.57f, 0.60f);

    static string RepoRoot => Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));

    // -------------------------------------------------------------------------
    // Entry points

    [MenuItem("Artanim/Create Stairs Scene")]
    public static void CreateMenu() => Create();

    public static void CreateBatch()
    {
        _clip = GetCommandLineArg("--clip") ?? DEFAULT_CLIP;
        if (!Create())
            EditorApplication.Exit(1);
    }

    [MenuItem("Artanim/Export Stairs Scene MJCF...")]
    static void ExportMjcfMenu()
    {
        string path = EditorUtility.SaveFilePanel("Save MJCF", Path.GetDirectoryName(Path.Combine(RepoRoot, DEFAULT_MJCF_OUT)),
                                                  Path.GetFileName(DEFAULT_MJCF_OUT), "xml");
        if (!string.IsNullOrEmpty(path))
            ExportMjcf(path);
    }

    public static void ExportMjcfBatch()
    {
        _clip = GetCommandLineArg("--clip") ?? DEFAULT_CLIP;
        string path = GetCommandLineArg("--mjcf-out") ?? Path.Combine(RepoRoot, DEFAULT_MJCF_OUT);
        EditorSceneManager.OpenScene(SCENE_PATH);
        ExportMjcf(path);
    }

    // -------------------------------------------------------------------------
    // Scene creation

    static bool Create()
    {
        var clip = ImportLoopingClip();
        if (clip == null) return false;

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var root = ImportMjcf();
        if (root == null) return false;
        var stairs = StyleStairs(root);
        StyleRigAndFloor(root);
        if (stairs.Count == 0)
        {
            Debug.LogError($"{LOG_TAG} No '{STAIRS_PREFIX}*' geom in {CHARACTER_MJCF} — regenerate it with fbx2mj_mink.py --props {DATASET}/{Rig}/Stairs_{Rig}/stairs.xml");
            return false;
        }
        if (BuildReferenceMesh(clip) == null) return false;
        AddReferenceController(root);
        AddLightAndCamera(stairs);

        // MjScene is a runtime singleton; a saved one breaks play mode (see CreateScenesFromMjcf).
        foreach (var mjs in UnityEngine.Object.FindObjectsByType<MjScene>(FindObjectsSortMode.None))
            UnityEngine.Object.DestroyImmediate(mjs.gameObject);

        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene, SCENE_PATH);
        AssetDatabase.SaveAssets();
        Debug.Log($"{LOG_TAG} Saved {SCENE_PATH}");
        return true;
    }

    // Generic (not Humanoid like the walk cycles) so bones replay the exact captured
    // world positions — Humanoid retargeting would move the feet relative to the stair.
    static AnimationClip ImportLoopingClip()
    {
        var importer = AssetImporter.GetAtPath(CLIP_FBX) as ModelImporter;
        if (importer == null)
        {
            Debug.LogError($"{LOG_TAG} {CLIP_FBX} not found");
            return null;
        }
        if (importer.animationType != ModelImporterAnimationType.Generic
            || importer.clipAnimations.Length == 0 || !importer.clipAnimations[0].loopTime)
        {
            importer.animationType = ModelImporterAnimationType.Generic;
            var clips = importer.defaultClipAnimations;
            foreach (var c in clips) c.loopTime = true;
            importer.clipAnimations = clips;
            importer.SaveAndReimport();
        }
        var clip = AssetDatabase.LoadAllAssetsAtPath(CLIP_FBX).OfType<AnimationClip>()
            .FirstOrDefault(c => !c.name.StartsWith("__preview__"));
        Debug.Log($"{LOG_TAG} Clip '{clip?.name}' ({clip?.length:F2}s, loop={clip?.isLooping})");
        return clip;
    }

    // Plugin import of the fbx2mj MJCF: character + stairs + floor. Mocap target bodies
    // are stripped (they are IK targets, not part of the character, and break body ordering).
    static GameObject ImportMjcf()
    {
        string mjcfPath = Path.Combine(RepoRoot, CHARACTER_MJCF);
        if (!File.Exists(mjcfPath))
        {
            Debug.LogError($"{LOG_TAG} {mjcfPath} not found — run fbx2mj_mink.py --props ... on the stair clip");
            return null;
        }
        string stripped = CreateScenesFromMjcf.StripMocapBodiesFromMjcf(mjcfPath);
        GameObject root;
        try
        {
            root = new MjImporterWithAssets().ImportFile(stripped ?? mjcfPath);
        }
        finally
        {
            if (stripped != null && File.Exists(stripped)) File.Delete(stripped);
        }
        if (root == null)
        {
            Debug.LogError($"{LOG_TAG} MJCF import failed: {mjcfPath}");
            return null;
        }

        // Export with the MJCF names (default appends _<index> to every element),
        // the training env looks bodies, sites, geoms and sensors up by name.
        var settings = UnityEngine.Object.FindFirstObjectByType<MjGlobalSettings>();
        if (settings == null)
            settings = new GameObject("MjGlobalSettings").AddComponent<MjGlobalSettings>();
        settings.UseRawGameObjectNames = true;

        Debug.Log($"{LOG_TAG} MJCF imported: {root.name}, {root.GetComponentsInChildren<MjBody>().Length} bodies, "
                + $"{root.GetComponentsInChildren<MjBaseJoint>().Length} joints, {root.GetComponentsInChildren<MjActuator>().Length} actuators, "
                + $"{root.GetComponentsInChildren<MjGeom>().Length} geoms");
        return root;
    }

    // Visual only: the imported stair geoms inherit the character's "body" material (the
    // plugin ignores rgba when a material is set). Give them the URP stair material.
    static List<Transform> StyleStairs(GameObject root)
    {
        var material = GetOrCreateStairsMaterial();
        var stairs = root.GetComponentsInChildren<MjGeom>().Where(g => g.name.StartsWith(STAIRS_PREFIX))
            .Select(g => g.transform).ToList();
        foreach (var t in stairs)
        {
            var renderer = t.GetComponent<MeshRenderer>();
            if (renderer != null) renderer.sharedMaterial = material;
            Debug.Log($"{LOG_TAG} {t.name}: center {t.position:F3}");
        }
        return stairs;
    }

    static Material GetOrCreateStairsMaterial() => GetOrCreateMaterial(STAIRS_MATERIAL_PATH, STAIRS_COLOR);

    static Material GetOrCreateMaterial(string path, Color color)
    {
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (material != null) return material;
        material = new Material(Shader.Find("Universal Render Pipeline/Lit")) { color = color };
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    // Visual only: every non-stair MjGeom renderer (rig bodies, floor) gets a URP material.
    static void StyleRigAndFloor(GameObject root)
    {
        var rig = GetOrCreateMaterial(RIG_MATERIAL_PATH, RIG_COLOR);
        var floor = GetOrCreateMaterial(FLOOR_MATERIAL_PATH, FLOOR_COLOR);
        foreach (var g in root.GetComponentsInChildren<MjGeom>().Where(g => !g.name.StartsWith(STAIRS_PREFIX)))
        {
            var renderer = g.GetComponent<MeshRenderer>();
            if (renderer != null)
                renderer.sharedMaterial = g.ShapeType == MjShapeComponent.ShapeTypes.Plane ? floor : rig;
        }
    }

    // REF: rig mesh (T-Pose FBX) driven by the Generic stair clip. The clip FBX has a
    // single root, so its curve paths start at the bones ("MM:Hips/..."); in the
    // T-Pose FBX the same bones sit under an "MM" node. The Animator goes on the
    // transform from which every clip path resolves. No avatar is needed.
    static GameObject BuildReferenceMesh(AnimationClip clip)
    {
        var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(CONTROLLER_PATH);
        if (controller == null)
            controller = AnimatorController.CreateAnimatorControllerAtPathWithClip(CONTROLLER_PATH, clip);

        var fbx = AssetDatabase.LoadAssetAtPath<GameObject>(SKIN_FBX[Rig]);
        var character = (GameObject)PrefabUtility.InstantiatePrefab(fbx);
        character.name = $"REF_{clip.name}";

        // Every animated bone must exist under the animated root, else the clip silently does nothing.
        var paths = AnimationUtility.GetCurveBindings(clip).Select(b => b.path).Where(p => p.Length > 0).Distinct().ToList();
        var animRoot = character.GetComponentsInChildren<Transform>()
            .FirstOrDefault(t => paths.All(p => t.Find(p) != null));
        if (animRoot == null)
        {
            Debug.LogError($"{LOG_TAG} No transform in {SKIN_FBX[Rig]} resolves the clip paths, e.g. {paths[0]}");
            return null;
        }

        // The FBX's own Humanoid Animator would fight ours: disable it.
        var fbxAnimator = character.GetComponent<Animator>();
        if (fbxAnimator != null && animRoot != character.transform)
            fbxAnimator.enabled = false;

        // (Unity objects: no `??`, a missing component is a fake-null object.)
        var animator = animRoot.GetComponent<Animator>();
        if (animator == null)
            animator = animRoot.gameObject.AddComponent<Animator>();
        animator.avatar = null;              // Humanoid avatar would retarget; we want raw bones
        animator.applyRootMotion = false;    // bones already carry the world trajectory
        animator.runtimeAnimatorController = controller;
        clip.SampleAnimation(animRoot.gameObject, 0f);
        Debug.Log($"{LOG_TAG} REF mesh: Animator on '{animRoot.name}', {paths.Count} animated paths bound");
        return character;
    }

    // ArticharController in reference-control mode without a policy: in play mode the rig
    // performs the clip with the feedforward + root-error feedback of mjcf_tools/reference_control.py
    // (no RL), the REF mesh shows the capture. Set m_OnnxModelName to add a trained residual policy
    // (trained with the env defaults: ref_ctrl, action_scale 0.1, the same sidecars).
    static void AddReferenceController(GameObject root)
    {
        var table = AssetDatabase.LoadAssetAtPath<TextAsset>(REFERENCE_CONTROL);
        if (table == null)
        {
            Debug.LogWarning($"{LOG_TAG} {REFERENCE_CONTROL} not found, no controller — run mjcf_tools/reference_control.py (write_unity_table)");
            return;
        }
        var rootBody = root.GetComponentsInChildren<MjFreeJoint>().First().GetComponentInParent<MjBody>().transform;
        var ctrl = root.AddComponent<ArticharController>();
        var so = new SerializedObject(ctrl);
        so.FindProperty("rootTransform").objectReferenceValue = rootBody;
        so.FindProperty("referenceControl").objectReferenceValue = table;
        so.FindProperty("m_OnnxModelName").stringValue = "";
        so.FindProperty("controlEveryNFrames").intValue = 4;   // 4 x 0.008 s = env ctrl_dt 0.032 s
        so.FindProperty("actionScale").doubleValue = 0.1;
        so.FindProperty("resetReferencePose").boolValue = true;
        so.FindProperty("resetQPosNoise").floatValue = 0f;
        so.FindProperty("resetQVelNoise").floatValue = 0f;
        so.ApplyModifiedPropertiesWithoutUndo();
        Debug.Log($"{LOG_TAG} ArticharController (reference control {table.name}, no policy) on {root.name}, root body {rootBody.name}");
    }

    static void AddLightAndCamera(List<Transform> stairs)
    {
        var bounds = new Bounds(stairs[0].position, Vector3.zero);
        foreach (var t in stairs)
            bounds.Encapsulate(t.position);

        var lightGO = new GameObject("Directional Light");
        var light = lightGO.AddComponent<Light>();
        light.type = LightType.Directional;
        light.color = new Color(1f, 0.96f, 0.89f);
        light.intensity = 1.2f;
        light.shadows = LightShadows.Soft;
        lightGO.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

        // 3/4 side view of the flight, character height in frame.
        var camGO = new GameObject("Main Camera");
        camGO.tag = "MainCamera";
        var cam = camGO.AddComponent<Camera>();
        cam.fieldOfView = 50f;
        camGO.transform.position = bounds.center + new Vector3(3.5f, 1.4f, -1.5f);
        camGO.transform.LookAt(bounds.center + Vector3.up * 0.6f);
        camGO.AddComponent<AudioListener>();
    }

    // -------------------------------------------------------------------------
    // MJCF export (same as the plugin's Assets → Export MuJoCo Scene, without the dialog)

    static void ExportMjcf(string path)
    {
        var mjcf = MjScene.Instance.CreateScene(skipCompile: true);
        using (var stream = File.Open(path, FileMode.Create))
        using (var writer = new XmlTextWriter(stream, new UTF8Encoding(false)) { Formatting = Formatting.Indented })
            mjcf.WriteContentTo(writer);
        UnityEngine.Object.DestroyImmediate(MjScene.Instance.gameObject);
        Debug.Log($"{LOG_TAG} MJCF saved to {path}");
    }

    // -------------------------------------------------------------------------
    // Helpers

    static string GetCommandLineArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }
}
