using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>
/// Records world position and world rotation of an FBX Unity avatar's root and joints
/// during an animation loop and exports the data to CSV.
/// </summary>
public class MotionDataRecorder : MonoBehaviour
{
    public enum SaveLocation
    {
        ExportFolder = 0,
        PersistentDataPath = 1,
        NoSaving = -1
    }

    [Header("Save Settings")]
    [SerializeField]
    private SaveLocation saveLocation = SaveLocation.ExportFolder;

    [SerializeField]
    private string fileName = "motion_data";

    [Header("Avatar Configuration")]
    [SerializeField, Tooltip("The Animator component playing the animation")]
    private Animator animator;

    [SerializeField, Tooltip("Root transform of the skeleton (if not set, uses Animator's root)")]
    private Transform skeletonRoot;

    [SerializeField, Tooltip("Only record humanoid bones (requires humanoid Avatar)")]
    private bool recordHumanoidBonesOnly = false;

    [SerializeField, Tooltip("Specific bone names to record (empty = all bones)")]
    private string[] specificBoneNames = new string[0];

    [Header("Recording Settings")]
    [SerializeField, Tooltip("Record position data")]
    private bool recordPosition = true;

    [SerializeField, Tooltip("Record rotation as quaternion (wxyz)")]
    private bool recordRotationQuaternion = true;

    [SerializeField, Tooltip("Record rotation as euler angles (xyz)")]
    private bool recordRotationEuler = false;

    [SerializeField, Tooltip("Start recording automatically on Start")]
    private bool autoStartRecording = true;

    [SerializeField, Tooltip("Stop recording after one animation loop")]
    private bool stopAfterOneLoop = true;

    [SerializeField, Tooltip("Recording sample rate (samples per second, 0 = every frame)")]
    private float sampleRate = 0f;

    [Header("Debug")]
    [SerializeField]
    private bool debugPrintOnExport = true;

    // Events
    public event EventHandler OnRecordingStarted;
    public event EventHandler OnRecordingStopped;
    public event EventHandler OnDataExported;

    // Runtime state
    private bool _isRecording = false;
    private float _lastSampleTime = 0f;
    private float _animationStartTime = 0f;
    private float _lastNormalizedTime = 0f;
    private bool _hasLooped = false;

    // Data storage
    private List<float> _timestamps;
    private List<string> _columnNames;
    private List<List<float>> _columns;
    private Transform[] _recordedTransforms;
    private string[] _transformNames;

    // Properties
    public bool IsRecording => _isRecording;
    public int FrameCount => _timestamps?.Count ?? 0;
    public string[] RecordedBoneNames => _transformNames;

    private void Awake()
    {
        InitializeDataStructures();
    }

    private void Start()
    {
        SetupTransforms();

        if (autoStartRecording)
        {
            StartRecording();
        }
    }

    private void Update()
    {
        if (!_isRecording)
            return;

        // Check if we should sample this frame
        if (sampleRate > 0)
        {
            float timeSinceLastSample = Time.time - _lastSampleTime;
            if (timeSinceLastSample < 1f / sampleRate)
                return;
        }

        // Check for animation loop completion
        if (stopAfterOneLoop && animator != null)
        {
            AnimatorStateInfo stateInfo = animator.GetCurrentAnimatorStateInfo(0);
            float normalizedTime = stateInfo.normalizedTime;

            // Detect loop: normalized time wraps around or decreases
            if (normalizedTime < _lastNormalizedTime || normalizedTime >= 1f)
            {
                if (!_hasLooped)
                {
                    _hasLooped = true;
                    // Record final frame at loop point
                    RecordFrame();
                    StopRecording();
                    ExportCSV();
                    return;
                }
            }
            _lastNormalizedTime = normalizedTime;
        }

        RecordFrame();
        _lastSampleTime = Time.time;
    }

    private void OnApplicationQuit()
    {
        if (_isRecording || (_timestamps != null && _timestamps.Count > 0))
        {
            StopRecording();
            ExportCSV();
        }
    }

    /// <summary>
    /// Initialize data storage structures.
    /// </summary>
    private void InitializeDataStructures()
    {
        _timestamps = new List<float>();
        _columnNames = new List<string>();
        _columns = new List<List<float>>();
    }

    /// <summary>
    /// Setup the transforms to record based on configuration.
    /// </summary>
    private void SetupTransforms()
    {
        // Find animator if not set
        if (animator == null)
        {
            animator = GetComponent<Animator>();
            if (animator == null)
            {
                animator = GetComponentInChildren<Animator>();
            }
        }

        // Determine skeleton root
        Transform root = skeletonRoot;
        if (root == null && animator != null)
        {
            root = animator.transform;
        }
        if (root == null)
        {
            root = transform;
        }

        List<Transform> transforms = new List<Transform>();
        List<string> names = new List<string>();

        if (recordHumanoidBonesOnly && animator != null && animator.isHuman)
        {
            // Record humanoid bones
            foreach (HumanBodyBones bone in Enum.GetValues(typeof(HumanBodyBones)))
            {
                if (bone == HumanBodyBones.LastBone)
                    continue;

                Transform boneTransform = animator.GetBoneTransform(bone);
                if (boneTransform != null)
                {
                    // Check if we're filtering by specific names
                    if (specificBoneNames.Length > 0)
                    {
                        bool shouldInclude = specificBoneNames.Any(n =>
                            bone.ToString().IndexOf(n, StringComparison.OrdinalIgnoreCase) >= 0);
                        if (!shouldInclude)
                            continue;
                    }

                    transforms.Add(boneTransform);
                    names.Add(bone.ToString());
                }
            }
        }
        else
        {
            // Record all transforms in hierarchy
            Transform[] allTransforms = root.GetComponentsInChildren<Transform>();

            foreach (Transform t in allTransforms)
            {
                // Check if we're filtering by specific names
                if (specificBoneNames.Length > 0)
                {
                    bool shouldInclude = specificBoneNames.Any(n =>
                        t.name.IndexOf(n, StringComparison.OrdinalIgnoreCase) >= 0);
                    if (!shouldInclude)
                        continue;
                }

                transforms.Add(t);
                names.Add(t.name);
            }
        }

        _recordedTransforms = transforms.ToArray();
        _transformNames = names.ToArray();

        // Build column names
        BuildColumnNames();

        Debug.Log($"[MotionDataRecorder] Setup complete: {_recordedTransforms.Length} transforms to record");
    }

    /// <summary>
    /// Build column name headers based on recording settings.
    /// </summary>
    private void BuildColumnNames()
    {
        _columnNames.Clear();
        _columns.Clear();

        // Add timestamp column
        _columnNames.Add("timestamp");
        _columns.Add(new List<float>());

        for (int i = 0; i < _transformNames.Length; i++)
        {
            string baseName = _transformNames[i];

            if (recordPosition)
            {
                _columnNames.Add($"{baseName}_pos_x");
                _columnNames.Add($"{baseName}_pos_y");
                _columnNames.Add($"{baseName}_pos_z");
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
            }

            if (recordRotationQuaternion)
            {
                _columnNames.Add($"{baseName}_rot_w");
                _columnNames.Add($"{baseName}_rot_x");
                _columnNames.Add($"{baseName}_rot_y");
                _columnNames.Add($"{baseName}_rot_z");
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
            }

            if (recordRotationEuler)
            {
                _columnNames.Add($"{baseName}_euler_x");
                _columnNames.Add($"{baseName}_euler_y");
                _columnNames.Add($"{baseName}_euler_z");
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
                _columns.Add(new List<float>());
            }
        }
    }

    /// <summary>
    /// Start recording motion data.
    /// </summary>
    public void StartRecording()
    {
        if (_isRecording)
            return;

        // Reset data
        InitializeDataStructures();
        BuildColumnNames();

        _isRecording = true;
        _lastSampleTime = Time.time;
        _animationStartTime = Time.time;
        _hasLooped = false;

        if (animator != null)
        {
            _lastNormalizedTime = animator.GetCurrentAnimatorStateInfo(0).normalizedTime;
        }

        Debug.Log("[MotionDataRecorder] Recording started");
        OnRecordingStarted?.Invoke(this, EventArgs.Empty);
    }

    /// <summary>
    /// Stop recording motion data.
    /// </summary>
    public void StopRecording()
    {
        if (!_isRecording)
            return;

        _isRecording = false;
        Debug.Log($"[MotionDataRecorder] Recording stopped. Recorded {_timestamps.Count} frames");
        OnRecordingStopped?.Invoke(this, EventArgs.Empty);
    }

    /// <summary>
    /// Record a single frame of motion data.
    /// </summary>
    private void RecordFrame()
    {
        if (_recordedTransforms == null || _recordedTransforms.Length == 0)
            return;

        float timestamp = Time.time - _animationStartTime;
        _timestamps.Add(timestamp);

        int colIndex = 0;

        // Timestamp
        _columns[colIndex++].Add(timestamp);

        // Record each transform
        for (int i = 0; i < _recordedTransforms.Length; i++)
        {
            Transform t = _recordedTransforms[i];

            if (t == null)
            {
                // Add zeros for missing transform
                int fieldsPerTransform = 0;
                if (recordPosition) fieldsPerTransform += 3;
                if (recordRotationQuaternion) fieldsPerTransform += 4;
                if (recordRotationEuler) fieldsPerTransform += 3;

                for (int j = 0; j < fieldsPerTransform; j++)
                {
                    _columns[colIndex++].Add(0f);
                }
                continue;
            }

            // World position
            if (recordPosition)
            {
                Vector3 pos = t.position;
                _columns[colIndex++].Add(pos.x);
                _columns[colIndex++].Add(pos.y);
                _columns[colIndex++].Add(pos.z);
            }

            // World rotation as quaternion
            if (recordRotationQuaternion)
            {
                Quaternion rot = t.rotation;
                _columns[colIndex++].Add(rot.w);
                _columns[colIndex++].Add(rot.x);
                _columns[colIndex++].Add(rot.y);
                _columns[colIndex++].Add(rot.z);
            }

            // World rotation as euler angles
            if (recordRotationEuler)
            {
                Vector3 euler = t.eulerAngles;
                _columns[colIndex++].Add(euler.x);
                _columns[colIndex++].Add(euler.y);
                _columns[colIndex++].Add(euler.z);
            }
        }
    }

    /// <summary>
    /// Export recorded data to CSV file.
    /// </summary>
    public void ExportCSV()
    {
        if (saveLocation == SaveLocation.NoSaving)
        {
            Debug.Log("[MotionDataRecorder] Saving disabled");
            return;
        }

        if (_timestamps == null || _timestamps.Count == 0)
        {
            Debug.LogWarning("[MotionDataRecorder] No data to export");
            return;
        }

        // Build file path
        string directory;
        switch (saveLocation)
        {
            case SaveLocation.ExportFolder:
                directory = Application.dataPath.Replace("/Assets", "/Exports");
                break;
            case SaveLocation.PersistentDataPath:
            default:
                directory = Application.persistentDataPath;
                break;
        }

        // Ensure directory exists
        if (!Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }

        string filePath = Path.Combine(directory, $"{fileName}.csv");

        // Build CSV content
        List<string> lines = new List<string>();

        // Header
        lines.Add(string.Join(",", _columnNames));

        // Data rows
        int rowCount = _timestamps.Count;
        for (int row = 0; row < rowCount; row++)
        {
            List<string> values = new List<string>();
            for (int col = 0; col < _columns.Count; col++)
            {
                if (row < _columns[col].Count)
                {
                    values.Add(_columns[col][row].ToString("G9"));
                }
                else
                {
                    values.Add("0");
                }
            }
            lines.Add(string.Join(",", values));
        }

        // Write file
        File.WriteAllLines(filePath, lines);

        if (debugPrintOnExport)
        {
            Debug.Log($"[MotionDataRecorder] Exported {rowCount} frames to: {filePath}");
            Debug.Log($"[MotionDataRecorder] Columns: {_columnNames.Count}, Transforms: {_recordedTransforms.Length}");
        }

        OnDataExported?.Invoke(this, EventArgs.Empty);
    }

    /// <summary>
    /// Clear all recorded data.
    /// </summary>
    public void ClearData()
    {
        InitializeDataStructures();
        BuildColumnNames();
        _hasLooped = false;
        Debug.Log("[MotionDataRecorder] Data cleared");
    }

    /// <summary>
    /// Get the CSV header string.
    /// </summary>
    public string GetHeader()
    {
        return string.Join(",", _columnNames);
    }

    /// <summary>
    /// Get the number of columns in the data.
    /// </summary>
    public int ColumnCount => _columnNames?.Count ?? 0;

    /// <summary>
    /// Manually trigger recording a single frame (useful for external control).
    /// </summary>
    public void RecordSingleFrame()
    {
        if (!_isRecording)
        {
            // Initialize if needed
            if (_timestamps == null)
            {
                InitializeDataStructures();
                BuildColumnNames();
                _animationStartTime = Time.time;
            }
        }
        RecordFrame();
    }

    #region Context Menu Helpers

    [ContextMenu("Print Recorded Transforms")]
    public void PrintRecordedTransforms()
    {
        if (_recordedTransforms == null || _recordedTransforms.Length == 0)
        {
            Debug.Log("[MotionDataRecorder] No transforms set up yet");
            return;
        }

        Debug.Log($"[MotionDataRecorder] Recording {_recordedTransforms.Length} transforms:");
        for (int i = 0; i < _transformNames.Length; i++)
        {
            Debug.Log($"  {i}: {_transformNames[i]}");
        }
    }

    [ContextMenu("Force Export Now")]
    public void ForceExport()
    {
        ExportCSV();
    }

    [ContextMenu("Setup Transforms")]
    public void RefreshSetup()
    {
        SetupTransforms();
    }

    #endregion
}
