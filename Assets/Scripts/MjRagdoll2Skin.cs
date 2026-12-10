using System;
using System.Linq;
using System.Collections.Generic;
using UnityEngine;
using Mujoco;

/// <summary>
/// Maps a Mujoco ragdoll to a Unity skinned mesh skeleton.
/// Compatible with ArticharController scene setup using MjBody components.
/// </summary>
public class MjRagdoll2Skin : MonoBehaviour
{
    [Header("Ragdoll Configuration")]
    [SerializeField, Tooltip("Root transform of the Mujoco ragdoll (parent of MjBody hierarchy)")]
    Transform ragdollRoot;

    [SerializeField, Tooltip("Optional: Reference to the MjFreeJoint for root tracking")]
    MjFreeJoint ragdollFreeJoint;

    [Header("Skinned Skeleton Configuration")]
    [SerializeField, Tooltip("Root transform of the skinned mesh skeleton")]
    Transform skinSkeletonRoot;

    [SerializeField, Tooltip("Optional: Avatar for the skinned skeleton (used for humanoid name mapping)")]
    Avatar skinSkeletonAvatar;

    [Header("Name Mapping")]
    [SerializeField, Tooltip("Prefix to remove from MjBody names when matching to skeleton bones")]
    string ragdollPrefix = "";

    [SerializeField, Tooltip("Suffix to remove from MjBody names when matching to skeleton bones")]
    string ragdollSuffix = "";

    [SerializeField, Tooltip("Use humanoid names from Avatar for matching (requires skinSkeletonAvatar)")]
    bool useHumanoidNames = false;

    [SerializeField, Tooltip("Case-insensitive name matching")]
    bool caseInsensitiveMatch = true;

    [SerializeField, Tooltip("Use 'Contains' matching instead of exact match")]
    bool useContainsMatch = true;

    [Header("Transform Tracking")]
    [SerializeField, Tooltip("Track root position from ragdoll to skeleton")]
    bool trackRootPosition = true;

    [SerializeField, Tooltip("Apply position offset compensation for initial pose differences")]
    bool useRootPositionOffset = true;

    [SerializeField, Tooltip("Track rotations from ragdoll to skeleton")]
    bool trackRotations = true;

    [SerializeField, Tooltip("Apply rotation offset compensation for initial pose differences")]
    bool useRotationOffset = true;

    [Header("Debug")]
    [SerializeField, Tooltip("Print mapping info on initialize")]
    bool debugPrintMapping = false;

    [SerializeField, Tooltip("List of explicitly mapped body-to-bone pairs (format: 'mjBodyName:skeletonBoneName')")]
    string[] explicitMappings = new string[0];

    // Runtime data
    private MjBody[] _mappedBodies;
    private Transform[] _mappedSkeletonTransforms;
    private Vector3[] _initBodyPositions;
    private Vector3[] _initSkeletonPositions;
    private Quaternion[] _initBodyRotations;
    private Quaternion[] _initSkeletonRotations;
    private bool _initialized = false;

    // Dictionary for explicit name mappings
    private Dictionary<string, string> _explicitMappingDict = new Dictionary<string, string>();

    /// <summary>
    /// Read-only access to the mapped MjBody components.
    /// </summary>
    public IReadOnlyList<MjBody> MappedBodies => _mappedBodies;

    /// <summary>
    /// Read-only access to the mapped skeleton transforms.
    /// </summary>
    public IReadOnlyList<Transform> MappedSkeletonTransforms => _mappedSkeletonTransforms;

    private void OnEnable()
    {
        Initialize();
    }

    private void FixedUpdate()
    {
        if (_initialized)
        {
            TrackKinematics();
        }
    }

    /// <summary>
    /// Initialize the ragdoll-to-skin mapping.
    /// </summary>
    public void Initialize()
    {
        if (_initialized)
            return;

        // Parse explicit mappings
        ParseExplicitMappings();

        // Find ragdoll root if not set
        if (ragdollRoot == null)
        {
            ragdollRoot = transform;
            Debug.LogWarning($"[MjRagdoll2Skin] ragdollRoot not set, using this transform: {ragdollRoot.name}");
        }

        // Find free joint if not set
        if (ragdollFreeJoint == null)
        {
            ragdollFreeJoint = ragdollRoot.GetComponentInChildren<MjFreeJoint>();
        }

        // Find all MjBody components in ragdoll hierarchy
        MjBody[] allBodies = ragdollRoot.GetComponentsInChildren<MjBody>();
        
        if (allBodies.Length == 0)
        {
            Debug.LogError($"[MjRagdoll2Skin] No MjBody components found under {ragdollRoot.name}");
            return;
        }

        if (skinSkeletonRoot == null)
        {
            Debug.LogError("[MjRagdoll2Skin] skinSkeletonRoot is not assigned!");
            return;
        }

        // Get all skeleton transforms
        Transform[] allSkeletonTransforms = skinSkeletonRoot.GetComponentsInChildren<Transform>();

        // Build mappings
        List<MjBody> mappedBodiesList = new List<MjBody>();
        List<Transform> mappedTransformsList = new List<Transform>();

        foreach (MjBody body in allBodies)
        {
            Transform matchingTransform = FindMatchingSkeletonTransform(body, allSkeletonTransforms);
            if (matchingTransform != null)
            {
                mappedBodiesList.Add(body);
                mappedTransformsList.Add(matchingTransform);

                if (debugPrintMapping)
                {
                    Debug.Log($"[MjRagdoll2Skin] Mapped: {body.name} -> {matchingTransform.name}");
                }
            }
            else if (debugPrintMapping)
            {
                Debug.LogWarning($"[MjRagdoll2Skin] No match found for MjBody: {body.name}");
            }
        }

        if (mappedBodiesList.Count == 0)
        {
            Debug.LogError("[MjRagdoll2Skin] No body-to-skeleton mappings could be established!");
            return;
        }

        _mappedBodies = mappedBodiesList.ToArray();
        _mappedSkeletonTransforms = mappedTransformsList.ToArray();

        // Store initial positions for offset compensation
        _initBodyPositions = _mappedBodies.Select(b => b.transform.position).ToArray();
        _initSkeletonPositions = _mappedSkeletonTransforms.Select(t => t.position).ToArray();

        // Store initial rotations for offset compensation
        _initBodyRotations = _mappedBodies.Select(b => b.transform.rotation).ToArray();
        _initSkeletonRotations = _mappedSkeletonTransforms.Select(t => t.rotation).ToArray();

        if (debugPrintMapping)
            Debug.Log($"[MjRagdoll2Skin] Initialized with {_mappedBodies.Length} mapped bodies");
        _initialized = true;
    }

    /// <summary>
    /// Parse the explicit mapping strings into a dictionary.
    /// </summary>
    private void ParseExplicitMappings()
    {
        _explicitMappingDict.Clear();
        
        foreach (string mapping in explicitMappings)
        {
            if (string.IsNullOrEmpty(mapping))
                continue;

            string[] parts = mapping.Split('=');
            if (parts.Length == 2)
            {
                string mjBodyName = parts[0].Trim();
                string skeletonBoneName = parts[1].Trim();
                _explicitMappingDict[mjBodyName] = skeletonBoneName;

                if (debugPrintMapping)
                {
                    Debug.Log($"[MjRagdoll2Skin] Explicit mapping: {mjBodyName} -> {skeletonBoneName}");
                }
            }
            else
            {
                Debug.LogWarning($"[MjRagdoll2Skin] Invalid explicit mapping format: '{mapping}'. Expected 'mjBodyName:skeletonBoneName'");
            }
        }
    }

    /// <summary>
    /// Find the skeleton transform that matches the given MjBody.
    /// </summary>
    private Transform FindMatchingSkeletonTransform(MjBody body, Transform[] skeletonTransforms)
    {
        string bodyName = body.name;

        // 1. Check explicit mapping first
        if (_explicitMappingDict.TryGetValue(bodyName, out string explicitBoneName))
        {
            return FindTransformByName(skeletonTransforms, explicitBoneName);
        }

        // 2. Process body name (remove prefix/suffix)
        string processedName = ProcessBodyName(bodyName);

        // 3. If using humanoid names with Avatar
        if (useHumanoidNames && skinSkeletonAvatar != null)
        {
            return FindTransformByHumanoidName(skeletonTransforms, processedName);
        }

        // 4. Direct name matching
        return FindTransformByName(skeletonTransforms, processedName);
    }

    /// <summary>
    /// Process the body name by removing prefix and suffix.
    /// </summary>
    private string ProcessBodyName(string bodyName)
    {
        string processed = bodyName;

        // Remove prefix
        if (!string.IsNullOrEmpty(ragdollPrefix) && processed.StartsWith(ragdollPrefix))
        {
            processed = processed.Substring(ragdollPrefix.Length);
        }

        // Remove suffix
        if (!string.IsNullOrEmpty(ragdollSuffix) && processed.EndsWith(ragdollSuffix))
        {
            processed = processed.Substring(0, processed.Length - ragdollSuffix.Length);
        }

        return processed;
    }

    /// <summary>
    /// Find a transform by direct name matching.
    /// </summary>
    private Transform FindTransformByName(Transform[] transforms, string targetName)
    {
        foreach (Transform t in transforms)
        {
            bool matches = false;

            if (useContainsMatch)
            {
                matches = caseInsensitiveMatch
                    ? t.name.IndexOf(targetName, StringComparison.OrdinalIgnoreCase) >= 0
                    : t.name.Contains(targetName);
            }
            else
            {
                matches = caseInsensitiveMatch
                    ? string.Equals(t.name, targetName, StringComparison.OrdinalIgnoreCase)
                    : t.name == targetName;
            }

            if (matches)
                return t;
        }

        return null;
    }

    /// <summary>
    /// Find a transform by humanoid name using the Avatar.
    /// </summary>
    private Transform FindTransformByHumanoidName(Transform[] transforms, string humanoidName)
    {
        if (skinSkeletonAvatar == null)
            return null;

        // Find the bone name corresponding to the humanoid name
        var humanBone = skinSkeletonAvatar.humanDescription.human.FirstOrDefault(hb =>
            caseInsensitiveMatch
                ? string.Equals(hb.humanName, humanoidName, StringComparison.OrdinalIgnoreCase)
                : hb.humanName == humanoidName);

        if (string.IsNullOrEmpty(humanBone.boneName))
        {
            // Try partial match
            humanBone = skinSkeletonAvatar.humanDescription.human.FirstOrDefault(hb =>
                caseInsensitiveMatch
                    ? hb.humanName.IndexOf(humanoidName, StringComparison.OrdinalIgnoreCase) >= 0
                    : hb.humanName.Contains(humanoidName));
        }

        if (!string.IsNullOrEmpty(humanBone.boneName))
        {
            return FindTransformByName(transforms, humanBone.boneName);
        }

        return null;
    }

    /// <summary>
    /// Update skeleton transforms to match ragdoll pose.
    /// </summary>
    public void TrackKinematics()
    {
        if (!_initialized || _mappedBodies == null || _mappedSkeletonTransforms == null) {
            Debug.LogError("[MjRagdoll2Skin] Not initialized or mapped bodies or skeleton transforms are null");
            return;
        }

        // Track root position from the first mapped body (usually root/pelvis)
        if (trackRootPosition && _mappedBodies.Length > 0)
        {
            if (useRootPositionOffset)
            {
                // Apply position with initial offset compensation
                // offset = initial skeleton position - initial body position
                Vector3 positionOffset = _initSkeletonPositions[0] - _initBodyPositions[0];
                _mappedSkeletonTransforms[0].position = _mappedBodies[0].transform.position + positionOffset;
            }
            else
            {
                // Direct position copy
                _mappedSkeletonTransforms[0].position = _mappedBodies[0].transform.position;
            }
        }

        // Track rotations
        if (trackRotations)
        {
            for (int i = 0; i < _mappedBodies.Length; i++)
            {
                if (_mappedBodies[i] == null || _mappedSkeletonTransforms[i] == null)
                    continue;

                if (useRotationOffset)
                {
                    // Apply rotation with initial offset compensation
                    _mappedSkeletonTransforms[i].rotation =
                        _mappedBodies[i].transform.rotation *
                        Quaternion.Inverse(_initBodyRotations[i]) *
                        _initSkeletonRotations[i];
                }
                else
                {
                    // Direct rotation copy
                    _mappedSkeletonTransforms[i].rotation = _mappedBodies[i].transform.rotation;
                }
            }
        }
    }

    /// <summary>
    /// Reinitialize the mapping (useful after scene changes).
    /// </summary>
    public void Reinitialize()
    {
        _initialized = false;
        _mappedBodies = null;
        _mappedSkeletonTransforms = null;
        _initBodyPositions = null;
        _initSkeletonPositions = null;
        _initBodyRotations = null;
        _initSkeletonRotations = null;
        Initialize();
    }

    /// <summary>
    /// Print all MjBody names in the ragdoll hierarchy.
    /// </summary>
    [ContextMenu("Print Ragdoll Body Names")]
    public void PrintRagdollBodyNames()
    {
        if (ragdollRoot == null)
        {
            Debug.LogWarning("[MjRagdoll2Skin] ragdollRoot is not assigned");
            return;
        }

        MjBody[] bodies = ragdollRoot.GetComponentsInChildren<MjBody>();
        Debug.Log($"[MjRagdoll2Skin] Found {bodies.Length} MjBody components:");
        foreach (MjBody body in bodies)
        {
            Debug.Log($"  - {body.name}");
        }
    }

    /// <summary>
    /// Print all transform names in the skeleton hierarchy.
    /// </summary>
    [ContextMenu("Print Skeleton Transform Names")]
    public void PrintSkeletonTransformNames()
    {
        if (skinSkeletonRoot == null)
        {
            Debug.LogWarning("[MjRagdoll2Skin] skinSkeletonRoot is not assigned");
            return;
        }

        Transform[] transforms = skinSkeletonRoot.GetComponentsInChildren<Transform>();
        Debug.Log($"[MjRagdoll2Skin] Found {transforms.Length} transforms:");
        foreach (Transform t in transforms)
        {
            Debug.Log($"  - {t.name}");
        }
    }

    /// <summary>
    /// Print humanoid bone mappings from Avatar (if assigned).
    /// </summary>
    [ContextMenu("Print Avatar Humanoid Mappings")]
    public void PrintAvatarHumanoidMappings()
    {
        if (skinSkeletonAvatar == null)
        {
            Debug.LogWarning("[MjRagdoll2Skin] skinSkeletonAvatar is not assigned");
            return;
        }

        var humanBones = skinSkeletonAvatar.humanDescription.human.ToList();
        Debug.Log($"[MjRagdoll2Skin] Avatar humanoid mappings ({humanBones.Count} bones):");
        foreach (var hb in humanBones)
        {
            Debug.Log($"  - Humanoid: {hb.humanName} -> Bone: {hb.boneName}");
        }
    }

    /// <summary>
    /// Print current runtime mappings.
    /// </summary>
    [ContextMenu("Print Current Mappings")]
    public void PrintCurrentMappings()
    {
        if (!_initialized || _mappedBodies == null)
        {
            Debug.LogWarning("[MjRagdoll2Skin] Not initialized yet");
            return;
        }

        Debug.Log($"[MjRagdoll2Skin] Current mappings ({_mappedBodies.Length} pairs):");
        for (int i = 0; i < _mappedBodies.Length; i++)
        {
            string bodyName = _mappedBodies[i] != null ? _mappedBodies[i].name : "null";
            string transformName = _mappedSkeletonTransforms[i] != null ? _mappedSkeletonTransforms[i].name : "null";
            Debug.Log($"  - {bodyName} -> {transformName}");
        }
    }

    private void OnDrawGizmosSelected()
    {
        if (!_initialized || _mappedBodies == null)
            return;

        // Draw lines between mapped body-skeleton pairs
        Gizmos.color = Color.green;
        for (int i = 0; i < _mappedBodies.Length; i++)
        {
            if (_mappedBodies[i] != null && _mappedSkeletonTransforms[i] != null)
            {
                Gizmos.DrawLine(
                    _mappedBodies[i].transform.position,
                    _mappedSkeletonTransforms[i].position);
            }
        }
    }
}
