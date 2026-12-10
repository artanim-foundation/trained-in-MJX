using UnityEngine;

/// <summary>
/// Bird's-eye third-person camera that follows a target from above.
/// Keeps a fixed world-space offset (height + distance behind in -Z)
/// and smoothly tracks the target's XZ position.
///
/// Attach to the Main Camera. Set target to the ArticharController's
/// root body transform (e.g. the MM.Hips or the controller's rootTransform).
/// </summary>
public class BirdEyeCamera : MonoBehaviour
{
    [Tooltip("Transform to follow (set to ArticharController's rootTransform)")]
    public Transform target;

    [Header("Offset")]
    [Tooltip("Height above the target")]
    public float height = 6f;
    [Tooltip("Horizontal distance behind the target (world -Z)")]
    public float distance = 4f;

    [Header("Smoothing")]
    [Tooltip("How fast the camera catches up (higher = snappier)")]
    public float smoothSpeed = 5f;

    Vector3 _offset;

    void Start()
    {
        _offset = new Vector3(0f, height, -distance);
        if (target != null)
            transform.position = target.position + _offset;
    }

    void LateUpdate()
    {
        if (target == null) return;

        Vector3 desired = target.position + _offset;
        transform.position = Vector3.Lerp(transform.position, desired, smoothSpeed * Time.deltaTime);
        transform.LookAt(target.position + Vector3.up * 0.9f);
    }
}
