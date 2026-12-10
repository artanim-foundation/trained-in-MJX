using System.Collections;
using UnityEngine;

[DefaultExecutionOrder(10000)] 
public class HeadKinematic : MonoBehaviour
{
    public bool EnableLookAtTarget = true;
    public bool smoothHeadInitialAnim = true;

    public SkinnedMeshRenderer skinnedMeshRenderer;
    public Transform headBone, leftEyeBone, rightEyeBone;
    public Transform lookAtTarget;

    public float randomEyeBlinkingSpeedSecs = 0.1f; // Duration of a blink
    public float randomEyeBlinkingIntervalMinSecs = 3.0f; // Minimum time between blinks
    public float randomEyeBlinkingIntervalMaxSecs = 7.0f; // Maximum time between blinks

    public float smoothHeadMotionTime = 0.5f;

    public float headRotationConstraintMax = 30;

    public string blinkingLeftBlendShapeName = "Blink_Left";
    public string blinkingRightBlendShapeName = "Blink_Right";

    public float blendingTransitionTime = 0.2f; // Time to transition between animations and look-at

    public Vector3 headRotationCorrection;
    public Vector3 eyeRotationCorrection;

    public AnimationCurve blendCurve;

    private int leftBlinkIndex, rightBlinkIndex;
    private float nextBlinkTime;
    private float currentBlend = 0f;


    Quaternion lastValidHeadRotation = Quaternion.identity, lastHeadRotation, smoothDerivHead;


    Quaternion initialLeftEyeRotation, initialRightEyeRotation;

    Vector3 headInitialLocalOrientation;


    private void Awake()
    {
        headInitialLocalOrientation = headBone.parent.InverseTransformDirection(headBone.forward);
        lastValidHeadRotation = headBone.localRotation;
        lastHeadRotation = headBone.rotation;

        initialLeftEyeRotation = leftEyeBone.localRotation;
        initialRightEyeRotation = rightEyeBone.localRotation;
    }

    void Start()
    {
        // Find the blend shape indices
        leftBlinkIndex = skinnedMeshRenderer.sharedMesh.GetBlendShapeIndex(blinkingLeftBlendShapeName);
        rightBlinkIndex = skinnedMeshRenderer.sharedMesh.GetBlendShapeIndex(blinkingRightBlendShapeName);

        // Set the time for the first blink
        nextBlinkTime = Time.time + GetRandomBlinkInterval();
    }

    void LateUpdate()
    {
        if (lookAtTarget != null)
        {
            // Update blend factor regardless of the target being within range or not
            currentBlend = Mathf.MoveTowards(currentBlend, EnableLookAtTarget ? 1f : 0f, Time.deltaTime / blendingTransitionTime);

            var smoothBlend = blendCurve.Evaluate(currentBlend);

            // Apply the rotation blending based on the current blend factor
            ApplyLookAtRotation(headBone, lookAtTarget.position, headRotationCorrection, smoothBlend);
            ApplyLookAtRotation(leftEyeBone, lookAtTarget.position, eyeRotationCorrection, smoothBlend);
            ApplyLookAtRotation(rightEyeBone, lookAtTarget.position, eyeRotationCorrection, smoothBlend);
        }

        HandleBlinking();
    }


    public static Quaternion SmoothDampQuaternion(Quaternion rot, Quaternion target, ref Quaternion deriv, float time)
    {
        if (Time.deltaTime < Mathf.Epsilon) return rot;
        // account for double-cover
        var Dot = Quaternion.Dot(rot, target);
        var Multi = Dot > 0f ? 1f : -1f;
        target.x *= Multi;
        target.y *= Multi;
        target.z *= Multi;
        target.w *= Multi;
        // smooth damp (nlerp approx)
        var Result = new Vector4(
            Mathf.SmoothDamp(rot.x, target.x, ref deriv.x, time),
            Mathf.SmoothDamp(rot.y, target.y, ref deriv.y, time),
            Mathf.SmoothDamp(rot.z, target.z, ref deriv.z, time),
            Mathf.SmoothDamp(rot.w, target.w, ref deriv.w, time)
        ).normalized;

        // ensure deriv is tangent
        var derivError = Vector4.Project(new Vector4(deriv.x, deriv.y, deriv.z, deriv.w), Result);
        deriv.x -= derivError.x;
        deriv.y -= derivError.y;
        deriv.z -= derivError.z;
        deriv.w -= derivError.w;

        return new Quaternion(Result.x, Result.y, Result.z, Result.w);
    }

    void ApplyLookAtRotation(Transform bone, Vector3 targetPosition, Vector3 correctionEuler, float blendFactor)
    {
        Quaternion initialRotation = bone.rotation;
        Vector3 direction = targetPosition - bone.position;
        Quaternion correction = Quaternion.Euler(correctionEuler);
        Quaternion lookRotation = Quaternion.LookRotation(direction.normalized) * correction;

        if (bone==headBone) // Constrain headbone (a bit hacky frankly)
        {
            bone.rotation = lookRotation;

            float headAngle = Vector3.Angle(headInitialLocalOrientation, bone.parent.InverseTransformDirection(bone.forward));

            if (headAngle <= headRotationConstraintMax)
            {
                lastValidHeadRotation = bone.localRotation;
            }
            else
            {
                bone.localRotation = lastValidHeadRotation;
                lookRotation = bone.rotation;
            }
        }
        else if (bone==leftEyeBone)
        {
            bone.localRotation = initialLeftEyeRotation;    // Hacky and lazy... I know
            initialRotation = bone.rotation;
        }
        else if (bone == rightEyeBone)
        {
            bone.localRotation = initialRightEyeRotation;
            initialRotation = bone.rotation;
        }

        var wantedRotation = Quaternion.Slerp(initialRotation, lookRotation, blendFactor);

        if (bone==headBone)
        {
            if (blendFactor==0 && !smoothHeadInitialAnim)
                bone.rotation = wantedRotation;
            else
                bone.rotation = SmoothDampQuaternion(lastHeadRotation, wantedRotation, ref smoothDerivHead, smoothHeadMotionTime);

            lastHeadRotation = bone.rotation;
        }
        else bone.rotation = wantedRotation;
    }

    void HandleBlinking()
    {
        if (Time.time >= nextBlinkTime)
        {
            StartCoroutine(Blink());
            nextBlinkTime = Time.time + GetRandomBlinkInterval();
        }
    }

    IEnumerator Blink()
    {
        // Close eyes
        skinnedMeshRenderer.SetBlendShapeWeight(leftBlinkIndex, 100);
        skinnedMeshRenderer.SetBlendShapeWeight(rightBlinkIndex, 100);

        yield return new WaitForSeconds(randomEyeBlinkingSpeedSecs);

        // Open eyes
        skinnedMeshRenderer.SetBlendShapeWeight(leftBlinkIndex, 0);
        skinnedMeshRenderer.SetBlendShapeWeight(rightBlinkIndex, 0);
    }

    float GetRandomBlinkInterval()
    {
        return Random.Range(randomEyeBlinkingIntervalMinSecs, randomEyeBlinkingIntervalMaxSecs);
    }
}
