using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Assertions;
using Mujoco;



public class MujocoController : MonoBehaviour
{
    // Hints: https://github.com/google-deepmind/mujoco/issues/1168

    // unsafe MujocoLib calls:
    // MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data); to update the simulation state.
    // MujocoLib.mj_keyframe(MjScene.Instance.Model, MjScene.Instance.Data, qpos, qvel); to set the keyframe.
    // MujocoLib.mj_resetData(MjScene.Instance.Model, MjScene.Instance.Data); to reset the simulation state.

    // Mujoco MjScene callbacks:
    // MjScene.Instance.postInitEvent += (_, _) => SetReferenceData(); to subscribe to the control callback
    // MjScene.Instance.ctrlCallback += (_, _) => TrackReferenceData(); only once after the scene is initialized

    bool _initialized = false;

    [Header("Mujoco scene control")]
    [SerializeField, Tooltip("Reset the scene")]
    bool reset = false;

    [SerializeField, Tooltip("Reset the scene every N steps")]
    int resetEveryNSteps = 0;

    [Header("Observations")]
    [SerializeField, Tooltip("The root transform of the observed bodies")]
    protected Transform rootTransform;

    [SerializeField, Tooltip("Observation noise added")]
    float observationQPosNoise = 0.0f;

    [SerializeField, Tooltip("Observation qpos noise added")]
    float observationQVelNoise = 0.0f;

    public bool printObservations = false;
    public int referenceAnimationNbKeyframes = 65;  // 65: datasets/humanoid_20240621/Walk1LoopPupet.csv  TODO: get this from the animation? GetCurrentAnimatorStateInfo

    [Tooltip("Name in the Mujoco humanoid of the observed bodies")]
    public string[] observedBodiesNames = new string[] {
      "root",
      // "lhipjoint",
      "lfemur", "ltibia", "lfoot",
      // "rhipjoint",
      "rfemur", "rtibia", "rfoot",
      "lowerback", "upperback", "thorax",
      // "lowerneck", "upperneck",
      "head",
      "lclavicle", "lhumerus", "lradius",
      // "lwrist", "lhand", "lfingers", "lthumb",
      "rclavicle", "rhumerus", "rradius",
      // "rwrist", "rhand", "rfingers", "rthumb"
    };
    MjBody[] observedBodies;

    MjFreeJoint observedFreeJoint;

    [Header("Controller")]
    [SerializeField, Tooltip("Use a trained controller to control actions")]
    bool controlActuators = true;

    [SerializeField, Tooltip("Control every N frames")]
    int controlEveryNFrames = 4;

    [SerializeField, Tooltip("Print ctrl actions")]
    public bool printActions = false;

    [SerializeField, Tooltip("Residual control")]
    public bool residualCtrl;
    float[] _previousActions;

    InferenceController m_InferenceController = new InferenceController();
    // m_InferenceController.m_debug = true;

    [SerializeField, Tooltip("ONNX model filename in Assets/onnx/ (e.g., 'model.onnx')")]
    public string m_OnnxModelName;

    [Header("Reset to a reference pose")]
    [SerializeField, Tooltip("Reset the pose to the reference pose at the start of the simulation")]
    bool resetReferencePose = true;

    [SerializeField, Tooltip("qpos reset noise added")]
    float resetQPosNoise = 0.0f;

    [SerializeField, Tooltip("qvel reset noise added")]
    float resetQVelNoise = 0.0f;

    [SerializeField, Tooltip("Set the pose to the reference animation pose at each step")]
    bool trackReferenceAnimation = false;  // TODO: add reference animation fbx overlay

    public String textQPos = "";
    public String textQVel = "";

    // from mujoco_mjx/datasets/humanoid/20240904_Walk1LoopPupet_v2.csv
    // frame 0, time 1.036, phase 0.002579808:
    // original with ltoesx and rtoesx:
    // refQpos = new double[] { 0, 0, 0.9400951, -0.9995695, -0.02156333, -0.003565681, -0.01957105, 0.9923255, -0.1141019, 0.03339096, 0.03399702, 1.075073, -0.09433312, -0.1642327, 0.0143112, 0.994366, -0.1010224, 0.004276011, 0.03181672, 0.2723199, -0.02233809, -0.2923457, 0.006664778, 0.9997369, 0.02168362, -0.001371851, -0.007350602, 0.006419509, -0.03707707, 0.9995733, 0.0287744, -0.003497858, 0.003613454, 0.9984548, -0.05339517, 0.006678544, -0.01386929, 0.999696, 0.01293292, -0.0009754833, 0.02096928, 0.9999982, 0.001652459, -0.0005754796, -0.0008168545, -0.4732786, -0.005391825, 0.9260091, -0.1016256, -0.1292733, 0.3398055, 0.7360846, 0.4781029, -0.1125343, 0.9006159, -0.2634626, 0.1360236, -0.3177673, 0.4898295 };
    // refQvel = new double[] { 0.01234344, 1.640728, 0.3007002, 0.303107, 0.2941584, -0.9483926, -2.853675, 0.8424519, -0.4985424, -1.236117, 1.345729, -3.022408, 0.7145728, 3.120596, 0.2875017, -0.05651914, -1.588598, 0.7614285, -0.9376122, -0.206094, 0.182623, 0.07777398, -0.02382243, -0.1336379, 0.7065219, 0.01404312, 0.3949121, -0.4876356, 0.2470928, -0.03268477, -0.07668194, 0.2013675, -0.1213765, 0.05486931, -0.0310355, -0.05608315, -0.008744963, 0.06057458, 0.6784609, -1.471404, 0.7836313, 0.4190449, -0.6851594, -0.1978375, 0.6253303, 1.331013, -0.7973329, -0.7272571, 0.5573834 };
    // without ltoesx and rtoesx:
    // refQpos = new double[] { 0, 0, 0.9400951, -0.9995695, -0.02156333, -0.003565681, -0.01957105, 0.9923255, -0.1141019, 0.03339096, 0.03399702, 1.075073, -0.09433312, -0.1642327, 0.994366, -0.1010224, 0.004276011, 0.03181672, 0.2723199, -0.02233809, -0.2923457, 0.9997369, 0.02168362, -0.001371851, -0.007350602, 0.006419509, -0.03707707, 0.9995733, 0.0287744, -0.003497858, 0.003613454, 0.9984548, -0.05339517, 0.006678544, -0.01386929, 0.999696, 0.01293292, -0.0009754833, 0.02096928, 0.9999982, 0.001652459, -0.0005754796, -0.0008168545, -0.4732786, -0.005391825, 0.9260091, -0.1016256, -0.1292733, 0.3398055, 0.7360846, 0.4781029, -0.1125343, 0.9006159, -0.2634626, 0.1360236, -0.3177673, 0.4898295 };
    // refQvel = new double[] { 0.01234344, 1.640728, 0.3007002, 0.303107, 0.2941584, -0.9483926, -2.853675, 0.8424519, -0.4985424, -1.236117, 1.345729, -3.022408, 3.120596, 0.2875017, -0.05651914, -1.588598, 0.7614285, -0.9376122, 0.182623, 0.07777398, -0.02382243, -0.1336379, 0.7065219, 0.01404312, 0.3949121, -0.4876356, 0.2470928, -0.03268477, -0.07668194, 0.2013675, -0.1213765, 0.05486931, -0.0310355, -0.05608315, -0.008744963, 0.06057458, 0.6784609, -1.471404, 0.7836313, 0.4190449, -0.6851594, -0.1978375, 0.6253303, 1.331013, -0.7973329, -0.7272571, 0.5573834 };
    // without freejoint nor ltoesx and rtoesx:
    // refQpos = new double[] { 0.9923255, -0.1141019, 0.03339096, 0.03399702, 1.075073, -0.09433312, -0.1642327, 0.994366, -0.1010224, 0.004276011, 0.03181672, 0.2723199, -0.02233809, -0.2923457, 0.9997369, 0.02168362, -0.001371851, -0.007350602, 0.006419509, -0.03707707, 0.9995733, 0.0287744, -0.003497858, 0.003613454, 0.9984548, -0.05339517, 0.006678544, -0.01386929, 0.999696, 0.01293292, -0.0009754833, 0.02096928, 0.9999982, 0.001652459, -0.0005754796, -0.0008168545, -0.4732786, -0.005391825, 0.9260091, -0.1016256, -0.1292733, 0.3398055, 0.7360846, 0.4781029, -0.1125343, 0.9006159, -0.2634626, 0.1360236, -0.3177673, 0.4898295 };
    // refQvel = new double[] { -2.853675, 0.8424519, -0.4985424, -1.236117, 1.345729, -3.022408, 3.120596, 0.2875017, -0.05651914, -1.588598, 0.7614285, -0.9376122, 0.182623, 0.07777398, -0.02382243, -0.1336379, 0.7065219, 0.01404312, 0.3949121, -0.4876356, 0.2470928, -0.03268477, -0.07668194, 0.2013675, -0.1213765, 0.05486931, -0.0310355, -0.05608315, -0.008744963, 0.06057458, 0.6784609, -1.471404, 0.7836313, 0.4190449, -0.6851594, -0.1978375, 0.6253303, 1.331013, -0.7973329, -0.7272571, 0.5573834 };

    // from mujoco_mjx/datasets/humanoid/20250131_WalkManuelPupet.csv
    // frame 0, time 2.272, phase 0.002354741:
    // double[] refQPos = { 0, 0, 0.9978202, -0.9985735, -0.03849845, -0.03153073, 0.01935363, 0.9964961, -0.05695386, -0.05956004, -0.01429231, 0.3269216, 0.2183922, -0.1753309, 0.0001404175, 0.9878249, -0.1314404, -0.0646773, 0.05236543, 1.114809, -0.0818643, 0.00525574, 0.0005465609, 0.9989112, 0.02361097, -0.03985039, -0.005558345, 0.0007972679, 0.0670065, 0.9987456, -0.04800101, -0.009328504, -0.01077692, 0.9988696, 0.007541644, 0.04628637, -0.007756621, 0.9930182, -0.1093482, 0.04176228, -0.01462368, 0.995101, 0.0008489815, 0.03138713, -0.09374435, -0.1089541, -0.0254152, 0.8178275, -0.1438334, -0.5233119, 0.19135, 0.5175781, 0.07726137, -0.02416925, 0.8122957, -0.1298548, 0.5084004, -0.2546419, 0.3727783 };
    // double[] refQVel = { 0.02847583, 0.9934841, 0.1412814, 0.140749, -0.1691123, 0.104728, 1.761037, 0.1612097, -0.006858298, -0.8754562, -0.1501371, -0.6487623, -0.002195017, -1.613248, 0.4142419, 0.1654053, -0.7683008, 0.398263, -0.7829201, 0.001333462, 0.01396773, 1.057849, 0.2035933, -0.1228869, -1.138174, -0.0429314, 0.1346686, -0.1833574, -0.02217631, -0.1408479, 0.0505044, -0.04179897, 0.04114164, 0.004048275, -0.07290836, 0.04299735, 0.09624387, 0.227202, -0.2015896, -0.4580313, 0.5320219, -0.8007039, 0.4540882, 0.01256356, -0.1724312, 0.8008024, 0.973515, -0.4226166, -0.1427127 };

    public double[] refQPos = { 0, 0, 0.9400951, -0.9995695, -0.02156333, -0.003565681, -0.01957105, 0.9923255, -0.1141019, 0.03339096, 0.03399702, 1.075073, -0.09433312, -0.1642327, 0.994366, -0.1010224, 0.004276011, 0.03181672, 0.2723199, -0.02233809, -0.2923457, 0.9997369, 0.02168362, -0.001371851, -0.007350602, 0.006419509, -0.03707707, 0.9995733, 0.0287744, -0.003497858, 0.003613454, 0.9984548, -0.05339517, 0.006678544, -0.01386929, 0.999696, 0.01293292, -0.0009754833, 0.02096928, 0.9999982, 0.001652459, -0.0005754796, -0.0008168545, -0.4732786, -0.005391825, 0.9260091, -0.1016256, -0.1292733, 0.3398055, 0.7360846, 0.4781029, -0.1125343, 0.9006159, -0.2634626, 0.1360236, -0.3177673, 0.4898295 };
    public double[] refQVel = { 0.01234344, 1.640728, 0.3007002, 0.303107, 0.2941584, -0.9483926, -2.853675, 0.8424519, -0.4985424, -1.236117, 1.345729, -3.022408, 3.120596, 0.2875017, -0.05651914, -1.588598, 0.7614285, -0.9376122, 0.182623, 0.07777398, -0.02382243, -0.1336379, 0.7065219, 0.01404312, 0.3949121, -0.4876356, 0.2470928, -0.03268477, -0.07668194, 0.2013675, -0.1213765, 0.05486931, -0.0310355, -0.05608315, -0.008744963, 0.06057458, 0.6784609, -1.471404, 0.7836313, 0.4190449, -0.6851594, -0.1978375, 0.6253303, 1.331013, -0.7973329, -0.7272571, 0.5573834 };

    unsafe void SetMjKeyframe(double[] qpos, double[] qvel)
    {
        for (int i = 0; i < qpos.Length; i++)
        {
            MjScene.Instance.Data->qpos[i] = qpos[i] + UnityEngine.Random.Range (-resetQPosNoise, +resetQPosNoise);
        }

        for (int i = 0; i < qvel.Length; i++)
        {
            MjScene.Instance.Data->qvel[i] = qvel[i] + UnityEngine.Random.Range (-resetQVelNoise, +resetQVelNoise);
        }
    }

    public unsafe void SetRefPose()
    {
        SetMjKeyframe(refQPos, refQVel);
        MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data);
    }

    public unsafe void TrackRefPose()
    {
        Debug.Log("TODO: TrackRefPose() parse reference animation SetMjKeyframe()");
        //var qpos = GetQPos(Time.fixedTimeAsDouble) ; // Function you need to define that grabs the best QPos vector from the reference data
        //var qvel = GetQVel(Time.fixedTimeAsDouble);  // Function you need to define that grabs the best QVel vector from the reference data
        SetMjKeyframe(refQPos, refQVel);
        MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data);
    }

    protected MjBody[] FilterBodies(string[] names)
    {
        // observedBodiesNames.remove('root')  # drop root from list
        MjBody[] candidates = rootTransform.GetComponentsInChildren<MjBody>().
            Where(mjb => mjb.GetComponentInChildren<MjFreeJoint>(true) == null).
            ToArray();
        List<MjBody> bodies = new List<MjBody>();

        foreach (string bodyname in observedBodiesNames)
        {
            // Debug.Log(bodyname);
            if (bodyname == "root")
            {
                bodies.Add(rootTransform.GetComponent<MjBody>());
            }
            else
            {
                bodies.Add(candidates.First(x => x.name.Contains(bodyname)));
            }

        }
        return bodies.OrderBy(x => x.MujocoId).ToArray();
    }

    protected MjBaseJoint[] FilterJoints()
    {
        MjBaseJoint[] joints = rootTransform.GetComponentsInChildren<MjBaseJoint>().Where(x => !x.GetComponent<MjFreeJoint>()).ToArray();
        return joints.OrderBy(x => x.MujocoId).ToArray();
    }

    unsafe int GetObsSize() //see function GetRagdollObservations
    {
        int obsSize = (int) (MjScene.Instance.Model->nq - 2
                    + MjScene.Instance.Model->nv
                    + FilterBodies(observedBodiesNames).Count() * 6  // com-based velocity (rot:lin) (nbody x 6)
                    + 1  // phase
                    + FilterBodies(observedBodiesNames).Count() * 10  // com-based body inertia and mass (nbody x 10)
                    + m_InferenceController.m_outputSize  // last action  41 or 43
                    // + MjScene.Instance.Model->nv  // qfrc_actuator
        )
                    ;
        return obsSize;
    }

    float _currentFrame = 0;
    float _currentCtrlStep = 0;
    protected float GetPhase()
    {
        // return animator.GetCurrentAnimatorStateInfo(0).normalizedTime;
        if (_currentCtrlStep >= referenceAnimationNbKeyframes)
            _currentCtrlStep = 0;
        // Debug.Log("phase: " + _currentCtrlStep / referenceAnimationNbKeyframes + " ctrlStep: " + _currentCtrlStep + " refNbKeyframes: " + referenceAnimationNbKeyframes);
        return _currentCtrlStep / referenceAnimationNbKeyframes;
    }

    unsafe float[] GetObs()
    {
        /*
        def _get_obs(self, data: mjx.Data, state_info: Dict[str, Any]) -> jax.Array:
            obs_bodies_names = [
            'root', 'lfemur', 'ltibia', 'lfoot', 'rfemur', 'rtibia', 'rfoot',
            'lowerback', 'upperback', 'thorax', 'head', 'lclavicle',
            'lhumerus', 'lradius', 'rclavicle', 'rhumerus', 'rradius']
            obs_bodies_index = [1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 23, 24, 25]

            obs_list = list()

            obs_list.append(data.qpos[2:])
            obs_list.append(data.qvel)

            # cvel integrate both 0. bodies linear velocity and angular velocity in mujoco world frame
            obs_list.append(data.cvel[self.obs_bodies_index].ravel())  # com-based velocity (rot:lin) (nbody x 6)

            # Phase
            # `sensor.AddObservation(animator.GetCurrentAnimatorStateInfo(0).normalizedTime % 1);`
            # `GetPhase() % 1`  # 1 is the end of animation
            phase = jp.array( state_info['current_keyframe_index'] / len(self.ref_data) ).reshape((1))
            obs_list.append(phase)

            # cinert excluded — constant, causes Unity divergence

            # obs_list.append(data.qfrc_actuator)

            # command
            # obs_list.append(state_info['command'] * jp.array([2.0, 2.0, 0.25]))

            # last action
            obs_list.append(state_info['last_act'])  # 41 or 43

            obs = jnp.concatenate(obs_list)
            return obs
        */
        // var observations = new Tensor<float>(new TensorShape(1, getObservationSize()));
        var obs = new List<float>();

        // qpos
        for (int i = 2; i < MjScene.Instance.Model->nq; i++)
        {
            obs.Add((float)MjScene.Instance.Data->qpos[i] + UnityEngine.Random.Range (-observationQPosNoise, observationQPosNoise));
        }

        // qvel
        for (int i = 0; i < MjScene.Instance.Model->nv; i++)
        {
            obs.Add((float)MjScene.Instance.Data->qvel[i] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise));
        }

        // com-based velocity (rot:lin) (nbody x 6)
        foreach (MjBody bd in observedBodies)
        {
            double[] bd_cvel = new double[]{MjScene.Instance.Data->cvel[6 * bd.MujocoId] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
                                            MjScene.Instance.Data->cvel[6 * bd.MujocoId+1] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
                                            MjScene.Instance.Data->cvel[6 * bd.MujocoId+2] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
                                            MjScene.Instance.Data->cvel[6 * bd.MujocoId+3] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
                                            MjScene.Instance.Data->cvel[6 * bd.MujocoId+4] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
                                            MjScene.Instance.Data->cvel[6 * bd.MujocoId+5] + UnityEngine.Random.Range (-observationQVelNoise, observationQVelNoise),
            };
            //Debug.Log("bd.MujocoId: " + bd.MujocoId + " bd_cvel: " + string.Join(", ", bd_cvel));
            obs.AddRange(bd_cvel.Select(x => (float)x).ToArray());
        }

        // Phase
        obs.Add(GetPhase());

        // cinert excluded — constant derived from model mass properties,
        // Unity float32 scene serialization causes ~7e-6 differences that the NN
        // EmpiricalNormalization amplifies ~100,000x into action divergence.

        // qfrc_actuator
        // obs_list.append(data.qfrc_actuator)
        // for (int i = 0; i < MjScene.Instance.Model->nv; i++)
        // {
        //     obs.Add((float)MjScene.Instance.Data->qfrc_actuator[i]);
        // }

        // command
        // # obs_list.append(state_info['command'] * jp.array([2.0, 2.0, 0.25]))

        // last action
        for (int i = 0; i < MjScene.Instance.Model->nu; i++)  // Don't use MjScene.Instance.Model->na=0
        {
            if (_previousActions != null)
            {
                //Debug.Log("frame: " + _currentFrame + " ctrlStep: " + _currentCtrlStep + " phase: " + GetPhase() + " ctrl[" + i +"]: " + (float)MjScene.Instance.Data->ctrl[i]);
                obs.Add((float)MjScene.Instance.Data->ctrl[i]);
                // observations.Add((float)MjScene.Instance.Data->actuator_force[i]);
            }
            else
            {
                obs.Add(0.0f);
            }
        }

        if (printObservations)
        {
            Debug.Log("observations: \n " + readablePrint(obs));
            // Debug.Log("obs indices: " + readablePrint(observedBodies.Select(x => (float)x.MujocoId).ToList()));
        }

        return obs.ToArray();
    }

    unsafe void OnPreUpdate()
    {
        // if (!_initialized)
        //     return;
        if((resetEveryNSteps > 0) && (_currentFrame % (controlEveryNFrames * resetEveryNSteps) == 0))
        {
            Reset();
        }
        // else if (controlActuators && (_currentFrame % controlEveryNFrames == 0))
        // {
        //     var actions = m_InferenceController.Infer( GetObs() );

        //     // double[] obs = {0.941, -0.999, -0.021, -0.009, -0.013,  0.988, -0.142,  0.035,  0.027,  1.053, -0.074, -0.162,  0.997, -0.082,  0.006,  0.027,  0.261,
        //     //           -0.023, -0.294,  0.999,  0.016,  0.003, -0.01 ,  0.001, -0.035,  1.0  ,  0.034, -0.003,  0.001,  1.0  , -0.059,  0.01 , -0.013,  0.999,
        //     //            0.017,  0.001,  0.02 ,  1.001,  0.002, -0.003, -0.005, -0.447,  0.013,  0.922, -0.115, -0.136,  0.347,  0.729,  0.45 , -0.099,  0.895,
        //     //           -0.262,  0.132, -0.333,  0.523, -0.01 ,  1.687,  0.085, -0.123,  0.941, -0.978, -3.15 ,  0.255, -1.608, -1.448,  1.172,  0.278,  2.263,
        //     //            0.274, -0.879, -0.31 , -0.078,  0.009, -0.462,  0.333, -0.318, -0.518,  0.152,  0.343,  0.087, -0.599, -0.578,  0.613,  0.291,  0.583,
        //     //            0.027,  0.064,  0.42 ,  0.182, -0.483,  2.098,  1.191, -1.905, -0.351,  1.244, -0.346, -2.273,  0.756,  0.503,  0.232, -1.887,  2.428,
        //     //           -0.159,  0.908, -0.896,  0.021,  1.685,  0.138,  3.179, -0.256, -1.291, -0.075,  1.389,  0.204,  4.562, -0.104, -1.374, -0.015,  0.745,
        //     //           -0.003,  4.243,  0.687, -0.5  ,  0.462,  1.091, -0.143, -2.421, -0.023, -0.619, -0.048,  1.835,  0.078, -1.929, -0.002, -0.654, -0.04 ,
        //     //            1.604,  0.032, -1.905, -0.002, -0.731, -0.05 ,  1.585,  0.028,  0.278,  0.579, -0.548,  0.01 ,  1.686,  0.153,  0.293,  0.104, -0.414,
        //     //            0.065,  1.687,  0.145, -0.047, -0.389, -0.317,  0.178,  1.602,  0.126, -0.532, -0.633,  0.504,  0.344,  1.285,  0.11 , -0.553,  1.542,
        //     //            0.644, -0.533,  1.418,  0.127, -2.097, -0.113,  0.889,  0.044,  0.919,  0.409, -2.463,  0.024,  1.028,  0.024,  0.925,  0.359,  0.305,
        //     //           -2.387,  0.561,  0.849,  1.718,  0.119,  1.569, -0.975,  0.497,  0.355,  2.18 ,  0.473,  3.781, -0.717,  0.961,  0.261,  2.278,  0.857,
        //     //            0.002,  0.063,  0.092,  0.089,  0.003,  0.004, -0.013,  0.085, -0.306, -0.33 ,  8.588,  0.681,  0.722,  0.157,  0.064, -0.224,  0.175,
        //     //           -0.792,  0.524, -1.892,  7.048,  0.816,  0.833,  0.05 , -0.002, -0.161, -0.017, -0.263, -0.005, -1.282,  2.105,  0.502,  0.502,  0.023,
        //     //           -0.012, -0.072, -0.066, -0.092, -0.086, -0.607,  0.758,  0.7  ,  0.729,  0.109, -0.039,  0.172,  0.143,  0.655,  0.431, -1.953,  7.048,
        //     //            1.011,  1.002,  0.028, -0.012,  0.087,  0.132,  0.131,  0.194, -1.422,  2.105,  0.615,  0.601,  0.018, -0.006,  0.032,  0.091,  0.033,
        //     //            0.102, -0.676,  0.76 ,  0.041,  0.048,  0.029, -0.001, -0.002,  0.009,  0.036, -0.13 ,  0.317,  4.635,  0.2  ,  0.207,  0.036, -0.0  ,
        //     //           -0.009,  0.026,  0.056, -0.141,  0.971,  5.345,  0.621,  0.643,  0.055,  0.001, -0.018,  0.045,  0.066, -0.154,  2.005,  6.824,  1.55 ,
        //     //            1.551,  0.018,  0.001, -0.026,  0.03 ,  0.046, -0.046,  2.46 ,  3.96 ,  0.239,  0.259,  0.029, -0.003,  0.058,  0.021, -0.173, -0.057,
        //     //            0.674,  1.942,  0.097,  0.198,  0.103, -0.009,  0.088,  0.008, -0.406, -0.043,  0.379,  1.686,  0.001,  0.053,  0.051,  0.006,  0.003,
        //     //           -0.001, -0.174,  0.016,  0.012,  0.577,  0.241,  0.264,  0.037,  0.007, -0.074,  0.025,  0.21 , -0.077,  0.671,  1.944,  0.116,  0.2  ,
        //     //            0.116,  0.041, -0.089,  0.032,  0.411, -0.157,  0.386,  1.689,  0.012,  0.053,  0.057,  0.021, -0.003, -0.001,  0.166, -0.074,  0.006,
        //     //            0.574, -0.0  ,  0.0  , -0.002,  0.0  ,  0.002, -0.001, -0.0  , -0.0  ,  0.001,  0.002,  0.001,  0.001, -0.0  ,  0.002,  0.0  ,  0.001,
        //     //            0.0  , -0.001,  0.0  , -0.0  ,  0.002,  0.002,  0.0  , -0.0  , -0.002, -0.002, -0.001,  0.0  , -0.001,  0.001, -0.001, -0.002,  0.001,
        //     //            0.001, -0.001, -0.001, -0.001, -0.001,  0.001, -0.001,  0.001};
        //     // float[] fobs = obs.Select(x => (float)x).ToArray();
        //     // Debug.Log("fobs: " + string.Join(", ", fobs));
        //     // var actions = m_InferenceController.Infer( fobs );
        //     // Debug.Log("actions: " + string.Join(", ", actions));
        //     // ctrl: [ 0.018, -0.021,  0.018, -0.097,  0.113, -0.159,  0.075, -0.093, -0.068,  0.04 , -0.045,  0.081, -0.   , -0.042,  0.059, -0.016, -0.017,
        //     //        -0.047, -0.018,  0.009, -0.054, -0.138,  0.168,  0.222,  0.06 , -0.043, -0.   ,  0.066, -0.006, -0.08 ,  0.078,  0.023, -0.066, -0.034,
        //     //         0.035,  0.011,  0.014,  0.068,  0.012, -0.095, -0.019], dtype=float32)
        //     // actions-0.019, -0.005, -0.097, -0.146,  0.126, -0.157,  0.077, -0.093, -0.0755, 0.055, -0.044, 0.0185, 0.0179, -0.078, 0.0351, 0.0143, -0.0039,
        //     //        -0.042, -0.021, 0.02577746, -0.04148592, -0.1284746, 0.2075265, 0.243165, 0.0522978, -0.1309809, 0.01284081, 0.03880338, 0.01504726, -0.03163128, 0.06349095, 0.0286948, -0.03368823, -0.02246371, 0.04793265, -0.002949989, 0.0306528, 0.06517604, 0.01186018, -0.01421736, 0.01073388

        //     // TODO: fix na=0
        //     // state.obs: [ 0.905 -0.998 -0.015 -0.011 -0.058  0.994  0.106  0.015  0.012  0.342 -0.284 -0.46   0.965 -0.261  0.012 -0.02   0.021 -0.19  -0.378  1
        //     // observations: 
        //     // 0.9400951  -0.9995695  -0.02156333  -0.003565681  -0.01957105  0.9923255  -0.1141019  0.03339096  0.03399702  1.075073  -0.09433312  -0.1642327  0.994366  -0.1010224  0.004276011    
        //     // 0.03181672  0.2723199  -0.02233809  -0.2923457  0.9997369  0.02168362  -0.001371851  -0.007350602  0.006419509  -0.03707707  0.9995733  0.0287744  -0.003497858  0.003613454    
        //     // 0.9984548  -0.05339517  0.006678544  -0.01386929  0.999696  0.01293292  -0.0009754833  0.02096928  0.9999982  0.001652459  -0.0005754796  -0.0008168545  -0.4732786  -0.005391825    
        //     // 0.9260091  -0.1016256  -0.1292733  0.3398055  0.7360846  0.4781029  -0.1125343  0.9006159  -0.2634626  0.1360236  -0.3177673  0.4898295  0.01234344  1.640728    
        //     // 0.3007002  0.303107  0.2941584  -0.9483926  -2.853675  0.8424519  -0.4985424  -1.236117  1.345729  -3.022408  3.120596  0.2875017  -0.05651914  -1.588598    
        //     // 0.7614285  -0.9376122  0.182623  0.07777398  -0.02382243  -0.1336379  0.7065219  0.01404312  0.3949121  -0.4876356  0.2470928  -0.03268477  -0.07668194  0.2013675    
        //     // -0.1213765  0.05486931  -0.0310355  -0.05608315  -0.008744963  0.06057458  0.6784609  -1.471404  0.7836313  0.4190449  -0.6851594  -0.1978375  0.6253303  1.331013    
        //     // -0.7973329  -0.7272571  0.5573834  0.2838424  0.3463163  -0.9366696  0.04347399  1.653778  0.3149588  3.23693  -0.02268412  -0.441854  0.02098143  1.471547    
        //     // 0.3133003  4.462303  0.1201795  -0.5195431  0.07840252  0.8897602  0.1491337  7.427542  1.238326  0.4307449  0.7523528  -1.241248  0.5535957  -2.79939    
        //     // 0.04539461  -0.4601235  0.02946437  1.8444  0.3446881  -1.217036  0.1356058  -0.5681115  0.05923348  1.108135  0.1658342  -0.2315775  0.1905739  0.128122    
        //     // 0.1810519  0.2011753  0.06501571  0.1015589  0.3158796  -0.8604215  0.04096594  1.650866  0.3078006  0.1050307  0.1823552  -0.1538867  0.02539982  1.644805    
        //     // 0.3067316  0.08940003  -0.281625  0.2685104  0.1171316  1.637505  0.3021078  -0.3302796  -0.3087952  0.05359435  0.1297345  1.480183  0.2891786  -0.2160186    
        //     // -0.1839226  0.8694698  0.06264986  1.524553  0.2927826  -1.201365  -0.8769675  2.095637  0.2805658  1.414759  0.4058427  -1.801112  -0.6499842  2.336938    
        //     // 0.2553744  1.430041  0.3288546  0.3786427  -0.4495036  0.8327205  0.1573284  1.73413  0.3102512  2.034633  -0.6070303  0.4214787  0.2306408  2.397666    
        //     // 0.3512977  2.577843  -0.5453482  0.530082  0.2086871  2.421491  0.4475732  0  0.06217658  0.09087075  0.08906039  0.001523193  0.003539104  -0.01163755    
        //     // 0.08598223  -0.3038298  -0.3291774  8.58702  0.683782  0.7360156  0.1453568  0.05483414  -0.2262991  0.154974  -0.7943393  0.4615897  -1.91664  7.047062    
        //     // 0.809391  0.8243635  0.05062881  -0.006121976  -0.1566125  -0.04939302  -0.2591693  -0.05661936  -1.277765  2.103387  0.4964953  0.4895472  0.02880957  -0.01302406    
        //     // -0.07002419  -0.08816402  -0.08820944  -0.1126203  -0.6019724  0.7592199  0.697625  0.7198335  0.1190805  -0.04316933  0.1720087  0.1604225  0.6589827  0.4854915    
        //     // -1.935654  7.047055  1.010036  0.992626  0.0364986  -0.01503643  0.0884673  0.1567931  0.1344313  0.2343402  -1.41534  2.103386  0.6130943  0.5946192    
        //     // 0.02335329  -0.005665918  0.03232849  0.1046391  0.03656098  0.118662  -0.6704462  0.7592193  0.03998641  0.0470676  0.02907346  0.0004867982  -0.002219864  0.008734255    
        //     // 0.03127226  -0.1281188  0.3159888  4.633421  0.1989142  0.2082164  0.03548621  0.00125622  -0.008854344  0.02486242  0.04862477  -0.1369056  0.9704575  5.343854    
        //     // 0.6209245  0.6407914  0.05369104  0.001487131  -0.01780908  0.04301868  0.06094122  -0.1462716  2.006872  6.823596  1.549583  1.549732  0.01634234  0.0005234012    
        //     // -0.03042044  0.02639182  0.04883528  -0.04233753  2.461655  3.961844  0.2379542  0.2575606  0.02750559  -0.00431366  0.058834  0.01829735  -0.1718023  -0.05294098    
        //     // 0.670801  1.94386  0.09583165  0.1963688  0.1031426  -0.00757509  0.08662876  0.007111323  -0.4092785  -0.0314051  0.3741364  1.684699  0.003443207  0.05363902    
        //     // 0.05393684  0.00714128  0.004090649  0.0003650271  -0.1730758  0.02353734  0.01394405  0.5767967  0.2372681  0.2628298  0.03671147  0.008729804  -0.07173852  0.02647525    
        //     // 0.210405  -0.07720128  0.6674312  1.94386  0.1132303  0.1950055  0.11747  0.0399782  -0.08855752  0.0319359  0.4076866  -0.1615838  0.3778114  1.691115    
        //     // 0.01280498  0.05001307  0.05886449  0.02256834  -0.001246932  0.0009527818  0.1658783  -0.0783704  0.005489949  0.575051  0  0  0  0    
        //     // 0  0  0  0  0  0  0  0  0  0  0  0  0  0    
        //     // 0  0  0  0  0  0  0  0  0  0  0  0  0  0    
        //     // 0  0  0  0  0  0  0  0  0  
        //     // state.obs: [ 0.905 -0.998 -0.015 -0.011 -0.058  0.994  0.106  0.015  0.012  0.342 -0.284 -0.46   0.965 -0.261  0.012 -0.02   0.021 -0.19  -0.378  1.     0.025
        //     // -0.006  0.005 -0.007 -0.114  0.999  0.035 -0.024 -0.006  0.999 -0.026  0.01  -0.017  1.    -0.012  0.012  0.019  1.     0.     0.004 -0.001 -0.475
        //     // -0.018  0.936 -0.08  -0.123  0.32   1.099  0.482 -0.181  0.893 -0.27   0.173 -0.315  0.338  0.08   1.731 -0.372 -0.054  0.06   0.548  1.147 -0.464
        //     // 0.393  1.657  0.102  0.792 -1.26  -0.715 -0.188  0.722  0.646  0.197  0.006 -0.018  0.014  0.099 -0.297 -0.039 -0.189  0.085 -0.42  -0.146 -0.059
        //     // 0.107  0.041 -0.331  0.035 -0.012 -0.006 -0.038 -0.601  0.754  0.422 -0.497  0.651  0.036 -0.472 -1.208  0.161  0.508  0.863 -0.048  0.037  0.551
        //     // 0.056  1.728 -0.373 -1.249  0.168  0.076  0.069  1.777 -0.391 -2.888 -0.072  0.152 -0.052  2.573 -0.491 -3.675  0.059  0.164  0.054  3.236 -0.728
        //     // 1.191  0.419 -0.124  0.075  1.686 -0.362  0.475  0.326 -0.141  0.031  1.995 -0.201  0.308  0.003  0.427  0.032  2.093 -0.145 -0.056  0.05   0.533
        //     // 0.057  1.728 -0.374 -0.073  0.141  0.234  0.061  1.728 -0.374 -0.031  0.206  0.038  0.055  1.74  -0.371  0.245 -0.208 -0.058  0.232  1.819 -0.366
        //     // 0.234  0.105 -0.492  0.106  1.837 -0.364  1.044  0.674 -0.373 -0.091  2.138 -0.468  1.584  0.422 -0.632 -0.069  2.109 -0.394 -0.253  0.217 -0.38
        //     // 0.064  1.668 -0.378 -1.559  0.346 -0.523  0.028  1.25  -0.434 -0.708  0.407 -0.39  -0.004  1.305 -0.25   0.723  0.071  0.094  0.093 -0.003  0.002
        //     // -0.016  0.024 -0.359 -0.379  8.587  0.703  0.771  0.116 -0.031 -0.218 -0.101 -0.769 -0.283 -1.983  7.047  1.004  0.953  0.1   -0.039 -0.146 -0.26
        //     // -0.223 -0.376 -1.38   2.103  0.6    0.561  0.053 -0.017 -0.06  -0.154 -0.071 -0.181 -0.648  0.759  0.718  0.624  0.219 -0.076  0.155  0.285  0.618
        //     // 0.902 -1.819  7.047  1.04   0.801  0.261 -0.049  0.087  0.444  0.145  0.713 -1.27   2.103  0.614  0.436  0.185 -0.024  0.036  0.278  0.048  0.37
        //     // -0.572  0.759  0.038  0.043  0.03  -0.001 -0.     0.009  0.008 -0.15   0.289  4.633  0.188  0.196  0.036  0.001 -0.008  0.026  0.047 -0.147  0.938
        //     // 5.344  0.595  0.615  0.054  0.003 -0.022  0.04   0.076 -0.139  1.962  6.824  1.511  1.512  0.016 -0.    -0.032 -0.018  0.053  0.029  2.431  3.962
        //     // 0.229  0.248  0.026 -0.002  0.056  0.012 -0.167 -0.036  0.658  1.944  0.092  0.196  0.106  0.     0.086  0.    -0.415  0.001  0.368  1.685  0.007
        //     // 0.051  0.055  0.014  0.008 -0.001 -0.168  0.047  0.026  0.577  0.231  0.255  0.038  0.011 -0.071  0.031  0.212 -0.093  0.656  1.944  0.128  0.188
        //     // 0.126  0.053 -0.087  0.044  0.394 -0.221  0.379  1.691  0.028  0.045  0.069  0.033 -0.002  0.002  0.156 -0.123  0.01   0.575  0.     0.     0.
        //     // 0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.
        //     // 0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.     0.   ]
        //     // actions: -0.008997439  -0.01822576  -0.1173601  -0.1589664  0.1591908  -0.1515818  0.05396034  -0.1675693  0.01112773  0.05038263  -0.07472512  -0.0135055  0.02080752  -0.1132536  0.04224525    
        //     // 0.002482031  -0.07211223  -0.01788927  0.01203205  0.05059492  -0.03221064  -0.1542394  0.217497  0.1701325  0.0828122  -0.1397866  0.0386253  -0.01124754  -0.02571303    
        //     //0.00367998  0.01518812  0.1039071  0.02707506  -0.0009331225  0.03169445  -0.02446692  -0.005132637  0.03689868  0.0446344  0.009392022  0.01769681  
        //     // ctrl: [-0.017 -0.05  -0.026 -0.227  0.049 -0.303  0.038  0.18   0.367  0.119 -0.046  0.005  0.01  -0.349  0.066 -0.024 -0.161  0.054  0.047  0.108 -0.116
        //     // -0.435  0.063  0.45  -0.059 -0.196 -0.063 -0.041  0.013 -0.011  0.035  0.109  0.116 -0.066 -0.001  0.004 -0.015 -0.047  0.014  0.035  0.174]

        //     for (int i = 0; i < actions.Length; i++)
        //     {
        //         if (residualCtrl && (_previousActions != null))
        //         {
        //             MjScene.Instance.Data->ctrl[i] = actions[i] + _previousActions[i];
        //         }
        //         else
        //         {
        //             MjScene.Instance.Data->ctrl[i] = actions[i];
        //         }
        //     }
        //     foreach (var comp in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
        //     {
        //         // Update the actuator GameObject
        //         comp.Control = (float)MjScene.Instance.Data->ctrl[comp.MujocoId];
        //     }

        //     if (printActions)
        //     {
        //         Debug.Log("currentFrame: " + _currentFrame + " _currentCtrlStep: " + _currentCtrlStep);
        //         if (residualCtrl && (_previousActions != null))
        //         {
        //             Debug.Log("previousActions: " + readablePrint(_previousActions.ToList()));
        //         }
        //         Debug.Log("actions: " + readablePrint(actions.ToList()));
        //     }

        //     if (residualCtrl)
        //     {
        //         _previousActions = actions;
        //     }
        //     _currentCtrlStep ++;
        // }
        // _currentFrame ++;
    }

    unsafe void OnCtrl()
    {
        if (trackReferenceAnimation) {
            TrackRefPose();
        }
        else {
            if (!_initialized)
                return;
            if (controlActuators && (_currentFrame % controlEveryNFrames == 0))
            {
                var actions = m_InferenceController.Infer( GetObs() );

                for (int i = 0; i < actions.Length; i++)
                {
                    if (residualCtrl && (_previousActions != null))
                    {
                        MjScene.Instance.Data->ctrl[i] = actions[i] + _previousActions[i];
                    }
                    else
                    {
                        MjScene.Instance.Data->ctrl[i] = actions[i];
                    }
                }
                foreach (var comp in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
                {
                    // Update the actuator GameObject
                    comp.Control = (float)MjScene.Instance.Data->ctrl[comp.MujocoId];
                }

                if (printActions)
                {
                    if (residualCtrl && (_previousActions != null))
                    {
                        Debug.Log("previousActions: " + readablePrint(_previousActions.ToList()));
                    }
                    Debug.Log("actions: " + readablePrint(actions.ToList()));
                }

                if (residualCtrl)
                {
                    _previousActions = actions;
                }
                _currentCtrlStep ++;
            }
            _currentFrame ++;
        }
    }

    public unsafe void OnPostInit()
    {
        if (MjScene.Instance.Model != null)
        {
            observedBodies = FilterBodies(observedBodiesNames);
            observedFreeJoint = rootTransform.GetComponentInChildren<MjFreeJoint>();

            Assert.AreEqual(MjScene.Instance.Model->nq, refQPos.Length, "refQPos length:" + refQPos.Length + " != mjModel->nq:" + MjScene.Instance.Model->nq);
            Assert.AreEqual(MjScene.Instance.Model->nv, refQVel.Length, "refQVel length:" + refQVel.Length + " != mjModel->nv:" + MjScene.Instance.Model->nv);

            Reset();

            if (MjScene.Instance.Data != null)  
            {
                if (controlActuators)
                {
                    Assert.AreEqual(GetObsSize(), GetObs().ToList().Count, "GetObsSize():" + GetObsSize() + " != GetObs().ToList().Count:" + GetObs().ToList().Count);
                    var actions = m_InferenceController.Infer( GetObs() );
                    Assert.AreEqual(MjScene.Instance.Model->nu, actions.Length, "MjScene.Instance.Model->nu:" + MjScene.Instance.Model->nu + " != actions.Length:" + actions.Length);
                }
                // Subscribe to the PreUpdate callback for Reset after N steps
                // MjScene.Instance.preUpdateEvent += (_, _) => OnPreUpdate();  // TODO: fix preUpdateEvent ot ctrlCallback
                // Subscribe to the control callback
                MjScene.Instance.ctrlCallback += (_, _) => OnCtrl();
            }
            else {
                throw new Exception("MjScene.Instance.Data == null");
            }

            _initialized = true;
        }
        else {
            throw new Exception("MjScene.Instance.Model == null");
        }
    }

    unsafe void Awake()  // Must register MjScene.Instance callbacks before Start()
    {
        m_InferenceController.m_OnnxModelName = m_OnnxModelName;
        m_InferenceController.SetupInferenceEngine();

        if (textQPos.Length > 0 || textQVel.Length > 0)
        {
            string qposText = textQPos.Replace("\n", "").Replace(" ", "");
            string[] qposNumbers = qposText.Split(new char[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            refQPos = qposNumbers.Select(double.Parse).ToArray();

            string qvelText = textQVel.Replace("\n", "").Replace(" ", "");
            string[] qvelNumbers = qvelText.Split(new char[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            refQVel = qvelNumbers.Select(double.Parse).ToArray(); 
        }

        if (MjScene.InstanceExists)
        {
            // Subscribe to the postInit callback
            MjScene.Instance.postInitEvent += (_, _) => OnPostInit();
            // TODO: fix bal joint limit?
            // MjScene.Instance.preUpdateEvent += (_, _) => OnPreUpdate();  // TODO: fix preUpdateEvent ot ctrlCallback
            // MjScene.Instance.sceneCreatedCallback += OnSceneCreated;
            // MjScene.Instance.postUpdateEvent += OnStep;
        }
        else {
            throw new Exception("No MjScene.Instance");
        }
    }

    unsafe void Reset()
    {
        if (MjScene.Instance.Data != null)
        {
            // update unity transforms according to qpos0, so they're ready to create the new MJCF
            MujocoLib.mj_resetData(MjScene.Instance.Model, MjScene.Instance.Data);
        }
        else {
            Debug.Log("MjScene.Instance.Data == null, skipping reset");
            return;
        }

        // Reset actuators
        foreach (var comp in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
        {
            MjScene.Instance.Data->ctrl[comp.MujocoId] = 0.0f;
            comp.Control = 0.0f;
            if (_previousActions != null)
                _previousActions[comp.MujocoId] = 0.0f;
        }

        if (resetReferencePose) {
            SetRefPose();
        }
        else
        {
            MujocoLib.mj_kinematics(MjScene.Instance.Model, MjScene.Instance.Data);
        }

        _currentFrame = 0;
        _currentCtrlStep = 0;
        MjScene.Instance.SyncUnityToMjState();
        reset = false;
    }

    private void OnValidate()
    {
        if (_initialized)
        {
            if (reset)
            {
                Reset();
            }
        }
        else
        {
            reset = false;
        }
    }

    string readablePrint(List<float> input)
    {
        string result = "";
        for (int i = 0; i < input.Count; i++)
        {
            result += input[i].ToString() + "  ";
            if (i % 14 == 0)
                result += "  \n";
        }
        return result;
    }
}
