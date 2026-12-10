using Mujoco;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Assertions;

public class ArticharController : MonoBehaviour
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

    [Header("Mujoco humanoid size")]
    [SerializeField, Tooltip("The number of qpos")]
    public int _nq = 54;
    [SerializeField, Tooltip("The number of qvel")]
    public int _nv = 53;
    [SerializeField, Tooltip("The number of actuators")]
    public int _nu = 47;

    [Header("Mujoco humanoid control")]
    [SerializeField, Tooltip("Reset the humanoid")]
    bool reset = false;

    [SerializeField, Tooltip("Reset the humanoid every N steps")]
    int resetEveryNSteps = 0;

    [Header("Observations")]
    [SerializeField, Tooltip("The root transform of the Mujoco humanoid")]
    protected Transform rootTransform;

    //[SerializeField, Tooltip("The sensor name of the observed bodies")]
    //protected Transform sensorsTransform;

    [SerializeField, Tooltip("Observation noise added")]
    float observationQPosNoise = 0.0f;

    [SerializeField, Tooltip("Observation qpos noise added")]
    float observationQVelNoise = 0.0f;

    public bool printObservations = false;
    public int referenceAnimationNbKeyframes = 458;  // 458: datasets/artichar_20251021/WalkInStyle/v3/TrainingData/20251001_WalkCycleNeutral_MM.csv  TODO: get this from the animation? GetCurrentAnimatorStateInfo

    [Tooltip("Name in the Mujoco humanoid of the observed bodies")]
    public string[] observedBodiesNames = new string[] {
       "root",
       "lfoot", "rfoot",
       "head",
       "lhand", "rhand",
    };
    MjBody[] observedBodies;

    [Header("Controller")]
    [SerializeField, Tooltip("Use a trained controller to control actions")]
    bool controlActuators = true;

    [SerializeField, Tooltip("Control every N frames")]
    int controlEveryNFrames = 4;

    [SerializeField, Tooltip("Print ctrl actions")]
    public bool printActions = false;

    [Header("Diagnostics")]
    [SerializeField, Tooltip("Record per-step obs, actions, qpos for CPU comparison")]
    public bool diagnosticMode = false;
    [SerializeField, Tooltip("Max diagnostic steps to record (0 = unlimited)")]
    int diagnosticMaxSteps = 500;
    List<float[]> _diagObs = new List<float[]>();
    List<float[]> _diagActions = new List<float[]>();
    List<float[]> _diagQpos = new List<float[]>();
    List<float> _diagTimes = new List<float>();

    // [SerializeField, Tooltip("Residual control")]
    // public bool residualCtrl;
    float[] _previousActions;
    float[] _previousObs;  // obs fed to inference that produced _previousActions

    ArticharInferenceController m_InferenceController = new ArticharInferenceController();
    // m_InferenceController.m_debug = true;

    [SerializeField, Tooltip("ONNX model filename in Assets/onnx/ (e.g., 'model.onnx')")]
    public string m_OnnxModelName;
    string modelInputName = "obs";
    string modelOutputName = "continuous_actions";

    [SerializeField, Tooltip("Action scale")]
    double actionScale = 1.0;

    [Header("Reference control")]
    [SerializeField, Tooltip("JSON from mjcf_tools/reference_control.py (write_unity_table). Set: PD targets = reference + feedforward + root-error feedback + actionScale x policy action, as the MJX env with ref_ctrl; no ONNX model = zero policy action (the rig replays the reference). Empty: A-pose + actionScale x action (legacy).")]
    public TextAsset referenceControl;
    ReferenceControlTable _refCtrl;

    [SerializeField, Tooltip("Observation timing of the MJX training env (imitation.py step builds the obs before advancing phase and last_act): the obs of control step k carries phase(k-1) and action(k-2). Off: phase(k) and action(k-1) (legacy scenes). Set from the referenceControl table.")]
    public bool envObsTiming = false;
    float[] _actionsTwoStepsAgo;  // envObsTiming: action(k-2) for the obs of step k
    // envObsTiming: cvel of the observed bodies at the previous substep. MjScene calls ctrlCallback
    // between mj_step1 and mj_step2, so Data->cvel there is fresh (current qpos/qvel), while the MJX
    // env (and CPU mj_step) reads data.cvel after the step: computed by the last substep's forward
    // pass, one substep stale. The policy was trained on the stale value.
    double[] _cvelLastSubstep;

    // mjcf_tools/reference_control.py (write_unity_table) output (flat arrays: JsonUtility has no 2D arrays).
    // Rows are the env reference frames (CSV rows trim, trim + skip, ...) of one control step each.
    [Serializable]
    class ReferenceControlTable
    {
        public int rows;
        public int nu;
        public bool loop;             // cyclic clip: wrap the rows (feedback only on the first pass)
        public double fb_scale;       // rad per feedback action unit (the policy uses actionScale)
        public double bound;          // |feedback| clip, action units
        public double pos_unit;       // root position error per feature unit [m]
        public double vel_unit;       // root velocity error per feature unit [m/s]
        public string[] actuators;    // actuator names, MJCF order = policy action order
        public double[] target;       // rows x nu: reference joint angle + feedforward offset [rad]
        public double[] root;         // rows x 6: reference root position [m], linear velocity [m/s] (MuJoCo world)
        public double[] K;            // nu x 6: root-error feedback gains, action units per feature unit
        public double[] qpos0;        // reset state = env row 0 (root z + 0.02 m, as the env reset)
        public double[] qvel0;
        // Trained residual policy (optional, train_jax_ppo writes it):
        public string policy_onnx;          // file name in Assets/onnx/ ('' = reference replay)
        public double policy_action_scale;  // env action_scale the policy was trained with [rad]
        public string[] observed_bodies;    // env end_effector_bodies_names, obs cvel order
        public int obs_size;                // ONNX input size
        public bool env_obs_timing;         // see envObsTiming
        // nu x 2 [rad]: actuator ctrl ranges the control was computed with (reference_control
        // widens them where the feedforward target leaves the joint range). Applied at load:
        // the scene's MjActuator ranges would clip the targets otherwise. Empty = keep the scene's.
        public double[] ctrl_range;
    }

    bool UsePolicy => !string.IsNullOrEmpty(m_OnnxModelName);

    [Header("Joystick Command")]
    [Tooltip("Append 3-dim joystick command [lin_vel_x, lin_vel_y, ang_vel_yaw] to observations")]
    public bool enableJoystick = false;
    [Tooltip("Joystick command vector written by JoystickInputUI")]
    public float[] joystickCommand = new float[] { 0f, 0f, 0f };

    [Header("Reset to a reference pose")]
    [SerializeField, Tooltip("Reset the pose to the reference pose at the start of the simulation")]
    bool resetReferencePose = true;

    [SerializeField, Tooltip("qpos reset noise added")]
    float resetQPosNoise = 0.0f;

    [SerializeField, Tooltip("qvel reset noise added")]
    float resetQVelNoise = 0.0f;

    // bool trackReferenceAnimation = false;  // TODO: add reference animation fbx overlay
    [SerializeField, Tooltip("The reference animation qpos")]
    public String refQPos = "";
    [SerializeField, Tooltip("The reference animation qvel")]
    public String refQVel = "";
    [SerializeField, Tooltip("The default pose is without root freejoint in Euler angles")]
    public String defaultPose = "";
    // from mujoco_playground\_src\locomotion\artichar\datasets\csv\WalkInStyle\v3\TrainingData\20251001_WalkCycleNeutral_MM.csv
    double[] _refQPos;
    double[] _refQVel;
    double[] _defaultPose;  // _defaultPose is without root freejoint in Euler angles

    unsafe void SetMjKeyframe(double[] qpos, double[] qvel)
    {
        // Get the qpos and qvel offsets based on the observed free joint
        int qposStart = GetFreeJoint().QposAddress;
        int qvelStart = GetFreeJoint().DofAddress;

        // Set qpos filtered by observed free joint
        for (int i = 0; i < qpos.Length; i++)
        {
            MjScene.Instance.Data->qpos[qposStart + i] = qpos[i] + UnityEngine.Random.Range(-resetQPosNoise, +resetQPosNoise);
        }

        // Set qvel filtered by observed free joint
        for (int i = 0; i < qvel.Length; i++)
        {
            MjScene.Instance.Data->qvel[qvelStart + i] = qvel[i] + UnityEngine.Random.Range(-resetQVelNoise, +resetQVelNoise);
        }

        // Set ctrl filtered by observed free joint (skip the 7 free joint qpos values)
        // Calculate the actuator offset based on the observed free joint
        // int actuatorOffset = (int)GetFreeJoint().DofAddress - 6;
        // Debug.Log("SetMjKeyframe() actuatorOffset: " + actuatorOffset);
        // if (actuatorOffset < 0) actuatorOffset = 0;
        // Debug.Log("SetMjKeyframe() actuatorOffset: " + actuatorOffset);
        // for (int i = 7; i < qpos.Length; i++)
        // {
        //     Debug.Log("SetMjKeyframe() i: " + i + " actuatorOffset + i - 7: " + (actuatorOffset + i - 7) + " qposStart + i: " + (qposStart + i));
        //     MjScene.Instance.Data->ctrl[actuatorOffset + i - 7] = 0;  // MjScene.Instance.Data->qpos[qposStart + i];
        //     if (_previousActions != null)
        //         _previousActions[i - 7] = (float)MjScene.Instance.Data->qpos[qposStart + i];
        // }
    }

    public unsafe void SetRefPose()
    {
        SetMjKeyframe(_refQPos, _refQVel);
        MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data);
    }

    public unsafe void TrackRefPose()
    {
        Debug.Log("TODO: TrackRefPose() parse reference animation SetMjKeyframe()");
        //var qpos = GetQPos(Time.fixedTimeAsDouble) ; // Function you need to define that grabs the best QPos vector from the reference data
        //var qvel = GetQVel(Time.fixedTimeAsDouble);  // Function you need to define that grabs the best QVel vector from the reference data
        SetMjKeyframe(_refQPos, _refQVel);
        MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data);
    }

    protected MjBody[] FilterBodies(string[] names)
    {
        // observedBodiesNames.remove('root')  # drop root from list
        MjBody[] candidates = rootTransform.GetComponentsInChildren<MjBody>().
            //Where(mjb => mjb.GetComponentInDirectChildren<MjBaseJoint>() &&
            // Where(mjb => !mjb.GetComponentInDirectChildren<MjFreeJoint>()).
            ToArray();
        List<MjBody> bodies = new List<MjBody>();

        foreach (string bodyname in observedBodiesNames)
        {
            // if (bodyname.ToLower().Contains("root") || bodyname.ToLower().Contains("hips"))
            // {
            //     bodies.Add(rootTransform.GetComponent<MjBody>());
            // }
            // else
            // {
            bodies.Add(candidates.First(x => x.name.ToLower().Contains(bodyname.ToLower())));
            //}

        }
        Assert.IsTrue(bodies.Count > 0, "No observed bodies found");
        // return bodies.OrderBy(x => x.MujocoId).ToArray();
        return bodies.ToArray();
    }

    protected MjBaseJoint[] GetJoints()
    {
        MjBaseJoint[] joints = rootTransform.GetComponentsInChildren<MjBaseJoint>().Where(x => !x.GetComponent<MjFreeJoint>()).ToArray();
        return joints.OrderBy(x => x.MujocoId).ToArray();
    }

    protected MjFreeJoint GetFreeJoint()
    {
        return rootTransform.GetComponentInChildren<MjFreeJoint>();
    }

    protected MjActuator[] GetActuators()
    {
        // Actuators could be one parent GameObject away from the freejoint
        Transform searchRoot = rootTransform.parent != null ? rootTransform.parent : rootTransform;
        return searchRoot.GetComponentsInChildren<MjActuator>().ToArray();
    }

    float _currentFrame = 0;
    float _currentCtrlStep = 0;
    protected float[] GetPhase()
    {
        // ```python
        // def _compute_phase_obs(self, phase: jax.Array, num_phase_encoding: int) -> jax.Array:
        //   """Compute phase observation with positional encoding.

        //   Args:
        //   phase: Phase values, shape (num_phases,)
        //   num_phase_encoding: Number of positional encoding frequencies

        //   Returns:
        //   Phase observation with positional encoding, shape (num_phases, 1 + 2*num_phase_encoding)
        //   """
        //   phase_obs = phase[:, None]  # Add dimension: (num_phases, 1)

        //   # Positional embedding of phase
        //   if num_phase_encoding > 0:
        //     pe_exp = jp.arange(num_phase_encoding, dtype=phase.dtype)
        //     pe_scale = 2.0 * jp.pi * jp.power(2.0, pe_exp)
        //     pe_scale = pe_scale[None, :]  # Shape: (1, num_phase_encoding)

        //     pe_val = phase[:, None] * pe_scale  # Shape: (num_phases, num_phase_encoding)

        //     pe_sin = jp.sin(pe_val)
        //     pe_cos = jp.cos(pe_val)

        //     phase_obs = jp.concatenate([phase_obs, pe_sin, pe_cos], axis=-1).flatten()
        //   return phase_obs
        // ```

        // return animator.GetCurrentAnimatorStateInfo(0).normalizedTime;
        // envObsTiming: the env obs of step k still carries the phase of step k-1 (0 at the reset)
        float step = envObsTiming ? Math.Max(_currentCtrlStep - 1, 0) : _currentCtrlStep;
        if (_refCtrl != null && !_refCtrl.loop)  // non-cyclic clip: the env episode ends at the last frame
            return PhaseObs(Math.Min(step, referenceAnimationNbKeyframes - 1) / referenceAnimationNbKeyframes);
        if (envObsTiming)
            return PhaseObs((step % referenceAnimationNbKeyframes) / referenceAnimationNbKeyframes);
        if (_currentCtrlStep >= referenceAnimationNbKeyframes)
            _currentCtrlStep = 0;
        // Debug.Log("phase: " + _currentCtrlStep / referenceAnimationNbKeyframes + " ctrlStep: " + _currentCtrlStep + " refNbKeyframes: " + referenceAnimationNbKeyframes);
        return PhaseObs(_currentCtrlStep / referenceAnimationNbKeyframes);
    }

    float[] PhaseObs(float phase)
    {
        // Number of positional encoding frequencies (DeepMimic uses 4)
        int num_phase_encoding = 4;
        
        // Initialize phase observation array: 1 (raw phase) + 2*num_phase_encoding (sin/cos pairs)
        float[] phase_obs = new float[1 + 2 * num_phase_encoding];
        phase_obs[0] = phase;
        
        // Compute positional encoding if num_phase_encoding > 0
        if (num_phase_encoding > 0)
        {
            for (int i = 0; i < num_phase_encoding; i++)
            {
                // pe_scale = 2.0 * pi * 2^i
                float pe_scale = 2.0f * Mathf.PI * Mathf.Pow(2.0f, i);
                
                // pe_val = phase * pe_scale
                float pe_val = phase * pe_scale;
                
                // Compute sin and cos of pe_val
                float pe_sin = Mathf.Sin(pe_val);
                float pe_cos = Mathf.Cos(pe_val);
                
                // Store sin and cos in phase_obs array
                // Format: [phase, sin0, sin1, sin2, sin3, cos0, cos1, cos2, cos3]
                // Index: 1 + i for sin, 1 + num_phase_encoding + i for cos
                phase_obs[1 + i] = pe_sin;
                phase_obs[1 + num_phase_encoding + i] = pe_cos;
            }
        }
        
        return phase_obs;
    }

    unsafe float[] GetObs()
    {
        var obs = new List<float>();

        // qpos - filter based on observed free joint to handle multiple root freejoints in scene
        // size: nq - 2 (root x,y)
        int qposStart = GetFreeJoint().QposAddress + 2;  // Skip x,y position (keep z and orientation)
        int qposEnd = qposStart + _nq - 2;  // 5 = z + quat(4)
        for (int i = qposStart; i < qposEnd; i++)
        {
            obs.Add((float)MjScene.Instance.Data->qpos[i] + UnityEngine.Random.Range(-observationQPosNoise, observationQPosNoise));
        }

        // qvel - filter based on observed freejoint to handle multiple root freejoints in scene
        // size: nv - 6 (root x,y,z,quat)
        int qvelStart = GetFreeJoint().DofAddress + 6;
        int qvelEnd = qvelStart + _nv - 6;
        for (int i = qvelStart; i < qvelEnd; i++)
        {
            obs.Add((float)MjScene.Instance.Data->qvel[i] + UnityEngine.Random.Range(-observationQVelNoise, observationQVelNoise));
        }

        // com-based velocity (rot:lin) (nbody x 6)
        // envObsTiming: the previous substep's cvel (see _cvelLastSubstep); none right after a
        // reset, where the fresh cvel equals the env's (reset runs a forward pass).
        double[] cvelNow = CurrentObservedCvel();
        double[] cvel = envObsTiming && _cvelLastSubstep != null ? _cvelLastSubstep : cvelNow;
        for (int i = 0; i < cvel.Length; i++)
            obs.Add((float)(cvel[i] + UnityEngine.Random.Range(-observationQVelNoise, observationQVelNoise)));

        // Phase. Size: 1 + 2 * 4 (phase + sin/cos pairs)
        obs.AddRange(GetPhase().Select(x => (float)x).ToArray());

        // cinert (body composite inertia) deliberately excluded — constant derived
        // from model mass properties, Unity float32 serialization causes divergence.

        // qfrc_actuator - filter based on observed free joint to handle multiple root freejoints in scene
        // obs_list.append(data.qfrc_actuator)
        // int qfrcStart = GetFreeJoint().DofAddress;
        // int qfrcEnd = qfrcStart + (MjScene.Instance.Model->nv - 6) + 6;
        // for (int i = qfrcStart; i < qfrcEnd; i++)
        // {
        //     obs.Add((float)MjScene.Instance.Data->qfrc_actuator[i]);
        // }

        // last action - filter based on observed free joint to handle multiple root freejoints in scene
        // Calculate the actuator offset based on the observed free joint
        int actuatorOffset = 0;
        // The actuator index offset corresponds to the joint degrees of freedom before the observed free joint
        // For a free joint, we need to find how many actuators are associated with joints before it
        actuatorOffset = GetFreeJoint().DofAddress - 6;  // Subtract 6 for the free joint's own DOFs
        if (actuatorOffset < 0) actuatorOffset = 0;

        MjActuator[] actuators = GetActuators();
        for (int i = 0; i < actuators.Length; i++)  // Don't use MjScene.Instance.Model->na=0
        {
            int actuatorIdx = actuatorOffset + i;
            float[] lastAction = envObsTiming ? _actionsTwoStepsAgo : _previousActions;
            if (lastAction != null && actuatorIdx < lastAction.Length)
            {
                //Debug.Log("frame: " + _currentFrame + " ctrlStep: " + _currentCtrlStep + " phase: " + GetPhase() + " ctrl[" + actuatorIdx +"]: " + (float)MjScene.Instance.Data->ctrl[actuatorIdx]);
                //obs.Add((float)MjScene.Instance.Data->ctrl[actuatorIdx]);
                obs.Add(lastAction[i]);
                // observations.Add((float)MjScene.Instance.Data->actuator_force[actuatorIdx]);
            }
            else
            {
                obs.Add(0.0f);
            }
        }

        // Joystick command: [lin_vel_x, lin_vel_y, ang_vel_yaw] appended at the end
        // Matches joystick.py _get_obs(): obs["state"] = jp.hstack([obs["state"], command])
        if (enableJoystick && joystickCommand != null && joystickCommand.Length >= 3)
        {
            obs.Add(joystickCommand[0]);
            obs.Add(joystickCommand[1]);
            obs.Add(joystickCommand[2]);
        }

        if (printObservations)
        {
            Debug.Log("step " + _currentCtrlStep + " obs:" + readablePrint(obs));
            // Debug.Log("obs indices: " + readablePrint(observedBodies.Select(x => (float)x.MujocoId).ToList()));
        }

        return obs.ToArray();
    }

    // cvel (rot:lin) of the observed bodies, flat, observedBodies order.
    unsafe double[] CurrentObservedCvel()
    {
        var cvel = new double[6 * observedBodies.Length];
        int b = 0;
        foreach (MjBody bd in observedBodies)
        {
            for (int j = 0; j < 6; j++)
                cvel[6 * b + j] = MjScene.Instance.Data->cvel[6 * bd.MujocoId + j];
            b++;
        }
        return cvel;
    }

    unsafe void OnPreUpdate()
    {
        // if (!_initialized)
        //     return;
        if((resetEveryNSteps > 0) && (_currentFrame % (controlEveryNFrames * resetEveryNSteps) == 0))
        {
            Reset();
        }
    }

    unsafe void OnCtrl()
    {
        // if (trackReferenceAnimation) {
        //     TrackRefPose();
        // }
        // else {
        if (!_initialized)
            return;
        if (controlActuators && (_currentFrame % controlEveryNFrames == 0))
        {
            MjActuator[] actuators = GetActuators();
            var obs = UsePolicy ? GetObs() : new float[0];
            var actions = UsePolicy ? m_InferenceController.Infer(obs) : new float[actuators.Length];
            double[] refTargets = _refCtrl != null ? ReferenceControlTargets(actions) : null;

            for (int i = 0; i < actions.Length; i++)
            {
                MjScene.Instance.Data->ctrl[actuators[i].MujocoId] = refTargets != null ? refTargets[i] : _defaultPose[i] + actionScale * actions[i];
                actuators[i].Control = (float)MjScene.Instance.Data->ctrl[actuators[i].MujocoId];
            }

            // Record per-step diagnostic data for CPU comparison
            if (diagnosticMode && (diagnosticMaxSteps <= 0 || _diagObs.Count < diagnosticMaxSteps))
            {
                _diagObs.Add((float[])obs.Clone());
                _diagActions.Add((float[])actions.Clone());
                int nq = (int)MjScene.Instance.Model->nq;
                var qpos = new float[nq];
                for (int i = 0; i < nq; i++)
                    qpos[i] = (float)MjScene.Instance.Data->qpos[GetFreeJoint().QposAddress + i];
                _diagQpos.Add(qpos);
                _diagTimes.Add((float)MjScene.Instance.Data->time);
            }

            if (printActions)
            {
                Debug.Log("actions: " + readablePrint(actions.ToList()));
            }

            _actionsTwoStepsAgo = _previousActions;
            _previousActions = actions;
            _previousObs = (float[])obs.Clone();
            _currentCtrlStep ++;
        }
        // every substep: keep this cvel for the next control step's obs (see _cvelLastSubstep)
        if (envObsTiming && UsePolicy)  // observedBodies exist only with a policy
            _cvelLastSubstep = CurrentObservedCvel();
        _currentFrame ++;
        // }
    }

    // Reference control, same as the MJX env step (imitation.py, ref_ctrl + ref_ff_file +
    // ref_fb_file): control step k aims at row k + 1 (the frame reached at the end of the step),
    // the feedback compares the root with row k (the frame the state is at):
    //   target = row target + actionScale x action + fb_scale x clip(K @ [pos err / pos_unit, vel err / vel_unit], +-bound)
    // Past the last row of a non-cyclic clip the last target is held without feedback (the env
    // episode ends there; the reference velocity is not zero, the feedback would push on).
    unsafe double[] ReferenceControlTargets(float[] actions)
    {
        var t = _refCtrl;
        int k = (int)_currentCtrlStep;
        int row = t.loop ? (k + 1) % t.rows : Math.Min(k + 1, t.rows - 1);
        int cur = t.loop ? k % t.rows : Math.Min(k, t.rows - 1);
        bool feedback = t.loop ? k < t.rows : k < t.rows - 1;  // reference root xy: first pass only

        var feat = new double[6];
        var root = GetFreeJoint();
        for (int j = 0; j < 3 && feedback; j++)
        {
            feat[j] = (MjScene.Instance.Data->qpos[root.QposAddress + j] - t.root[cur * 6 + j]) / t.pos_unit;
            feat[3 + j] = (MjScene.Instance.Data->qvel[root.DofAddress + j] - t.root[cur * 6 + 3 + j]) / t.vel_unit;
        }

        var targets = new double[t.nu];
        for (int i = 0; i < t.nu; i++)
        {
            double fb = 0;
            for (int j = 0; j < 6; j++)
                fb += t.K[i * 6 + j] * feat[j];
            fb = Math.Max(-t.bound, Math.Min(t.bound, fb));
            targets[i] = t.target[row * t.nu + i] + actionScale * actions[i] + t.fb_scale * fb;
        }
        return targets;
    }

    void LoadReferenceControl()
    {
        _refCtrl = JsonUtility.FromJson<ReferenceControlTable>(referenceControl.text);
        Assert.AreEqual(_refCtrl.rows * _refCtrl.nu, _refCtrl.target.Length, "referenceControl target size");
        Assert.AreEqual(_refCtrl.rows * 6, _refCtrl.root.Length, "referenceControl root size");
        Assert.AreEqual(_refCtrl.nu * 6, _refCtrl.K.Length, "referenceControl K size");
        _refQPos = _refCtrl.qpos0;
        _refQVel = _refCtrl.qvel0;
        referenceAnimationNbKeyframes = _refCtrl.rows;
        envObsTiming = _refCtrl.env_obs_timing;
        _nq = _refCtrl.qpos0.Length;  // rig size from the table (the serialized defaults are the old 54/53/47 rig)
        _nv = _refCtrl.qvel0.Length;
        _nu = _refCtrl.nu;
        // A policy exported with the table: its ONNX, action scale and observed bodies come
        // from the same artifact (one contract, nothing re-derived by hand in the scene)
        if (!string.IsNullOrEmpty(_refCtrl.policy_onnx) && string.IsNullOrEmpty(m_OnnxModelName))
            m_OnnxModelName = _refCtrl.policy_onnx;
        if (UsePolicy && _refCtrl.policy_onnx == m_OnnxModelName)
        {
            actionScale = _refCtrl.policy_action_scale;
            observedBodiesNames = _refCtrl.observed_bodies;
        }
        Debug.Log($"[Artichar] Reference control {referenceControl.name}: {_refCtrl.rows} rows, {_refCtrl.nu} actuators, "
                  + $"loop={_refCtrl.loop}, policy={(UsePolicy ? m_OnnxModelName : "none (reference replay)")}");
    }

    // Table ctrl ranges -> the live model (the clamp mj_step applies) and the MjActuator
    // components (so a plugin MJCF export of the scene carries them too).
    unsafe void ApplyTableCtrlRanges(MjActuator[] actuators)
    {
        if (_refCtrl.ctrl_range == null || _refCtrl.ctrl_range.Length == 0)
            return;
        Assert.AreEqual(_refCtrl.nu * 2, _refCtrl.ctrl_range.Length, "referenceControl ctrl_range size");
        var changed = new List<string>();
        for (int i = 0; i < actuators.Length; i++)
        {
            double lo = _refCtrl.ctrl_range[2 * i], hi = _refCtrl.ctrl_range[2 * i + 1];
            int id = actuators[i].MujocoId;
            double* range = MjScene.Instance.Model->actuator_ctrlrange + 2 * id;
            if (MjScene.Instance.Model->actuator_ctrllimited[id] == 0 || Math.Abs(range[0] - lo) > 1e-4 || Math.Abs(range[1] - hi) > 1e-4)
                changed.Add(actuators[i].name);
            range[0] = lo;
            range[1] = hi;
            MjScene.Instance.Model->actuator_ctrllimited[id] = 1;
            actuators[i].CommonParams.CtrlLimited = true;
            actuators[i].CommonParams.CtrlRange = new Vector2((float)lo, (float)hi);
        }
        if (changed.Count > 0)
            Debug.Log($"[Artichar] ctrl ranges from referenceControl on {changed.Count} actuators: {string.Join(", ", changed)}");
    }

    public unsafe void OnPostInit()
    {
        if (MjScene.Instance.Model != null)
        {
            // if (_defaultPose == null)
            // {
            //     //_defaultPose = new double[MjScene.Instance.Model->nq];
            // }
            // else
            // {
            //     Assert.AreEqual(_defaultPose.Length, MjScene.Instance.Model->nq, "_defaultPose length:" + _defaultPose.Length + " != mjModel->nq:" + MjScene.Instance.Model->nq);
            // }
            // Find keyframe id by name lookup since mjModel* doesn't have a .keyframe("name") API in C#
            // int keyframeId = -1;
            // int numKeyframes = MjScene.Instance.Model->nkey;
            // for (int i = 0; i < numKeyframes; i++)
            // {
            //     string keyframeName = MujocoLib.mj_id2name(MjScene.Instance.Model, (int)MujocoLib.mjtObj.mjOBJ_KEY, i);
            //     if (keyframeName == "A-pose")
            //     {
            //         keyframeId = i;
            //         break;
            //     }
            // }
            // Assert.IsTrue(keyframeId >= 0, "Keyframe named 'A-pose' not found in model keyframes");
            //for (int i = 0; i < MjScene.Instance.Model->nq; i++)
            //{
            //    _defaultPose[i] = MjScene.Instance.Model->key_qpos[keyframeId * MjScene.Instance.Model->nq + i];
            //}

            if (UsePolicy)
                observedBodies = FilterBodies(observedBodiesNames);

            //Assert.AreEqual(MjScene.Instance.Model->nq, refQPos.Length, "refQPos length:" + refQPos.Length + " != mjModel->nq:" + MjScene.Instance.Model->nq);
            // Get the number of qpos and qvel for this specific rig (bodies under the observed freejoint)
            // int rigNq = GetFreeJoint().QposAddress; // This rig's qpos count
            // int rigNv = GetFreeJoint().DofAddress; // This rig's qvel count (dof)
            // Assert.AreEqual(rigNq, _nq, rigNq + " != _nq: " + _nq);
            // Assert.AreEqual(rigNv, _nv, rigNv + " != _nv: " + _nv);

            // Count joints under this freejoint's parent body to get the actual rig size
            MjBaseJoint[] rigJoints = rootTransform.GetComponentsInChildren<MjBaseJoint>();
            int rigQposSize = rigJoints.Sum(j => j.GetType() == typeof(MjFreeJoint) ? 7 : (j.GetType() == typeof(MjBallJoint) ? 4 : 1));
            int rigQvelSize = rigJoints.Sum(j => j.GetType() == typeof(MjFreeJoint) ? 6 : (j.GetType() == typeof(MjBallJoint) ? 3 : 1));

            Assert.AreEqual(rigQposSize, _refQPos.Length, "refQPos length:" + _refQPos.Length + " != rig qpos size:" + rigQposSize);
            Assert.AreEqual(rigQvelSize, _refQVel.Length, "refQVel length:" + _refQVel.Length + " != rig qvel size:" + rigQvelSize);
            if (_refCtrl == null)
                Assert.AreEqual(_defaultPose.Length, rigQposSize - 7, "_defaultPose length:" + _defaultPose.Length + " != rig qpos size - 7:" + (rigQposSize - 7));
            else
            {
                MjActuator[] actuators = GetActuators();
                Assert.AreEqual(_refCtrl.nu, actuators.Length, "referenceControl nu != rig actuators");
                for (int i = 0; i < actuators.Length; i++)
                    if (!actuators[i].name.EndsWith(_refCtrl.actuators[i]))
                        Debug.LogWarning($"[Artichar] actuator {i}: scene '{actuators[i].name}' vs referenceControl '{_refCtrl.actuators[i]}'");
                ApplyTableCtrlRanges(actuators);
            }

            Reset();

            if (MjScene.Instance.Data != null)  
            {
                if (controlActuators && UsePolicy)
                {
                    Assert.AreEqual(m_InferenceController.m_inputSize, GetObs().ToList().Count, "m_InferenceController.m_inputSize:" + m_InferenceController.m_inputSize + " != GetObs().ToList().Count:" + GetObs().ToList().Count);
                    var actions = m_InferenceController.Infer( GetObs() );
                    //Assert.AreEqual(MjScene.Instance.Model->nu, actions.Length, "MjScene.Instance.Model->nu:" + MjScene.Instance.Model->nu + " != actions.Length:" + actions.Length);
                }
                // Subscribe to the PreUpdate callback for Reset after N steps
                MjScene.Instance.preUpdateEvent += (_, _) => OnPreUpdate();  // TODO: fix preUpdateEvent ot ctrlCallback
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

    const int MIN_MUJOCO_VERSION = 3005000;  // 3.5.0

    unsafe void Awake()  // Must register MjScene.Instance callbacks before Start()
    {
        int mjVersion = MujocoLib.mj_version();
        if (mjVersion < MIN_MUJOCO_VERSION)
            throw new Exception($"MuJoCo version {mjVersion} loaded but >= {MIN_MUJOCO_VERSION} (3.5.0) required");
        Debug.Log($"[Artichar] MuJoCo version {mjVersion} OK");

        if (rootTransform == null)  // e.g. added by hand to a plugin-imported scene: the free-joint body
            rootTransform = FindFirstObjectByType<MjFreeJoint>().GetComponentInParent<MjBody>().transform;

        if (referenceControl != null)  // first: the table may name the policy
            LoadReferenceControl();

        if (UsePolicy)
        {
            m_InferenceController.m_OnnxModelName = m_OnnxModelName;
            m_InferenceController.m_inputName = modelInputName;
            m_InferenceController.m_outputName = modelOutputName;
            m_InferenceController.SetupInferenceEngine();
        }

        if (referenceControl != null)
        {
            // reference, reset state and targets from the table (LoadReferenceControl)
        }
        else if (refQPos.Length > 0 || refQVel.Length > 0)
        {
            string qposText = refQPos.Replace("\n", "").Replace(" ", "");
            string[] qposNumbers = qposText.Split(new char[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            _refQPos = qposNumbers.Select(double.Parse).ToArray();

            string qvelText = refQVel.Replace("\n", "").Replace(" ", "");
            string[] qvelNumbers = qvelText.Split(new char[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            _refQVel = qvelNumbers.Select(double.Parse).ToArray();
        }
        else {
            throw new Exception("refQPos or refQVel is empty");
        }

        if (_refCtrl != null)
        {
            // targets come from the reference control table, no A-pose
        }
        else if (defaultPose.Length > 0)
        {
            string defaultPoseText = defaultPose.Replace("\n", "").Replace(" ", "");
            string[] defaultPoseNumbers = defaultPoseText.Split(new char[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            _defaultPose = defaultPoseNumbers.Select(double.Parse).ToArray();
        }
        else {
            throw new Exception("defaultPose is empty");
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
        // if (MjScene.Instance.Data != null)
        // {
        //     // update unity transforms according to qpos0, so they're ready to create the new MJCF
        //     MujocoLib.mj_resetData(MjScene.Instance.Model, MjScene.Instance.Data);
        // }
        if (MjScene.Instance.Data == null)
        {
            Debug.Log("MjScene.Instance.Data == null, skipping reset()");
            return;
        }

        // Reset actuators
        // foreach (var comp in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
        // {
        //     MjScene.Instance.Data->ctrl[comp.MujocoId] = 0.0f;
        //     comp.Control = 0.0f;
        //     if (_previousActions != null)
        //         _previousActions[comp.MujocoId] = 0.0f;
        // }

        if (resetReferencePose) {
            SetRefPose();
        }
        else
        {
            MujocoLib.mj_kinematics(MjScene.Instance.Model, MjScene.Instance.Data);
        }

        _currentFrame = 0;
        _currentCtrlStep = 0;
        if (envObsTiming)  // env reset: last_act = 0
        {
            _previousActions = null;
            _actionsTwoStepsAgo = null;
            _cvelLastSubstep = null;
        }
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
    string readablePrint(List<double> input)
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

    void OnDestroy()
    {
        SaveDiagnosticData();
        m_InferenceController?.Dispose();
    }

    void OnApplicationQuit()
    {
        SaveDiagnosticData();
        m_InferenceController?.Dispose();
    }

    /// Save per-step obs/actions/qpos to JSON for frame-by-frame comparison with CPU eval.
    /// Output: Exports/{gameObject.name}_diagnostic.json
    /// Load in Python with: validation/diagnose_cpu_unity.py
    void SaveDiagnosticData()
    {
        if (!diagnosticMode || _diagObs.Count == 0)
            return;

        string dir = System.IO.Path.Combine(Application.dataPath, "..", "Exports");
        System.IO.Directory.CreateDirectory(dir);
        string path = System.IO.Path.Combine(dir, $"{gameObject.name}_diagnostic.json");

        // Build JSON manually (JsonUtility can't serialize float[][])
        var sb = new System.Text.StringBuilder();
        sb.Append("{\n");
        sb.Append($"  \"source\": \"unity_diagnostic\",\n");
        sb.Append($"  \"scene\": \"{gameObject.name}\",\n");
        sb.Append($"  \"num_steps\": {_diagObs.Count},\n");
        sb.Append($"  \"obs_size\": {(_diagObs.Count > 0 ? _diagObs[0].Length : 0)},\n");
        sb.Append($"  \"act_size\": {(_diagActions.Count > 0 ? _diagActions[0].Length : 0)},\n");
        sb.Append($"  \"controlEveryNFrames\": {controlEveryNFrames},\n");
        sb.Append($"  \"actionScale\": {actionScale},\n");

        // Obs array
        sb.Append("  \"obs\": [\n");
        for (int s = 0; s < _diagObs.Count; s++)
        {
            sb.Append("    [");
            sb.Append(string.Join(",", _diagObs[s].Select(v => v.ToString("G9"))));
            sb.Append(s < _diagObs.Count - 1 ? "],\n" : "]\n");
        }
        sb.Append("  ],\n");

        // Actions array
        sb.Append("  \"actions\": [\n");
        for (int s = 0; s < _diagActions.Count; s++)
        {
            sb.Append("    [");
            sb.Append(string.Join(",", _diagActions[s].Select(v => v.ToString("G9"))));
            sb.Append(s < _diagActions.Count - 1 ? "],\n" : "]\n");
        }
        sb.Append("  ],\n");

        // Qpos array
        sb.Append("  \"qpos\": [\n");
        for (int s = 0; s < _diagQpos.Count; s++)
        {
            sb.Append("    [");
            sb.Append(string.Join(",", _diagQpos[s].Select(v => v.ToString("G9"))));
            sb.Append(s < _diagQpos.Count - 1 ? "],\n" : "]\n");
        }
        sb.Append("  ],\n");

        // Times array
        sb.Append("  \"times\": [");
        sb.Append(string.Join(",", _diagTimes.Select(v => v.ToString("G9"))));
        sb.Append("]\n");

        sb.Append("}\n");

        System.IO.File.WriteAllText(path, sb.ToString());
        Debug.Log($"[Diagnostic] Saved {_diagObs.Count} steps to {path}");
    }
}
