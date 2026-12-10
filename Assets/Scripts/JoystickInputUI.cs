using UnityEngine;

/// <summary>
/// WASD/QE keyboard + gamepad input for joystick-controlled AMP policies.
/// Writes [lin_vel_x, lin_vel_y, ang_vel_yaw] to ArticharController.joystickCommand.
/// Draws an IMGUI overlay showing current command values.
///
/// Input mapping (from training env_config.json command ranges):
///   W/S → lin_vel_x  [-1.0, 1.0]   forward/backward
///   Q/E → lin_vel_y  [-0.5, 0.5]   strafe left/right
///   A/D → ang_vel_yaw [-1.0, 1.0]  turn left/right
/// </summary>
public class JoystickInputUI : MonoBehaviour
{
    [Tooltip("The ArticharController whose joystickCommand we write to")]
    public ArticharController controller;

    [Header("Command Ranges")]
    public float maxLinVelX = 1.0f;
    public float maxLinVelY = 0.5f;
    public float maxAngVelYaw = 1.0f;

    [Header("Smoothing")]
    [Tooltip("How fast commands ramp up/down (higher = snappier)")]
    public float lerpSpeed = 5.0f;

    float _linVelX;
    float _linVelY;
    float _angVelYaw;

    GUIStyle _boxStyle;
    GUIStyle _labelStyle;
    GUIStyle _headerStyle;
    Texture2D _bgTexture;

    void Update()
    {
        if (controller == null) return;

        // Target values from keyboard (WASD + QE)
        float targetX = 0f;
        float targetY = 0f;
        float targetYaw = 0f;

        if (Input.GetKey(KeyCode.W)) targetX += maxLinVelX;
        if (Input.GetKey(KeyCode.S)) targetX -= maxLinVelX;
        if (Input.GetKey(KeyCode.Q)) targetY += maxLinVelY;
        if (Input.GetKey(KeyCode.E)) targetY -= maxLinVelY;
        if (Input.GetKey(KeyCode.A)) targetYaw += maxAngVelYaw;
        if (Input.GetKey(KeyCode.D)) targetYaw -= maxAngVelYaw;

        // Gamepad fallback: use when no keyboard keys are held
        bool keyboardActive = Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.S) ||
                              Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.D) ||
                              Input.GetKey(KeyCode.Q) || Input.GetKey(KeyCode.E);
        if (!keyboardActive)
        {
            float gV = Input.GetAxis("Vertical");
            float gH = Input.GetAxis("Horizontal");
            if (Mathf.Abs(gV) > 0.1f) targetX = gV * maxLinVelX;
            if (Mathf.Abs(gH) > 0.1f) targetYaw = -gH * maxAngVelYaw;
        }

        float dt = Time.unscaledDeltaTime;
        _linVelX = Mathf.Lerp(_linVelX, targetX, lerpSpeed * dt);
        _linVelY = Mathf.Lerp(_linVelY, targetY, lerpSpeed * dt);
        _angVelYaw = Mathf.Lerp(_angVelYaw, targetYaw, lerpSpeed * dt);

        // Snap to zero when very close (avoids drifting)
        if (Mathf.Abs(_linVelX) < 0.005f) _linVelX = 0f;
        if (Mathf.Abs(_linVelY) < 0.005f) _linVelY = 0f;
        if (Mathf.Abs(_angVelYaw) < 0.005f) _angVelYaw = 0f;

        controller.joystickCommand[0] = _linVelX;
        controller.joystickCommand[1] = _linVelY;
        controller.joystickCommand[2] = _angVelYaw;
    }

    void InitStyles()
    {
        if (_bgTexture != null) return;

        _bgTexture = new Texture2D(1, 1);
        _bgTexture.SetPixel(0, 0, new Color(0f, 0f, 0f, 0.7f));
        _bgTexture.Apply();

        _boxStyle = new GUIStyle(GUI.skin.box);
        _boxStyle.normal.background = _bgTexture;

        _labelStyle = new GUIStyle(GUI.skin.label);
        _labelStyle.normal.textColor = Color.white;
        _labelStyle.fontSize = 13;
        _labelStyle.font = Font.CreateDynamicFontFromOSFont("Menlo", 13);

        _headerStyle = new GUIStyle(_labelStyle);
        _headerStyle.fontStyle = FontStyle.Bold;
        _headerStyle.fontSize = 14;
    }

    void OnGUI()
    {
        if (controller == null || !controller.enableJoystick) return;

        InitStyles();

        float w = 280f;
        float h = 90f;
        float margin = 10f;
        Rect box = new Rect(margin, Screen.height - h - margin, w, h);

        GUI.Box(box, GUIContent.none, _boxStyle);

        float x = box.x + 8f;
        float y = box.y + 6f;
        float lineH = 18f;

        GUI.Label(new Rect(x, y, w, lineH), "Joystick Command", _headerStyle);
        y += lineH + 2f;

        DrawCommandLine(x, y, w, lineH, "Fwd/Back (W/S)", _linVelX, maxLinVelX);
        y += lineH;
        DrawCommandLine(x, y, w, lineH, "Strafe   (Q/E)", _linVelY, maxLinVelY);
        y += lineH;
        DrawCommandLine(x, y, w, lineH, "Turn     (A/D)", _angVelYaw, maxAngVelYaw);
    }

    void DrawCommandLine(float x, float y, float w, float h, string label, float value, float maxVal)
    {
        // Label
        GUI.Label(new Rect(x, y, 120f, h), label, _labelStyle);

        // Bar background
        float barX = x + 122f;
        float barW = 100f;
        float barH = 12f;
        float barY = y + 3f;

        // Dark bar background
        GUI.DrawTexture(new Rect(barX, barY, barW, barH), Texture2D.grayTexture);

        // Filled portion: center is neutral, positive goes right, negative goes left
        float norm = Mathf.Clamp(value / maxVal, -1f, 1f);
        float center = barX + barW * 0.5f;

        Color barColor = norm >= 0 ? new Color(0.2f, 0.8f, 0.2f) : new Color(0.9f, 0.3f, 0.2f);
        Color prev = GUI.color;
        GUI.color = barColor;

        if (norm >= 0)
            GUI.DrawTexture(new Rect(center, barY, barW * 0.5f * norm, barH), Texture2D.whiteTexture);
        else
            GUI.DrawTexture(new Rect(center + barW * 0.5f * norm, barY, -barW * 0.5f * norm, barH), Texture2D.whiteTexture);

        GUI.color = prev;

        // Center tick mark
        GUI.DrawTexture(new Rect(center - 0.5f, barY, 1f, barH), Texture2D.whiteTexture);

        // Value text
        GUI.Label(new Rect(barX + barW + 4f, y, 50f, h), value.ToString("F2"), _labelStyle);
    }
}
