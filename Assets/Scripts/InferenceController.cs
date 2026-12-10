using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Assertions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;


// ONNX inference via onnxruntime for the legacy MujocoController.
// Same API as ArticharInferenceController but kept separate for the
// older DeepMimic-style controller that uses different observation layout.
public class InferenceController : IDisposable
{
    private bool _disposed = false;
    public bool m_debug = false;

    InferenceSession m_Session;
    public string m_inputName = "obs";
    public string m_outputName = "continuous_actions";
    public int m_inputSize;
    public int m_outputSize;

    public string m_OnnxModelName;

    internal void SetupInferenceEngine()
    {
        m_Session?.Dispose();

        if (string.IsNullOrEmpty(m_OnnxModelName))
            throw new Exception("No ONNX model name set on InferenceController.");

        string onnxPath = Path.Combine(Application.dataPath, "onnx", m_OnnxModelName);
        if (!File.Exists(onnxPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxPath}");

        var options = new SessionOptions();
        m_Session = new InferenceSession(onnxPath, options);

        var inputMeta = m_Session.InputMetadata[m_inputName];
        var outputMeta = m_Session.OutputMetadata[m_outputName];
        m_inputSize = inputMeta.Dimensions[1];
        m_outputSize = outputMeta.Dimensions[1];

        if (m_debug)
        {
            Debug.Log($"[ORT] Loaded: {m_OnnxModelName}");
            foreach (var kv in m_Session.InputMetadata)
                Debug.Log($"[ORT] Input: {kv.Key} shape=[{string.Join(",", kv.Value.Dimensions)}]");
            foreach (var kv in m_Session.OutputMetadata)
                Debug.Log($"[ORT] Output: {kv.Key} shape=[{string.Join(",", kv.Value.Dimensions)}]");
        }

        float[] zeros = new float[m_inputSize];
        float[] warmupActions = Infer(zeros);
        if (m_debug)
            Debug.Log($"[ORT] Warmup done. inputSize={m_inputSize} outputSize={m_outputSize}");
    }

    public float[] Infer(float[] obs)
    {
        Assert.AreEqual(obs.Length, m_inputSize,
            $"obs.Length={obs.Length} != m_inputSize={m_inputSize}");

        var inputTensor = new DenseTensor<float>(obs, new[] { 1, m_inputSize });
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(m_inputName, inputTensor)
        };

        using var results = m_Session.Run(inputs);
        var outputTensor = results.First();
        return outputTensor.AsEnumerable<float>().ToArray();
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (_disposed)
            return;

        if (disposing)
        {
            m_Session?.Dispose();
            m_Session = null;
        }

        _disposed = true;
    }

    ~InferenceController()
    {
        Dispose(false);
    }
}
