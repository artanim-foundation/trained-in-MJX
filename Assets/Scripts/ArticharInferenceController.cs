using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Assertions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;


// ONNX inference via onnxruntime (asus4/onnxruntime-unity).
// Replaces Unity Sentis for bit-exact parity with Python onnxruntime,
// which eliminates the 18,000-28,000x cascading divergence from Sentis
// numerical differences.
public class ArticharInferenceController : IDisposable
{
    private bool _disposed = false;
    public bool m_debug = false;

    InferenceSession m_Session;
    public string m_inputName = "obs";
    public string m_outputName = "continuous_actions";
    public int m_inputSize;
    public int m_outputSize;

    // ONNX filename (e.g., "AMP-20260204-111811-ArticharDeepMimicImitationFlatTerrain.onnx")
    // Resolved to full path via Application.dataPath at runtime.
    public string m_OnnxModelName;

    internal void SetupInferenceEngine()
    {
        m_Session?.Dispose();

        if (string.IsNullOrEmpty(m_OnnxModelName))
            throw new Exception("No ONNX model name set on ArticharInferenceController.");

        string onnxPath = Path.Combine(Application.dataPath, "onnx", m_OnnxModelName);
        if (!File.Exists(onnxPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxPath}");

        var options = new SessionOptions();
        m_Session = new InferenceSession(onnxPath, options);

        // Read input/output shapes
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

        // Warmup: run one inference with zeros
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

    ~ArticharInferenceController()
    {
        Dispose(false);
    }
}
