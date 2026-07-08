using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace ComputerVision;

public sealed class YoloOnnxDetector : IDisposable
{
    private const int InputSize = 640;

    private static readonly string[] CocoClassNames =
    {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };

    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly float _confidenceThreshold;
    private readonly float _iouThreshold;
    private readonly HashSet<int>? _classFilter;

    public YoloOnnxDetector(
        string modelPath,
        float confidenceThreshold = 0.4f,
        float iouThreshold = 0.45f,
        IEnumerable<int>? classFilter = null)
    {
        _session = new InferenceSession(modelPath);
        _inputName = _session.InputMetadata.Keys.First();
        _confidenceThreshold = confidenceThreshold;
        _iouThreshold = iouThreshold;
        _classFilter = classFilter is null ? null : new HashSet<int>(classFilter);
    }

    public List<Detection> Detect(Mat frame)
    {
        var (tensor, scale, padX, padY) = Preprocess(frame);
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };

        using var results = _session.Run(inputs);
        var output = results.First().AsTensor<float>();

        return Postprocess(output, scale, padX, padY, frame.Width, frame.Height);
    }

    private static (DenseTensor<float> tensor, float scale, int padX, int padY) Preprocess(Mat frame)
    {
        float scale = Math.Min((float)InputSize / frame.Width, (float)InputSize / frame.Height);
        int newWidth = (int)Math.Round(frame.Width * scale);
        int newHeight = (int)Math.Round(frame.Height * scale);
        int padX = (InputSize - newWidth) / 2;
        int padY = (InputSize - newHeight) / 2;

        using var resized = new Mat();
        Cv2.Resize(frame, resized, new Size(newWidth, newHeight));

        using var padded = new Mat(InputSize, InputSize, MatType.CV_8UC3, new Scalar(114, 114, 114));
        using (var roi = new Mat(padded, new Rect(padX, padY, newWidth, newHeight)))
        {
            resized.CopyTo(roi);
        }

        using var rgb = new Mat();
        Cv2.CvtColor(padded, rgb, ColorConversionCodes.BGR2RGB);

        rgb.GetArray(out Vec3b[] pixels);

        var data = new float[3 * InputSize * InputSize];
        int plane = InputSize * InputSize;
        for (int i = 0; i < plane; i++)
        {
            var p = pixels[i];
            data[i] = p.Item0 / 255f;
            data[plane + i] = p.Item1 / 255f;
            data[(2 * plane) + i] = p.Item2 / 255f;
        }

        var tensor = new DenseTensor<float>(data, new[] { 1, 3, InputSize, InputSize });
        return (tensor, scale, padX, padY);
    }

    private List<Detection> Postprocess(Tensor<float> output, float scale, int padX, int padY, int origWidth, int origHeight)
    {
        if (output.Dimensions.Length != 3 || output.Dimensions[0] != 1)
        {
            throw new InvalidOperationException($"Unexpected model output shape: [{string.Join(",", output.Dimensions.ToArray())}]");
        }

        int channels = output.Dimensions[1];
        int numAnchors = output.Dimensions[2];
        int numClasses = channels - 4;

        var candidates = new List<(Rect2f Box, int ClassId, float Score)>();

        for (int i = 0; i < numAnchors; i++)
        {
            int bestClass = -1;
            float bestScore = 0f;
            for (int c = 0; c < numClasses; c++)
            {
                if (_classFilter is not null && !_classFilter.Contains(c))
                {
                    continue;
                }

                float score = output[0, 4 + c, i];
                if (score > bestScore)
                {
                    bestScore = score;
                    bestClass = c;
                }
            }

            if (bestClass < 0 || bestScore < _confidenceThreshold)
            {
                continue;
            }

            float cx = output[0, 0, i];
            float cy = output[0, 1, i];
            float w = output[0, 2, i];
            float h = output[0, 3, i];

            float x1 = Math.Clamp((cx - (w / 2) - padX) / scale, 0, origWidth - 1);
            float y1 = Math.Clamp((cy - (h / 2) - padY) / scale, 0, origHeight - 1);
            float x2 = Math.Clamp((cx + (w / 2) - padX) / scale, 0, origWidth - 1);
            float y2 = Math.Clamp((cy + (h / 2) - padY) / scale, 0, origHeight - 1);

            candidates.Add((new Rect2f(x1, y1, x2 - x1, y2 - y1), bestClass, bestScore));
        }

        var results = new List<Detection>();
        foreach (var group in candidates.GroupBy(c => c.ClassId))
        {
            foreach (var kept in NonMaxSuppression(group.ToList(), _iouThreshold))
            {
                results.Add(new Detection
                {
                    Box = kept.Box,
                    ClassId = kept.ClassId,
                    ClassName = CocoClassNames[kept.ClassId],
                    Score = kept.Score
                });
            }
        }

        return results;
    }

    private static List<(Rect2f Box, int ClassId, float Score)> NonMaxSuppression(
        List<(Rect2f Box, int ClassId, float Score)> boxes, float iouThreshold)
    {
        var sorted = boxes.OrderByDescending(b => b.Score).ToList();
        var kept = new List<(Rect2f, int, float)>();

        while (sorted.Count > 0)
        {
            var best = sorted[0];
            kept.Add(best);
            sorted.RemoveAt(0);
            sorted.RemoveAll(b => IoU(b.Box, best.Box) > iouThreshold);
        }

        return kept;
    }

    private static float IoU(Rect2f a, Rect2f b)
    {
        float x1 = Math.Max(a.X, b.X);
        float y1 = Math.Max(a.Y, b.Y);
        float x2 = Math.Min(a.X + a.Width, b.X + b.Width);
        float y2 = Math.Min(a.Y + a.Height, b.Y + b.Height);

        float interArea = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        float unionArea = (a.Width * a.Height) + (b.Width * b.Height) - interArea;

        return unionArea <= 0 ? 0 : interArea / unionArea;
    }

    public void Dispose() => _session.Dispose();
}
