using OpenCvSharp;

namespace ComputerVision;

public sealed class Detection
{
    public required Rect2f Box { get; init; }
    public required int ClassId { get; init; }
    public required string ClassName { get; init; }
    public required float Score { get; init; }
}
