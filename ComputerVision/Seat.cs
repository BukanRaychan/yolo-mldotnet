using OpenCvSharp;

namespace ComputerVision;

public sealed class Seat
{
    public required Rect2f TableBox { get; init; }
    public required Rect2f ChairBox { get; init; }
    public required bool IsTaken { get; init; }
    public Rect2f? PersonBox { get; init; }
}
