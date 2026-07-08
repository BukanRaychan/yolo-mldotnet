using OpenCvSharp;

namespace ComputerVision;

public static class SeatAnalyzer
{
    private const string TableClassName = "dining table";
    private const string ChairClassName = "chair";
    private const string PersonClassName = "person";

    private const float ProximityFactor = 0.75f;
    private const float PersonOverlapThreshold = 0.25f;

    public static List<Seat> AnalyzeSeats(IReadOnlyList<Detection> detections)
    {
        var tables = detections.Where(d => d.ClassName == TableClassName).ToList();
        var chairs = detections.Where(d => d.ClassName == ChairClassName).ToList();
        var people = detections.Where(d => d.ClassName == PersonClassName).ToList();

        var seats = new List<Seat>();

        foreach (var chair in chairs)
        {
            var chairCenter = Center(chair.Box);

            Detection? nearestTable = null;
            float nearestDist = float.MaxValue;

            foreach (var table in tables)
            {
                float dist = Distance(chairCenter, Center(table.Box));
                float threshold = ProximityFactor * (AvgSize(table.Box) + AvgSize(chair.Box)) / 2f;

                if (dist <= threshold && dist < nearestDist)
                {
                    nearestDist = dist;
                    nearestTable = table;
                }
            }

            if (nearestTable is null)
            {
                continue;
            }

            var occupyingPerson = people.FirstOrDefault(p => Overlap(p.Box, chair.Box) > PersonOverlapThreshold);

            seats.Add(new Seat
            {
                TableBox = nearestTable.Box,
                ChairBox = chair.Box,
                IsTaken = occupyingPerson is not null,
                PersonBox = occupyingPerson?.Box
            });
        }

        return seats;
    }

    private static Point2f Center(Rect2f r) => new(r.X + (r.Width / 2), r.Y + (r.Height / 2));

    private static float AvgSize(Rect2f r) => (r.Width + r.Height) / 2f;

    private static float Distance(Point2f a, Point2f b) => MathF.Sqrt(MathF.Pow(a.X - b.X, 2) + MathF.Pow(a.Y - b.Y, 2));

    private static float Overlap(Rect2f person, Rect2f chair)
    {
        float x1 = Math.Max(person.X, chair.X);
        float y1 = Math.Max(person.Y, chair.Y);
        float x2 = Math.Min(person.X + person.Width, chair.X + chair.Width);
        float y2 = Math.Min(person.Y + person.Height, chair.Y + chair.Height);

        float interArea = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        float chairArea = chair.Width * chair.Height;

        return chairArea <= 0 ? 0 : interArea / chairArea;
    }
}
