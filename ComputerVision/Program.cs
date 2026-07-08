using System.Text.Json;
using ComputerVision;
using OpenCvSharp;

const int PersonClassId = 0;
const int ChairClassId = 56;
const int TableClassId = 60;
const string WindowName = "Canteen Seat Monitor";

string modelPath = Path.Combine(AppContext.BaseDirectory, "yolov8m.onnx");
if (!File.Exists(modelPath))
{
    Console.Error.WriteLine($"Model not found at {modelPath}");
    return;
}

using var detector = new YoloOnnxDetector(modelPath, classFilter: [PersonClassId, ChairClassId, TableClassId]);
using var capture = new VideoCapture(0);
if (!capture.IsOpened())
{
    Console.Error.WriteLine("Could not open webcam (index 0). Check that a camera is connected and not in use by another app.");
    return;
}

Cv2.NamedWindow(WindowName, WindowFlags.Normal);
Console.WriteLine("Press ESC or Q in the video window to quit.");

string reportPath = Path.Combine(AppContext.BaseDirectory, "seat_report.json");
using var frame = new Mat();
int lastTaken = -1;
int lastUntaken = -1;

while (true)
{
    if (!capture.Read(frame) || frame.Empty())
    {
        Console.Error.WriteLine("Failed to read frame from webcam.");
        break;
    }

    var detections = detector.Detect(frame);
    var seats = SeatAnalyzer.AnalyzeSeats(detections);

    DrawAnnotations(frame, detections, seats);
    Cv2.ImShow(WindowName, frame);

    int taken = seats.Count(s => s.IsTaken);
    int untaken = seats.Count - taken;
    if (taken != lastTaken || untaken != lastUntaken)
    {
        Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] Seats: {seats.Count} total | {taken} taken | {untaken} available");
        lastTaken = taken;
        lastUntaken = untaken;
    }

    WriteReport(reportPath, seats);

    int key = Cv2.WaitKey(1);
    if (key == 27 || key == 'q' || key == 'Q')
    {
        break;
    }
}

Cv2.DestroyAllWindows();

static void DrawAnnotations(Mat image, List<Detection> detections, List<Seat> seats)
{
    foreach (var d in detections)
    {
        var color = d.ClassName switch
        {
            "person" => new Scalar(255, 200, 0),
            "chair" => new Scalar(200, 200, 200),
            "dining table" => new Scalar(180, 130, 70),
            _ => new Scalar(128, 128, 128)
        };
        Cv2.Rectangle(image, ToRect(d.Box), color, 1);
    }

    foreach (var seat in seats)
    {
        var color = seat.IsTaken ? new Scalar(0, 0, 255) : new Scalar(0, 200, 0);
        string label = seat.IsTaken ? "TAKEN" : "AVAILABLE";
        var rect = ToRect(seat.ChairBox);

        Cv2.Rectangle(image, rect, color, 3);
        Cv2.PutText(image, label, new Point(rect.X, Math.Max(0, rect.Y - 8)), HersheyFonts.HersheySimplex, 0.6, color, 2);
    }
}

static Rect ToRect(Rect2f r) => new((int)r.X, (int)r.Y, (int)r.Width, (int)r.Height);

static void WriteReport(string path, List<Seat> seats)
{
    var report = new
    {
        Timestamp = DateTime.UtcNow,
        TotalSeats = seats.Count,
        Taken = seats.Count(s => s.IsTaken),
        Available = seats.Count(s => !s.IsTaken),
        Seats = seats.Select((s, idx) => new
        {
            Id = idx,
            Status = s.IsTaken ? "taken" : "available",
            Table = new { s.TableBox.X, s.TableBox.Y, s.TableBox.Width, s.TableBox.Height },
            Chair = new { s.ChairBox.X, s.ChairBox.Y, s.ChairBox.Width, s.ChairBox.Height }
        })
    };

    File.WriteAllText(path, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
}
