# Quick Start Guide

## 1. Download & Open

Download the latest **GUI** release for your platform from the [Releases page](https://github.com/reco-project/video-stitcher/releases).

Extract and run `reco-gui`.

- **Windows**: If SmartScreen blocks the app, right-click the exe > Properties > check "Unblock" > OK, then run again.
- **Mac**: Right-click > Open the first time (unsigned app).

For AI tracking, select a compatible ONNX detector. For a release that includes model downloads, start with the model supplied alongside the GUI.

## 2. Import & Calibrate

- In the right **Workspace** panel (`Setup` tab), click **Add** next to **Left camera** and select your left camera file(s)
- Click **Add** next to **Right camera** and select your right camera file(s)
- Click **Auto Calibrate** and wait for it to finish

Your stitched panorama should appear in the preview. Pan with mouse drag, zoom with scroll wheel.

## 3. Fix the Lens (if needed)

If the image looks warped (curved lines that should be straight):

- Open the right **Workspace** panel (button in the top bar) and switch to the **Adjust** tab
- Expand **Lens** > **Browse profiles...** and pick your camera model (or click **Load from file...** inside the picker)
- Toggle **Lens preview (single camera)** to check that lines look straight
- Click **Save calibration** in the top bar to write the updated calibration to disk (re-run **Re-calibrate** if you also want to re-optimize alignment)

## 4. Set the Field Area

In the **Setup** tab (file mode), click **Set four corners** under **Tracking region**. Place the four corners on the stitched image, check the outline, apply the region and save the calibration. The region limits tracking to the selected field.

## 5. Export

- Click **Export…** in the top bar
- Pick resolution (1080p recommended) and output location
- To enable AI tracking:
  - Check **Enable** under **AI Tracking**
  - Select your ONNX model
  - Set tracking mode to **field** and detect every N frames to **15**
- Click **Start export**

## 6. Debug AI Tracking (optional)

To see what the AI detected, export pipeline events and visualize them:

```bash
reco stitch left.mp4 right.mp4 -c cal.json --model yolo26n.onnx \
    --tracking field --detection-interval 15 --events detections.jsonl -o output.mp4

python3 scripts/visualize_detections.py export detections.jsonl left.mp4 right.mp4 \
    -c cal.json -o annotated.mp4
```

This produces a stacked annotated video (pass `--hstack` for side-by-side) with detection boxes, source-attached field corners, tracking state, and panner decisions overlaid.

## Tips

- Try a short clip first (set start/end times) before exporting the full video
- For football, use **Field** tracking mode with detection interval **10-15** for smooth panning
- Use **Sync offset** to adjust the frame difference between the two recordings
- Share your calibration file with us if something looks wrong
- Can't find a lens profile for your camera? Let us know
- Join the community at [forum.reco-project.org](https://forum.reco-project.org)
